; bpe_harness.asm - upstream's Qwen3.5 tokenizer (host_tokenizer.asm, included unchanged; shared/tokenizer.asm's merge
; engine linked in) on a vocabulary-only GGUF: argv[1] is the GGUF, loaded with tokenizer_init through a minimal
; gg_meta. Records on stdin: u32 pieces, then per piece u32 length and its bytes; each piece goes through the merge
; engine (tok_encode_bpe) by itself. With "raw" as argv[2], each record is u32 length and the text, tokenized whole by
; encode_raw (the special tokens split out first, as for a rendered prompt). Out per record: u32 ids, then the ids.
; With "dec" as argv[2], stdin is u32 token ids and each comes back through decode_token_piece: u32 length, bytes.
; No libc.
bits 64
default rel

%include "host_tokenizer.asm"

global _start, sys_write_all, str_len, pretok_next

section .bss
alignb 16
gguf_base:  resq 1
raw_mode:   resq 1
gguf_buf:   resb 16 << 20
inb:        resb 16 << 20
outb:       resb 16 << 20
ids:        resd (1 << 20)
vocab:      resq 8

section .text
fatal:
sys_write_all:
str_len:
pretok_next:
    mov     edi, 4
    mov     eax, 60
    syscall

; skip one GGUF value: rax = its type field -> rsi = the byte after it
gg_skip:
    mov     ecx, [rax]
    lea     rsi, [rax + 4]
    cmp     ecx, 8
    je      .str
    cmp     ecx, 9
    je      .arr
    call    gg_size
    add     rsi, rdx
    ret
.str:
    add     rsi, [rsi]
    add     rsi, 8
    ret
.arr:
    mov     ecx, [rsi]                  ; element type
    mov     r8, [rsi + 4]               ; count
    add     rsi, 12
    cmp     ecx, 8
    jne     .fixed
.sl:
    test    r8, r8
    jz      .r
    add     rsi, [rsi]
    add     rsi, 8
    dec     r8
    jmp     .sl
.fixed:
    call    gg_size
    imul    rdx, r8
    add     rsi, rdx
.r:
    ret
; ecx = scalar type -> rdx = its size
gg_size:
    mov     edx, 1
    cmp     ecx, 1
    jbe     .d
    cmp     ecx, 7
    je      .d
    mov     edx, 2
    cmp     ecx, 3
    jbe     .d
    mov     edx, 4
    cmp     ecx, 6
    jbe     .d
    mov     edx, 8
.d:
    ret

; gg_meta(rdi = zero-terminated key) -> rax = the value's type field in the loaded GGUF, or 0
gg_meta:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    xor     r13d, r13d
.kl:
    cmp     byte [r12 + r13], 0
    je      .kd
    inc     r13
    jmp     .kl
.kd:
    mov     rbx, [gguf_base]
    mov     r14, [rbx + 16]             ; key-value count
    lea     rsi, [rbx + 24]
.kv:
    test    r14, r14
    jz      .absent
    mov     rdx, [rsi]
    lea     rdi, [rsi + 8]
    lea     rax, [rdi + rdx]            ; the value's type field
    cmp     rdx, r13
    jne     .skip
    xor     ecx, ecx
.cmp:
    cmp     rcx, r13
    jae     .found
    mov     r8b, [rdi + rcx]
    cmp     r8b, [r12 + rcx]
    jne     .skip
    inc     rcx
    jmp     .cmp
.skip:
    call    gg_skip
    dec     r14
    jmp     .kv
.absent:
    xor     eax, eax
.found:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

_start:
    cmp     qword [rsp], 3
    jb      .mode_done
    mov     rax, [rsp + 24]             ; argv[2]
    cmp     dword [rax], 'raw'
    jne     .mode_done
    mov     qword [raw_mode], 1
    jmp     .mode_done
.not_raw:
.mode_done:
    cmp     qword [rsp], 3
    jb      .mode2
    mov     rax, [rsp + 24]
    cmp     dword [rax], 'dec'
    jne     .mode2
    mov     qword [raw_mode], 2
.mode2:
    mov     rdi, [rsp + 16]             ; argv[1]
    mov     eax, 2                      ; open
    xor     esi, esi
    syscall
    test    eax, eax
    js      .bad
    mov     r15d, eax
    xor     r12d, r12d
.gr:
    xor     eax, eax
    mov     edi, r15d
    lea     rsi, [gguf_buf]
    add     rsi, r12
    mov     edx, 16 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .gd
    add     r12, rax
    jmp     .gr
.gd:
    lea     rax, [gguf_buf]
    mov     [gguf_base], rax
    and     rsp, -16
    call    tokenizer_init
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 16 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     r14, [inb]
    lea     r15, [inb]
    add     r15, r12
    lea     rbp, [outb]
.rec:
    cmp     r14, r15
    jae     .flush
    cmp     qword [raw_mode], 2
    je      .dec
    cmp     qword [raw_mode], 0
    jne     .raw
    mov     r13d, [r14]                 ; pieces
    add     r14, 4
    mov     rbx, rbp                    ; the count's place
    add     rbp, 4
    xor     r12d, r12d                  ; ids in this record
.pc:
    test    r13d, r13d
    jz      .rec_done
    mov     esi, [r14]
    lea     rdi, [r14 + 4]
    lea     r14, [r14 + 4 + rsi]
    mov     rdx, rbp
    mov     ecx, 1 << 20
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    call    tok_encode_bpe
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    add     r12, rax
    lea     rbp, [rbp + rax * 4]
    dec     r13d
    jmp     .pc
.rec_done:
    mov     [rbx], r12d
    jmp     .rec
.dec:
    mov     edi, [r14]                  ; token id
    add     r14, 4
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    call    decode_token_piece          ; -> rsi = bytes, rdx = length
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    mov     [rbp], edx
    lea     rdi, [rbp + 4]
    mov     ecx, edx
    rep     movsb
    mov     rbp, rdi
    jmp     .rec
.raw:
    mov     edx, [r14]                  ; length
    lea     rsi, [r14 + 4]
    lea     r14, [r14 + 4 + rdx]
    mov     rbx, rbp                    ; the count's place
    lea     rdi, [rbp + 4]
    push    rbx
    push    r14
    push    r15
    push    rbp
    call    encode_raw                  ; -> rdi = past the last id
    pop     rbp
    pop     r15
    pop     r14
    pop     rbx
    mov     rax, rdi
    sub     rax, rbx
    sub     rax, 4
    shr     rax, 2
    mov     [rbx], eax
    mov     rbp, rdi
    jmp     .rec
.flush:
    lea     rsi, [outb]
    mov     rdx, rbp
    sub     rdx, rsi
.wr:
    test    rdx, rdx
    jz      .ok
    mov     eax, 1
    mov     edi, 1
    push    rsi
    push    rdx
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .bad
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.ok:
    xor     edi, edi
    jmp     .exit
.bad:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
