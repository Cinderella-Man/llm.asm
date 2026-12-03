; pretok_harness.asm - upstream's Qwen3.5 tokenizer (00-engine/kernels/sm86/qwen35-moe/host_tokenizer.asm, included
; unchanged) with its BPE step replaced by a stub that records each piece encode_text hands it. Records on stdin:
; u32 length, the UTF-8 bytes; out per record: u32 pieces, then each piece's length in bytes. No libc.
bits 64
default rel

%include "host_tokenizer.asm"

global _start

section .bss
alignb 16
inb:        resb 64 << 20
outb:       resb 64 << 20
ids:        resd (1 << 20)
cur_out:    resq 1
cur_cnt:    resq 1
vocab:      resq 8                      ; the engine's vocabulary record (tokenizer_init only; not used here)

section .text
; the BPE step's stand-in: rdi = piece, rsi = its length; record the length, write no ids
tok_encode_bpe:
    mov     rax, [cur_out]
    mov     [rax], esi
    add     qword [cur_out], 4
    inc     qword [cur_cnt]
    xor     eax, eax
    ret

; never reached in this harness (vocabulary loading and output are not used)
gg_meta:
fatal:
sys_write_all:
    mov     edi, 4
    mov     eax, 60
    syscall

_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 64 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     r14, [inb]
    lea     r15, [inb]
    add     r15, r12                    ; end
    lea     rax, [outb]
    mov     [cur_out], rax
.rec:
    cmp     r14, r15
    jae     .flush
    mov     ecx, [r14]                  ; length
    mov     rax, [cur_out]
    mov     rbp, rax                    ; where this record's count goes
    add     qword [cur_out], 4
    mov     qword [cur_cnt], 0
    lea     rsi, [r14 + 4]
    mov     edx, ecx
    lea     r14, [r14 + 4 + rcx]
    lea     rdi, [ids]
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    call    encode_text
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    mov     rax, [cur_cnt]
    mov     [rbp], eax
    jmp     .rec
.flush:
    lea     rsi, [outb]
    mov     rdx, [cur_out]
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
    jle     .err
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.ok:
    xor     edi, edi
    jmp     .exit
.err:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
