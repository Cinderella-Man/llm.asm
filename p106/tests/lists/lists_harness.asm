; lists_harness.asm - list_rules.py's queries through gp10x_lists.asm (LA85). No libc.
; stdin: u32 records: 0xffffffff starts a census (gp10x_lists_reset(1): before the server's warm-up), else a pass:
; u32 tokens, u32 first position, u32 flags. Per pass and card (0..LT_NCARD-1) stdout gets i32 kind (-1: no list),
; u32 card, u64 the list's hash: list_rules.py's list_hash over the record gp10x_lists_card returns (the hop's
; receive, every entry but the port's router, the hop's send, the input places, the results to the host; each item
; serialized as list_rules.ser_op does and hashed by 8-byte words, FNV-1a style).
bits 64
default rel
extern gp10x_lists_reset, gp10x_lists_pass, gp10x_lists_card
global _start

%define FNV_OFF     0xcbf29ce484222325
%define FNV_PRIME   0x100000001b3
%define CR_OPS      0
%define CR_NOPS     8
%define CR_KERN     48
%define CR_RESULTS  64
%define CR_PIN      128
%define CR_NIN      136
%define LT_HINOP    160
%define LT_HOUTOP   168
%define NCARD       9

section .bss
alignb 64
inb:    resb 1 << 20
outb:   resb 1 << 22
ser:    resb 1 << 20                            ; one item's serialization
rec:    resq 1
lhash:  resq 1

section .text
_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 1 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     r13, [inb]
    lea     r14, [inb]
    add     r14, r12
    lea     r15, [outb]
.rec:
    cmp     r13, r14
    jae     .write
    mov     eax, [r13]
    cmp     eax, 0xffffffff
    jne     .pass
    add     r13, 4
    mov     edi, 1
    call    gp10x_lists_reset
    jmp     .rec
.pass:
    mov     edi, [r13]
    mov     esi, [r13 + 4]
    mov     edx, [r13 + 8]
    add     r13, 12
    call    gp10x_lists_pass
    mov     ebp, eax                            ; the kind or -1
    xor     ebx, ebx                            ; card
.card:
    cmp     ebx, NCARD
    jae     .rec
    mov     [r15], ebp
    mov     [r15 + 4], ebx
    mov     qword [r15 + 8], 0
    test    ebp, ebp
    js      .cnext
    mov     edi, ebx
    call    gp10x_lists_card
    test    rax, rax
    jz      .nocard
    mov     [rec], rax
    call    list_hash
    mov     [r15 + 8], rax
    jmp     .cnext
.nocard:
    mov     dword [r15], -2
.cnext:
    add     r15, 16
    inc     ebx
    jmp     .card
.write:
    lea     rsi, [outb]
    mov     rdx, r15
    sub     rdx, rsi
.wr:
    test    rdx, rdx
    jz      .exit
    mov     eax, 1
    mov     edi, 1
    push    rsi
    push    rdx
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .exit1
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
.exit1:
    mov     eax, 60
    mov     edi, 1
    syscall

; list_hash() -> rax: the hash of [rec]'s list
list_hash:
    push    rbx
    push    r12
    push    r13
    mov     rax, FNV_OFF
    mov     [lhash], rax
    mov     r12, [rec]
    ; the hop's receive
    mov     rbx, [r12 + LT_HINOP]
    xor     esi, esi
    call    hop_item
    ; the entries
    xor     r13d, r13d
.op:
    cmp     r13, [r12 + CR_NOPS]
    jae     .ops_done
    mov     rbx, r13
    shl     rbx, 6
    add     rbx, [r12 + CR_OPS]
    call    ser_entry
    test    rax, rax
    js      .op_next                            ; the port's router: not in the census
    call    mix
.op_next:
    inc     r13
    jmp     .op
.ops_done:
    mov     rbx, [r12 + LT_HOUTOP]
    mov     esi, 1
    call    hop_item
    ; the input places
    lea     rdi, [ser]
    mov     dword [rdi], 5
    mov     rcx, [r12 + CR_NIN]
    mov     [rdi + 4], ecx
    lea     rdi, [rdi + 8]
    mov     rsi, [r12 + CR_PIN]
    imul    rcx, rcx, 24
    rep     movsb
    lea     rax, [ser]
    sub     rdi, rax
    mov     rax, rdi
    call    mix
    ; the results to the host (until bytes 0)
    mov     rsi, [r12 + CR_RESULTS]
    xor     ecx, ecx
.res_n:
    imul    rax, rcx, 24
    cmp     qword [rsi + rax + 16], 0
    je      .res_go
    inc     ecx
    jmp     .res_n
.res_go:
    lea     rdi, [ser]
    mov     dword [rdi], 6
    mov     [rdi + 4], ecx
    lea     rdi, [rdi + 8]
    imul    rcx, rcx, 24
    rep     movsb
    lea     rax, [ser]
    sub     rdi, rax
    mov     rax, rdi
    call    mix
    mov     rax, [lhash]
    pop     r13
    pop     r12
    pop     rbx
    ret

; hop_item(rbx = the hop launch or 0, esi = side): mixes it (or the absent marker) into the hash
hop_item:
    test    rbx, rbx
    jnz     .op
    lea     rdi, [ser]
    mov     dword [rdi], 7
    mov     [rdi + 4], esi
    mov     eax, 8
    jmp     mix
.op:
    call    ser_entry
    jmp     mix

; ser_entry(rbx = 64-byte entry, r12 = record) -> rax = bytes in ser, or -1 for the port's router
ser_entry:
    lea     rdi, [ser]
    mov     eax, [rbx]
    test    eax, eax
    jz      .launch
    cmp     eax, 1
    je      .copy
    cmp     eax, 4
    je      .copy2d
    ; 3: a fill: u32 3, u32 value, i32 region, u64 delta, u64 bytes
    mov     dword [rdi], 3
    mov     eax, [rbx + 4]
    mov     [rdi + 4], eax
    mov     eax, [rbx + 8]
    mov     [rdi + 8], eax
    mov     rax, [rbx + 32]
    mov     [rdi + 12], rax
    mov     rax, [rbx + 48]
    mov     [rdi + 20], rax
    mov     eax, 28
    ret
.copy:                                          ; u32 1, i32 dst, i32 src, u64 dst delta, src delta, bytes
    mov     dword [rdi], 1
    mov     rax, [rbx + 8]
    mov     [rdi + 4], rax
    mov     rax, [rbx + 32]
    mov     [rdi + 12], rax
    mov     rax, [rbx + 40]
    mov     [rdi + 20], rax
    mov     rax, [rbx + 48]
    mov     [rdi + 28], rax
    mov     eax, 36
    ret
.copy2d:                                        ; the same, then u32 width, height, source pitch, destination pitch
    mov     dword [rdi], 4
    mov     rax, [rbx + 8]
    mov     [rdi + 4], rax
    mov     rax, [rbx + 32]
    mov     [rdi + 12], rax
    mov     rax, [rbx + 40]
    mov     [rdi + 20], rax
    mov     rax, [rbx + 48]
    mov     [rdi + 28], rax
    mov     rax, [rbx + 16]
    mov     [rdi + 36], rax
    mov     rax, [rbx + 24]
    mov     [rdi + 44], rax
    mov     eax, 52
    ret
.launch:                                        ; u32 0, u32 name length, name, 7 u32 (grid, block, shared memory),
    mov     eax, [rbx + 4]                      ; u32 blob length, blob, u32 pointers, each u32 word, i32 region,
    shl     rax, 4                              ; u64 delta
    add     rax, [r12 + CR_KERN]
    mov     rsi, [rax + 8]                      ; the kernel's name
    xor     ecx, ecx
.len:
    cmp     byte [rsi + rcx], 0
    je      .len_done
    inc     ecx
    jmp     .len
.len_done:
    cmp     ecx, 15
    jne     .not_router
    mov     rax, 'router_s'
    cmp     [rsi], rax
    jne     .not_router
    mov     rax, 'gemm_tn'
    cmp     [rsi + 8], rax
    jne     .not_router
    mov     rax, -1
    ret
.not_router:
    mov     dword [rdi], 0
    mov     [rdi + 4], ecx
    add     rdi, 8
    rep     movsb
    lea     rsi, [rbx + 8]
    mov     ecx, 28
    rep     movsb
    mov     ecx, [rbx + 36]
    mov     [rdi], ecx
    add     rdi, 4
    mov     rsi, [rbx + 48]
    rep     movsb
    mov     ecx, [rbx + 40]
    mov     [rdi], ecx
    add     rdi, 4
    mov     rsi, [rbx + 56]
    shl     ecx, 4
    rep     movsb
    lea     rax, [ser]
    sub     rdi, rax
    mov     rax, rdi
    ret

; mix(rax = bytes in ser): the item's hash (by 8-byte words, zero-padded, seeded with its length) into lhash
mix:
    mov     rcx, rax                            ; the length
    lea     rsi, [ser]
    lea     rdx, [rsi + rcx]
    mov     qword [rdx], 0                      ; zero padding to the next 8-byte word
    mov     rax, FNV_OFF
    xor     rax, rcx
    mov     r8, FNV_PRIME
    add     rcx, 7
    shr     rcx, 3
.w:
    test    rcx, rcx
    jz      .done
    xor     rax, [rsi]
    imul    rax, r8
    add     rsi, 8
    dec     rcx
    jmp     .w
.done:
    mov     rcx, [lhash]
    xor     rcx, rax
    imul    rcx, r8
    mov     [lhash], rcx
    ret
