; taper_harness.asm - taper_test.py's records through gp10x_taper_plan (00-engine/kernels/sm61/gp10x_taper.asm), in
; taper_oracle.cpp's output format. No libc.
bits 64
default rel
extern gp10x_taper_plan
global _start
section .bss
alignb 64
inb:    resb 64 << 20
outb:   resb 256 << 20
ends:   resd 1 << 20
section .text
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
    lea     rbx, [inb]
    lea     r13, [inb]
    add     r13, r12
    lea     r14, [outb]
.next:
    cmp     rbx, r13
    jae     .out
    sub     rsp, 16
    lea     rax, [ends]
    mov     [rsp], rax                      ; the 7th argument
    mov     rdi, rbx                        ; the 8 rules
    mov     esi, [rbx + 32]                 ; n_tokens
    mov     edx, [rbx + 36]                 ; n_ubatch
    mov     ecx, [rbx + 40]                 ; head/tail
    lea     r8, [rbx + 48]                  ; cuts
    mov     r9d, [rbx + 44]                 ; number of cuts
    call    gp10x_taper_plan
    add     rsp, 16
    mov     [r14], eax
    add     r14, 4
    mov     ecx, eax
    lea     rsi, [ends]
    mov     rdi, r14
    rep     movsd
    mov     r14, rdi
    mov     eax, [rbx + 44]
    lea     rbx, [rbx + 48 + rax * 4]
    jmp     .next
.out:
    lea     rsi, [outb]
    mov     rdx, r14
    sub     rdx, rsi
.wr:
    test    rdx, rdx
    jz      .exit
    mov     eax, 1
    mov     edi, 1
    push    rdx
    push    rsi
    syscall
    pop     rsi
    pop     rdx
    test    rax, rax
    jle     .exit
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
