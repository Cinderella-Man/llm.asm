; split_harness.asm - feeds split_test.py's records to gp10x_layer_split (00-engine/kernels/sm61/gp10x_split.asm) and
; writes its answers, in split_oracle.cpp's format. No libc: read(0), write(1), exit.
bits 64
default rel
extern gp10x_layer_split
global _start
section .bss
alignb 64
inb:    resb 8 << 20
outb:   resb 16 << 20
section .text
_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 8 << 20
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
    mov     r15d, [rbx + 4]                     ; n_layer
    lea     rdi, [rbx + 12]
    mov     esi, [rbx]
    mov     edx, r15d
    mov     ecx, [rbx + 8]
    mov     r8, r14
    call    gp10x_layer_split
    mov     eax, [rbx]
    lea     rbx, [rbx + 12 + rax * 4]
    lea     r14, [r14 + r15 * 4 + 4]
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
