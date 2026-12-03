; ple_harness.asm - ple_test.py's records through gp10x_ple_rows (00-engine/kernels/sm61/gp10x_ple.asm), written in
; ple_oracle.cpp's format. No libc.
bits 64
default rel
extern gp10x_ple_rows
global _start
%define PLE_SIZE 592
section .bss
alignb 64
inb:    resb 256 << 20
outb:   resb 64 << 20
section .text
_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 256 << 20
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
    mov     r15d, [rbx]                     ; n_gram
    mov     edi, [rbx + PLE_SIZE]           ; token
    lea     rsi, [rbx + PLE_SIZE + 4]       ; predecessors
    mov     rdx, rbx
    mov     rcx, r14
    call    gp10x_ple_rows
    lea     eax, [r15 - 1]
    imul    eax, [rbx + 4]                  ; rows written
    lea     r14, [r14 + rax * 4]
    lea     rbx, [rbx + PLE_SIZE + r15 * 4] ; record + token + (n_gram - 1) predecessors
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
