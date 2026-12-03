; rng_harness.asm - rng_test.py's records through gp10x_rng.asm, in rng_oracle.cpp's output format. No libc.
bits 64
default rel
extern gp10x_mt_seed, gp10x_mt_next, gp10x_uniform, gp10x_pos_seed, gp10x_pos_uniform
global _start
section .bss
alignb 64
mt:     resb 2504
inb:    resb 16 << 20
outb:   resb 256 << 20
section .text
_start:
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
    lea     rbx, [inb]
    lea     r13, [inb]
    add     r13, r12
    lea     r14, [outb]
.next:
    cmp     rbx, r13
    jae     .out
    lea     rdi, [mt]                       ; 8 raw outputs
    mov     esi, [rbx]
    call    gp10x_mt_seed
    mov     r15d, 8
.raw:
    lea     rdi, [mt]
    call    gp10x_mt_next
    mov     [r14], eax
    add     r14, 4
    dec     r15d
    jnz     .raw
    lea     rdi, [mt]                       ; count uniforms from a fresh generator
    mov     esi, [rbx]
    call    gp10x_mt_seed
    mov     r15d, [rbx + 4]
.uni:
    test    r15d, r15d
    jz      .pos
    lea     rdi, [mt]
    call    gp10x_uniform
    movss   [r14], xmm0
    add     r14, 4
    dec     r15d
    jmp     .uni
.pos:
    mov     edi, [rbx]
    mov     esi, [rbx + 8]
    call    gp10x_pos_seed
    mov     [r14], eax
    lea     rdi, [mt]
    mov     esi, [rbx]
    mov     edx, [rbx + 8]
    call    gp10x_pos_uniform
    movss   [r14 + 4], xmm0
    add     r14, 8
    add     rbx, 12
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
