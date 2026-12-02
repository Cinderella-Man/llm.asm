; f16_exhaustive.asm - shared/f16_sse2.inc against the CPU's own F16C instructions, on every input.
;   half -> float: all 65,536 halves through H2F4S and vcvtph2ps
;   float -> half: all 4,294,967,296 floats through f32_to_f16_rne and vcvtps2ph (imm8 0, round to nearest even)
; Prints the mismatch counts and exits 0 when both are zero. Needs a CPU with F16C (the reference), run natively.
bits 64
default rel
section .text
%include "f16_sse2.inc"
global _start
_start:
    ; ---- half -> float, 4 at a time
    xor     r12d, r12d                  ; mismatches
    xor     r15d, r15d
    xor     ebx, ebx                    ; h
.h2f:
    lea     eax, [rbx+1]
    lea     ecx, [rbx+2]
    lea     edx, [rbx+3]
    movd    xmm0, ebx
    movd    xmm1, eax
    movd    xmm2, ecx
    movd    xmm3, edx
    punpckldq xmm0, xmm1
    punpckldq xmm2, xmm3
    punpcklqdq xmm0, xmm2               ; 4 halves, zero-extended in 32-bit lanes
    movdqa  xmm6, xmm0
    packusdw xmm6, xmm6                 ; the same 4 halves packed (16-bit) for vcvtph2ps
    H2F4S   xmm0, xmm4, xmm5, xmm8
    vcvtph2ps xmm7, xmm6
    pcmpeqd xmm7, xmm0
    pmovmskb eax, xmm7
    cmp     eax, 0xffff
    je      .h2f_ok
    test    r12, r12
    cmovz   r15d, ebx                   ; the first group with a mismatch
    inc     r12
.h2f_ok:
    add     ebx, 4
    cmp     ebx, 65536
    jb      .h2f
    ; ---- float -> half, every bit pattern
    xor     r13d, r13d                  ; mismatches
    xor     r14d, r14d                  ; the first mismatching input
    xor     ebx, ebx
.f2h:
    mov     eax, ebx
    call    f32_to_f16_rne
    mov     r9d, eax
    movd    xmm0, ebx
    vcvtps2ph xmm1, xmm0, 0
    movd    eax, xmm1
    movzx   eax, ax
    cmp     eax, r9d
    je      .f2h_ok
    test    r13, r13
    cmovz   r14d, ebx
    inc     r13
.f2h_ok:
    inc     ebx
    jnz     .f2h
    ; ---- print "h2f <n> f2h <n> first <hex>\n"
    lea     rdi, [buf]
    lea     rsi, [s_h2f]
    call    puts_
    mov     rax, r12
    call    putu
    lea     rsi, [s_f2h]
    call    puts_
    mov     rax, r13
    call    putu
    lea     rsi, [s_first]
    call    puts_
    mov     eax, r14d
    call    puthex
    lea     rsi, [s_firsth]
    call    puts_
    mov     eax, r15d
    call    puthex
    mov     byte [rdi], 10
    inc     rdi
    lea     rsi, [buf]
    mov     rdx, rdi
    sub     rdx, rsi
    mov     eax, 1
    mov     edi, 1
    syscall
    mov     rdi, r12
    or      rdi, r13
    setnz   dil
    movzx   edi, dil
    mov     eax, 60
    syscall
puts_:                                  ; copy zero-terminated rsi to rdi
    lodsb
    test    al, al
    jz      .e
    stosb
    jmp     puts_
.e: ret
putu:                                   ; rax decimal at rdi
    lea     r8, [tmp+31]
    mov     byte [r8], 0
    mov     r9, 10
.l: xor     edx, edx
    div     r9
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .l
    mov     rsi, r8
    jmp     puts_
puthex:                                 ; eax as 8 hex digits at rdi
    mov     ecx, 8
.x: rol     eax, 4
    mov     edx, eax
    and     edx, 15
    movzx   edx, byte [hexd+rdx]
    mov     [rdi], dl
    inc     rdi
    loop    .x
    ret
section .rodata
s_h2f:   db "h2f mismatches ", 0
s_f2h:   db ", f2h mismatches ", 0
s_first: db ", first f2h mismatch 0x", 0
s_firsth: db ", first h2f mismatching group 0x", 0
hexd:    db "0123456789abcdef"
section .bss
buf:     resb 256
tmp:     resb 32
