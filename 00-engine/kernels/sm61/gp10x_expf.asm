; ============================================================================
; gp10x_expf.asm - expf exactly as glibc 2.39 computes it on the rig's Celeron (the SSE2 build of
; sysdeps/ieee754/flt-32/e_expf.c, which the ifunc picks on a CPU without FMA and AVX2). Miner Llama's host samplers
; take their softmax through libm's expf (src/llama-sampler.cpp: the draft's dist sampler, the target's host path), so
; the port needs the same function, bit for bit, to make the same draws.
;
;   gp10x_expf(xmm0 = x (float)) -> xmm0 = expf(x)
;
; The method (glibc's, from Arm's optimized routines): z = x * 32/ln2 in double; k = z rounded to an integer by adding
; 1.5 * 2^52; r = z - k; 2^(k/32) from a 32-entry table with k's high bits added into the exponent; a cubic in r; the
; product rounded once to float. The table and constants below are glibc's own (__exp2f_data, read out of the build
; image's libm.so.6, where all 32 entries equal 2^(i/32) correctly rounded). |x| >= 88 and NaN go to the edge cases
; as glibc's do: -inf -> 0, inf/NaN -> x + x, x > 88.72 -> +inf, x < -103.97 -> +0 (errno is not set here).
; SSE2 only. Clobbers rax, rcx, rdx, xmm1-xmm3.
; ============================================================================
bits 64
default rel

global gp10x_expf

section .rodata
align 16
exp2f_tab:
    dq 0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51
    dq 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1
    dq 0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d
    dq 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585
    dq 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13
    dq 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d
    dq 0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069
    dq 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540
shift:          dq 0x4338000000000000       ; 0x1.8p52
invln2_n:       dq 0x40471547652b82fe       ; 32 / ln 2
c0:             dq 0x3ebc6af84b912394       ; poly_scaled[0]
c1:             dq 0x3f2ebfce50fac4f3       ; poly_scaled[1]
c2:             dq 0x3f962e42ff0c52d6       ; poly_scaled[2]
one:            dq 0x3ff0000000000000
x_oflow:        dd 0x42b17217               ; 0x1.62e42ep6f: above it, +inf
x_uflow:        dd 0xc2cff1b4               ; -0x1.9fe368p6f: below it, +0

section .text
gp10x_expf:
    movd    eax, xmm0
    mov     ecx, eax
    shr     ecx, 20
    and     ecx, 0x7ff                  ; abstop = top12(x) & 0x7ff
    cmp     ecx, 0x42b                  ; top12(88.0f)
    jae     .edge
.main:
    cvtss2sd xmm0, xmm0                 ; xd
    mulsd   xmm0, [rel invln2_n]        ; z = InvLn2N * xd
    movsd   xmm1, xmm0
    addsd   xmm1, [rel shift]           ; kd = z + SHIFT (rounded to an integer in the low bits)
    movq    rax, xmm1                   ; ki = asuint64(kd)
    subsd   xmm1, [rel shift]           ; kd -= SHIFT
    subsd   xmm0, xmm1                  ; r = z - kd
    mov     ecx, eax
    and     ecx, 31                     ; ki % N
    lea     rdx, [rel exp2f_tab]
    mov     rdx, [rdx + rcx * 8]
    shl     rax, 47                     ; ki << (52 - 5)
    add     rdx, rax                    ; t
    movq    xmm3, rdx                   ; s = asdouble(t)
    movsd   xmm1, [rel c0]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel c1]              ; z = C[0] * r + C[1]
    movsd   xmm2, xmm0
    mulsd   xmm2, xmm0                  ; r2 = r * r
    mulsd   xmm0, [rel c2]
    addsd   xmm0, [rel one]             ; y = C[2] * r + 1
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1                  ; y = z * r2 + y
    mulsd   xmm0, xmm3                  ; y = y * s
    cvtsd2ss xmm0, xmm0                 ; (float) y
    ret
.edge:
    cmp     eax, 0xff800000             ; -inf
    je      .zero
    cmp     ecx, 0x7f8                  ; inf or NaN: x + x
    jae     .twice
    ucomiss xmm0, [rel x_oflow]
    ja      .inf
    movss   xmm1, [rel x_uflow]
    ucomiss xmm1, xmm0                  ; x < -0x1.9fe368p6f
    ja      .zero
    jmp     .main
.twice:
    addss   xmm0, xmm0
    ret
.inf:
    mov     eax, 0x7f800000
    movd    xmm0, eax
    ret
.zero:
    xorps   xmm0, xmm0
    ret
