; ============================================================================
; f16_sse2.inc - exact IEEE half <-> single conversions without F16C (SSE2 and integer code), for CPUs such as the
; P106 mining rig's Kaby Lake Celeron, which have neither AVX nor F16C.
;
;   H2F4S v, t1, t2, t3   v = 4 x fp16, each zero-extended in a 32-bit lane -> 4 x float32, the same bits as F16C's
;                     vcvtph2ps for all 65,536 inputs (p106/tests/f16_exhaustive.asm): shared/matmul_sse2.asm's H2F4
;                     method plus the quiet bit vcvtph2ps sets on signalling NaNs. Needs MXCSR.DAZ = 0. Clobbers t1-t3.
;   f32_to_f16_rne    eax = float32 bits -> ax = fp16 bits, round to nearest even, as vcvtps2ph with imm8 0:
;                     overflow to +-inf, subnormal halves, NaN kept quiet. Clobbers ecx, edx, r11.
;
; Include once per object inside a code section; it emits the routine and its constants (file-local labels).
; ============================================================================

%macro H2F4S 4
    movdqa  %2, %1
    pand    %2, [rel f16s_8000]
    pxor    %1, %2                      ; v  = magnitude
    pslld   %2, 16                      ; t1 = sign bit in place
    movdqa  %3, %1
    pand    %3, [rel f16s_7c00]
    pcmpeqd %3, [rel f16s_7c00]         ; t2 = (exp == 31)  [inf / nan]
    movdqa  %4, %1
    pand    %4, [rel f16s_03ff]
    pcmpeqd %4, [rel f16s_zero]         ; t3 = (mantissa == 0)
    pandn   %4, %3                      ; t3 = NaN lanes
    pand    %4, [rel f16s_quiet]        ; t3 = the float quiet bit for NaN lanes (F16C quiets signalling NaNs)
    pand    %3, [rel f16s_7f800000]     ; t2 = exponent 255 for inf / nan lanes
    pslld   %1, 13
    mulps   %1, [rel f16s_2p112]        ; rebias (and normalize subnormals)
    por     %1, %3
    por     %1, %2
    por     %1, %4
%endmacro

; eax = float32 bits -> ax = half bits (upper bits of eax cleared)
f32_to_f16_rne:
    mov     edx, eax
    shr     edx, 16
    and     edx, 0x8000                 ; sign
    and     eax, 0x7fffffff
    cmp     eax, 0x7f800000
    jae     .infnan
    cmp     eax, 0x477ff000             ; >= 65520.0 rounds to infinity
    jae     .inf
    cmp     eax, 0x38800000             ; >= 2^-14: a normal half
    jae     .normal
    cmp     eax, 0x33000000             ; <= 2^-25: rounds to zero (2^-25 is a tie, zero is even)
    jbe     .zero
    ; subnormal half: m = mant24 >> (126 - e), rounded to nearest even
    push    rbx
    mov     ecx, eax
    shr     ecx, 23                     ; e (102..112)
    and     eax, 0x007fffff
    or      eax, 0x00800000             ; mant24
    neg     ecx
    add     ecx, 126                    ; s = 126 - e (14..24)
    mov     ebx, eax
    shr     eax, cl                     ; h
    mov     r11d, 1
    shl     r11d, cl
    dec     r11d
    and     ebx, r11d                   ; remainder
    shr     r11d, 1
    inc     r11d                        ; half = 1 << (s-1)
    cmp     ebx, r11d
    jb      .sub_done
    ja      .sub_up
    test    eax, 1
    jz      .sub_done
.sub_up:
    inc     eax
.sub_done:
    pop     rbx
    or      eax, edx
    ret
.normal:
    mov     ecx, eax
    sub     eax, 0x38000000             ; rebias: (e - 112) in the exponent field
    shr     eax, 13
    and     ecx, 0x1fff                 ; the 13 dropped bits
    cmp     ecx, 0x1000
    jb      .done
    ja      .up
    test    eax, 1
    jz      .done
.up:
    inc     eax                         ; a carry into the exponent is correct, up to 0x7c00
.done:
    or      eax, edx
    ret
.inf:
    mov     eax, 0x7c00
    or      eax, edx
    ret
.zero:
    mov     eax, edx
    ret
.infnan:
    je      .inf
    shr     eax, 13
    and     eax, 0x03ff
    or      eax, 0x7e00                 ; NaN: quiet, top payload bits kept
    or      eax, edx
    ret

[section .rodata]
align 16
f16s_8000:       times 4 dd 0x00008000
f16s_7c00:       times 4 dd 0x00007C00
f16s_7f800000:   times 4 dd 0x7F800000
f16s_2p112:      times 4 dd 0x77800000       ; 2^112
f16s_absmask:    times 4 dd 0x7fffffff
f16s_03ff:       times 4 dd 0x000003ff
f16s_zero:       times 4 dd 0
f16s_quiet:      times 4 dd 0x00400000
__SECT__
