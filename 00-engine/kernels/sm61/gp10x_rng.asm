; ============================================================================
; gp10x_rng.asm - the random draws of Miner Llama's on-card sampler, bit for bit, on the host. With -bs the card samples
; from the probabilities with one uniform number per token that the host draws (src/llama-sampler.cpp):
;   float(std::uniform_real_distribution<double>(0, 1)(rng)), rng a std::mt19937,
; and with llama_sampler_set_pos (Miner Llama's position-keyed draws) rng is seeded per position by a splitmix64 of
; (seed, position). Since the port runs Miner Llama's own kernels, the same draws let it pick the same tokens.
;
;   gp10x_mt_seed(rdi = MT state (MT_SIZE bytes), esi = seed)        std::mt19937::seed
;   gp10x_mt_next(rdi = MT state) -> eax                             one 32-bit output (operator())
;   gp10x_uniform(rdi = MT state) -> xmm0 (float)                    float(uniform_real_distribution<double>(0,1)(rng)):
;                                                                    libstdc++'s generate_canonical<double, 53>: two
;                                                                    outputs, g1 + g2 * 2^32 in double, / 2^64, below 1
;   gp10x_uniform_d(rdi = MT state) -> xmm0 (double)                 the same draw, kept in double (the host dist
;                                                                    sampler's uniform_real_distribution<double>)
;   gp10x_uniform_f(rdi = MT state) -> xmm0 (float)                  uniform_real_distribution<float>(0,1)(rng):
;                                                                    generate_canonical<float, 24>: one output, to
;                                                                    float, / 2^32, below 1 (the verifier's draws)
;   gp10x_pos_seed(edi = seed, esi = position) -> eax                 llama_sampler_pos_seed (splitmix64)
;   gp10x_pos_uniform(rdi = MT state (scratch), esi = seed, edx = position) -> xmm0   llama_sampler_pos_uniform
; SSE2 only. Clobbers rax, rcx, rdx, rsi, r8-r11, xmm0-xmm2.
; ============================================================================
bits 64
default rel

%define MT_N        624
%define MT_M        397
%define MT_INDEX    (MT_N * 4)          ; u32 after the 624 words
%define MT_SIZE     (MT_N * 4 + 8)

global gp10x_mt_seed, gp10x_mt_next, gp10x_uniform, gp10x_uniform_d, gp10x_uniform_f, gp10x_pos_seed, gp10x_pos_uniform

section .rodata
align 8
two32:      dq 0x41f0000000000000       ; 2^32
two_m64:    dq 0x3bf0000000000000       ; 2^-64
one:        dq 0x3ff0000000000000       ; 1.0
below_one:  dq 0x3fefffffffffffff       ; nextafter(1.0, 0.0)
two32_f:    dd 0x4f800000               ; 2^32 (float)
one_f:      dd 0x3f800000               ; 1.0f
below_one_f: dd 0x3f7fffff              ; nextafterf(1.0f, 0.0f)

section .text
gp10x_mt_seed:
    mov     [rdi], esi
    mov     ecx, 1
.l:
    mov     eax, [rdi + rcx * 4 - 4]
    mov     edx, eax
    shr     edx, 30
    xor     eax, edx
    imul    eax, eax, 1812433253
    add     eax, ecx
    mov     [rdi + rcx * 4], eax
    inc     ecx
    cmp     ecx, MT_N
    jb      .l
    mov     dword [rdi + MT_INDEX], MT_N
    ret

; regenerate the 624 words (the standard twist)
mt_twist:
    xor     ecx, ecx
.l:
    mov     eax, [rdi + rcx * 4]
    and     eax, 0x80000000
    lea     edx, [rcx + 1]
    cmp     edx, MT_N
    jb      .n1
    xor     edx, edx
.n1:
    mov     r8d, [rdi + rdx * 4]
    and     r8d, 0x7fffffff
    or      eax, r8d                    ; y
    lea     edx, [rcx + MT_M]
    cmp     edx, MT_N
    jb      .n2
    sub     edx, MT_N
.n2:
    mov     r8d, [rdi + rdx * 4]
    mov     r9d, eax
    shr     r9d, 1
    xor     r8d, r9d
    test    eax, 1
    jz      .even
    xor     r8d, 0x9908b0df
.even:
    mov     [rdi + rcx * 4], r8d
    inc     ecx
    cmp     ecx, MT_N
    jb      .l
    mov     dword [rdi + MT_INDEX], 0
    ret

gp10x_mt_next:
    cmp     dword [rdi + MT_INDEX], MT_N
    jb      .have
    call    mt_twist
.have:
    mov     ecx, [rdi + MT_INDEX]
    mov     eax, [rdi + rcx * 4]
    inc     ecx
    mov     [rdi + MT_INDEX], ecx
    ; tempering
    mov     edx, eax
    shr     edx, 11
    xor     eax, edx
    mov     edx, eax
    shl     edx, 7
    and     edx, 0x9d2c5680
    xor     eax, edx
    mov     edx, eax
    shl     edx, 15
    and     edx, 0xefc60000
    xor     eax, edx
    mov     edx, eax
    shr     edx, 18
    xor     eax, edx
    ret

gp10x_uniform:
    call    gp10x_uniform_d
    cvtsd2ss xmm0, xmm0                 ; (float)
    ret

gp10x_uniform_d:
    call    gp10x_mt_next
    mov     r10d, eax                   ; g1 (zero-extended)
    call    gp10x_mt_next
    mov     eax, eax                    ; g2
    cvtsi2sd xmm1, rax
    mulsd   xmm1, [rel two32]           ; g2 * 2^32 (exact)
    cvtsi2sd xmm0, r10
    addsd   xmm0, xmm1                  ; g1 + g2 * 2^32, rounded to double as libstdc++ does
    mulsd   xmm0, [rel two_m64]         ; / 2^64 (exact)
    ucomisd xmm0, [rel one]
    jb      .ok
    movsd   xmm0, [rel below_one]
.ok:
    ret

gp10x_uniform_f:
    call    gp10x_mt_next
    mov     eax, eax
    cvtsi2ss xmm0, rax                  ; float(g), rounded to nearest (g * 1.0f added to 0.0f: the same)
    divss   xmm0, [rel two32_f]         ; / 2^32 in float (exact)
    ucomiss xmm0, [rel one_f]
    jb      .ok
    movss   xmm0, [rel below_one_f]     ; g rounded up to 2^32
.ok:
    ret

gp10x_pos_seed:
    mov     eax, edi
    shl     rax, 32
    mov     ecx, esi                    ; (uint32_t) pos, zero-extended
    xor     rax, rcx
    mov     rcx, 0x9e3779b97f4a7c15
    add     rax, rcx
    mov     rcx, rax
    shr     rcx, 30
    xor     rax, rcx
    mov     rcx, 0xbf58476d1ce4e5b9
    imul    rax, rcx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     rcx, 0x94d049bb133111eb
    imul    rax, rcx
    mov     rcx, rax
    shr     rcx, 31
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 32
    xor     eax, ecx
    ret

gp10x_pos_uniform:
    push    rdi
    mov     r11, rdi
    mov     edi, esi
    mov     esi, edx
    call    gp10x_pos_seed
    mov     rdi, r11
    mov     esi, eax
    call    gp10x_mt_seed
    pop     rdi
    jmp     gp10x_uniform
