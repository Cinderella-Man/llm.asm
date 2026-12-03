; ============================================================================
; gp10x_quant_test.asm - the activation quantizer every quantized matrix product starts from, one of Miner Llama's
; compiled kernels, on real inputs, every output byte checked against the CPU: quantize_q8_1 (ggml-cuda quantize.cu)
; from the module image test_module (llama-server.30). Per block of 32 values: amax = the largest |x|, d = amax / 127,
; q = roundf(x / d) (0 when amax is 0), sum = the q's sum, then block_q8_1 = { half d, half d * sum, int8 q[32] }.
; The fork compiles its CUDA code with -use_fast_math, and the cubin shows what that makes of it: d = amax * (1/127)
; (FMUL32I by 0.0078740157), x / d = x * MUFU.RCP(d) (an approximate reciprocal, within 1 ulp, not reproducible
; bit for bit on the CPU), roundf as trunc(t + copysign(0.5, t)) added toward zero (exact). So the check is: d's half
; exactly (amax * (1/127) rounded to nearest, then to half by nearest even in software: the Celeron has no F16C);
; d * sum's half exactly, from the card's own q's; every q exactly roundf(x / d), except where x / d lies within the
; reciprocal's error (4 ulp allowed) of a rounding boundary, where either neighbour is accepted (counted and printed,
; with how many the card rounded the other way). Block 3 of every row is planted with exact ties (largest 508 = 127 * 4,
; so d = 4 exactly, and 31 values (k + 0.5) * 4): 744 q's where both neighbours are right; on the card, the count
; rounded the other way says how its reciprocal of 4 came out (0 if exact).
; The shape is Flash-Next's row length: rows of 2,560 (ne0) of which 2,500 hold values (ne00: a partial block and an
; all-zero block per row), a source row stride of 2,504 floats, and 4 x 3 x 2 rows through ne1 and a fast-division
; constant for ne2 (uint3 at offset 60); 69,120 output bytes.
;   -DSELFTEST: the kernel is emulated on the CPU, thread by thread as the kernel indexes (from the parameter block as
;   written), with a correctly rounded reciprocal, into the read-back buffer, and the same check runs;
;   -DSELFTEST_BREAK also corrupts one byte; -DSELFTEST_ALT rounds exact ties toward zero instead (the other neighbour,
;   which the check must accept: "744 of them the other neighbour").
;   -DREPLAY -DREPLAY_INC='"<include>"' (LA55): a launch of the census's replay table instead (replay_block.py): the
;   shape, the grid and the parameter block exactly as Miner Llama's census recorded them, only x and vy moved to this
;   test's buffers; the same inputs (ties planted in block 3 of each row) and the same check.
; Exit 0 and "quantize_q8_1 output ok: 69120 bytes ..." on a card. Exit 3 and "quantize_q8_1 launched; its output was
; not written" when nothing changed (the fake GPU). Exit 1 otherwise.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module

%ifdef REPLAY
%include REPLAY_INC
%define NE00        RB_W32_16                   ; the census's ne00, s01, ne0, ne1 and ne2 (its fast division's divisor)
%define S01         RB_W32_24
%define NE0         RB_W32_48
%define NE1         RB_W32_56
%define NE2         RB_W32_68
%define NE3         1
%if RB_NREL != 2 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_W32_32 != S01 * NE1 || RB_W32_40 != S01 * NE1 * NE2
%error "the include is not a contiguous quantize_q8_1 launch with x at 0 and vy at 8"
%endif
%if RB_GRID_X != (NE0 + 255) / 256 || RB_GRID_Y != NE1 || RB_GRID_Z != NE2 * NE3 || RB_BLOCK_X != 256
%error "the census's grid is not the one this test computes from the shape"
%endif
%else
%define NE00        2500
%define NE0         2560
%define S01         2504
%define NE1         4
%define NE2         3
%define NE3         2
%endif
%define ROWS        (NE1 * NE2 * NE3)
%define NX          (S01 * ROWS)                ; source floats
%define NBLK        (NE0 / 32 * ROWS)           ; output blocks
%define NOUT        (NBLK * 36)                 ; output bytes
%define MARKB       0xa5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
%ifdef REPLAY
%define name rb_name
%assign NOUT_V NOUT
%defstr NOUT_S NOUT_V
%else
name:       db "_Z13quantize_q8_1PKfPvlllllj5uint3", 0
%define NOUT_S "69120"
%endif
s_fail:     db "quantize_q8_1 test failed at step ", 0
s_ok:       db "quantize_q8_1 output ok: ", NOUT_S, " bytes (d and d * sum exactly the CPU's, every q roundf(x / d) within the reciprocal's error; ", 0
s_ok2:      db " q near a rounding boundary, ", 0
s_ok3:      db " of them the other neighbour)", 10, 0
s_unrun:    db "quantize_q8_1 launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "quantize_q8_1 output differs from the CPU's at byte ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 8
dhalf:      dq 0.5
dmhalf:     dq -0.5
tolr:       dq 0x3EA0000000000000                  ; 2^-21: four ulp of a float, relative
rcp127:     dd 0x3c010204                          ; 1/127 as the kernel's FMUL32I has it
fone:       dd 1.0
fhalf:      dd 0.5
absmask:    dd 0x7fffffff

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
xh:         resq 1                              ; the host copy of x
vals:       resd 32
got:        resd 1                              ; the first wrong byte's value, and the CPU's
expv:       resd 1
nearq:      resd 1                              ; q's within the reciprocal's error of a rounding boundary
otherq:     resd 1                              ; of those, the ones rounded to the other neighbour

section .text
global _start

; roundf(xmm0) -> eax (half away from zero, exact for |x| < 2^23)
roundf_i:
    cvttss2si eax, xmm0
    cvtsi2ss xmm1, eax
    movss   xmm2, xmm0
    subss   xmm2, xmm1                          ; the remainder, exact
    comiss  xmm2, [fhalf]
%ifdef SELFTEST_ALT
    jbe     .lo                                 ; (the control: ties toward zero, the other neighbour)
%else
    jb      .lo
%endif
    inc     eax
    ret
.lo:
    movss   xmm1, [fhalf]
    xorps   xmm3, xmm3
    subss   xmm3, xmm1                          ; -0.5
    comiss  xmm3, xmm2                          ; remainder <= -0.5
%ifdef SELFTEST_ALT
    jbe     .r
%else
    jb      .r
%endif
    dec     eax
.r:
    ret

; float (xmm0) -> half bits in eax, rounded to nearest even (zeros, normals, subnormals, overflow to infinity)
f2h:
    movd    ecx, xmm0
    mov     eax, ecx
    shr     eax, 16
    and     eax, 0x8000                         ; sign
    mov     edx, ecx
    shr     edx, 23
    and     edx, 0xff                           ; exponent
    and     ecx, 0x7fffff                       ; mantissa
    test    edx, edx
    jz      .done                               ; zero or a float subnormal: zero
    sub     edx, 127 - 15                       ; the half's exponent
    cmp     edx, 31
    jge     .inf
    cmp     edx, 0
    jg      .normal
    cmp     edx, -10
    jl      .done
    or      ecx, 0x800000                       ; subnormal half: shift = 14 - he
    push    rbx
    mov     ebx, ecx
    mov     ecx, 14
    sub     ecx, edx
    mov     edx, ebx
    shr     edx, cl                             ; the half's mantissa
    mov     r8d, 1
    shl     r8d, cl
    dec     r8d
    and     ebx, r8d                            ; the remainder
    mov     r9d, 1
    dec     ecx
    shl     r9d, cl                             ; halfway
    cmp     ebx, r9d
    ja      .sup
    jb      .sdone
    test    edx, 1
    jz      .sdone
.sup:
    inc     edx
.sdone:
    pop     rbx
    or      eax, edx
    ret
.normal:
    mov     r8d, ecx
    shr     r8d, 13                             ; the half's mantissa
    and     ecx, 0x1fff                         ; the remainder
    shl     edx, 10
    add     edx, r8d
    cmp     ecx, 0x1000
    ja      .up
    jb      .nd
    test    r8d, 1
    jz      .nd
.up:
    inc     edx                                 ; a carry runs into the exponent, as it should
.nd:
    cmp     edx, 0x7c00
    jae     .inf
    or      eax, edx
    ret
.inf:
    or      eax, 0x7c00
.done:
    ret

; roundf of a double (xmm0) -> eax (half away from zero); uses xmm1, xmm2
roundd_i:
    cvttsd2si eax, xmm0
    cvtsi2sd xmm1, eax
    movsd   xmm2, xmm0
    subsd   xmm2, xmm1                          ; the remainder, exact
    comisd  xmm2, [dhalf]
    jb      .lo
    inc     eax
    ret
.lo:
    comisd  xmm2, [dmhalf]
    ja      .r
    dec     eax
.r:
    ret

; amax of vals[32] -> xmm4, d = amax * (1/127) as the kernel computes it -> xmm5
block_d:
    xorps   xmm4, xmm4
    movss   xmm6, [absmask]                     ; (andps with memory wants 16-byte alignment: the mask in a register)
    xor     ecx, ecx
.am:
    movss   xmm0, [vals + rcx * 4]
    andps   xmm0, xmm6
    maxss   xmm4, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .am
    movss   xmm5, xmm4
    mulss   xmm5, [rcp127]
    ret

; rdi = the card's block (36 bytes), vals[32] = its inputs -> eax = -1 when the block holds what the kernel computes,
; else the offset in the block of the first wrong byte, with [got] and [expv] set; [nearq] counts the ambiguous q's
check_block:
    push    rbx
    push    r12
    mov     r12, rdi
    call    block_d
    movss   xmm0, xmm5
    call    f2h
    movzx   edx, word [r12]
    cmp     eax, edx
    je      .dok
    mov     [got], edx
    mov     [expv], eax
    xor     eax, eax
    jmp     .out
.dok:
    xor     ebx, ebx                            ; the sum of the card's q's
    xor     ecx, ecx
.q:
    xor     r8d, r8d                            ; the range a q may take: [r8d, r9d]
    xor     r9d, r9d
    xorps   xmm0, xmm0
    ucomiss xmm4, xmm0
    je      .qc                                 ; amax == 0: q = 0
    cvtss2sd xmm0, [vals + rcx * 4]
    cvtss2sd xmm1, xmm5
    divsd   xmm0, xmm1                          ; t = x / d, to double precision
    movsd   xmm8, xmm0
    movq    rax, xmm0
    btr     rax, 63
    movq    xmm9, rax
    mulsd   xmm9, [tolr]                        ; the reciprocal's error at t
    subsd   xmm0, xmm9
    call    roundd_i
    mov     r8d, eax
    movsd   xmm0, xmm8
    addsd   xmm0, xmm9
    call    roundd_i
    mov     r9d, eax
    cmp     r8d, r9d
    je      .qc
    inc     dword [nearq]
    movsd   xmm0, xmm8
    call    roundd_i                            ; roundf(x / d) itself
    movsx   edx, byte [r12 + 4 + rcx]
    cmp     eax, edx
    je      .qc
    inc     dword [otherq]
.qc:
    movsx   eax, byte [r12 + 4 + rcx]
    add     ebx, eax
    cmp     eax, r8d
    jl      .qbad
    cmp     eax, r9d
    jg      .qbad
    inc     ecx
    cmp     ecx, 32
    jb      .q
    cvtsi2ss xmm0, ebx
    mulss   xmm0, xmm5                          ; d * sum, from the card's q's
    call    f2h
    movzx   edx, word [r12 + 2]
    cmp     eax, edx
    je      .ok
    mov     [got], edx
    mov     [expv], eax
    mov     eax, 2
    jmp     .out
.qbad:
    movzx   eax, byte [r12 + 4 + rcx]
    mov     [got], eax
    movzx   r8d, r8b
    mov     [expv], r8d
    lea     eax, [rcx + 4]
    jmp     .out
.ok:
    mov     eax, -1
.out:
    pop     r12
    pop     rbx
    ret

%ifdef SELFTEST
; the kernel's arithmetic on vals[32] into rdi (36 bytes), with a correctly rounded reciprocal where the card has
; MUFU.RCP: d = amax * (1/127), q = roundf(x * (1 / d)), then the halves of d and d * sum
quant_block:
    push    rbx
    push    r12
    mov     r12, rdi
    call    block_d
    movss   xmm7, [fone]
    divss   xmm7, xmm5                          ; 1 / d
    xor     ebx, ebx
    xor     ecx, ecx
.q:
    xor     eax, eax
    xorps   xmm0, xmm0
    ucomiss xmm4, xmm0
    je      .qz
    movss   xmm0, [vals + rcx * 4]
    mulss   xmm0, xmm7
    call    roundf_i
.qz:
    mov     [r12 + 4 + rcx], al
    movsx   eax, al
    add     ebx, eax
    inc     ecx
    cmp     ecx, 32
    jb      .q
    movss   xmm0, xmm5
    call    f2h
    mov     [r12], ax
    cvtsi2ss xmm0, ebx
    mulss   xmm0, xmm5
    call    f2h
    mov     [r12 + 2], ax
    pop     r12
    pop     rbx
    ret
%endif

_start:
    mov     rax, [rsp]
    cmp     rax, 2
    jb      .quiet
    mov     rax, [rsp + 16]
    cmp     word [rax], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
    and     rsp, -16
    mov     r15d, 1
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 2: load
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 3: find the kernel
    lea     rdi, [mr]
    lea     rsi, [name]
    call    gp10x_module_find
    test    eax, eax
    js      .fail
    mov     r14d, eax
    inc     r15d                                ; 4: buffers
    mov     edi, NX * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; x (VRAM)
    mov     edi, NOUT + 0x1000
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax                            ; vy (VRAM)
    mov     edi, NX * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [xh], rax
    mov     edi, NOUT + 0x1000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; the marker, then the read-back
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD, bank 0, release, push buffer, semaphore
    ; the inputs: signs mixed, magnitudes 2^-6 .. 2^9 (every block's largest well inside half precision's range)
    mov     rdi, [xh]
    mov     rax, 0x2545F4914F6CDD1D
    xor     ecx, ecx
.gen:
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     r8d, eax
    and     r8d, 0x807fffff
    mov     r9, rax
    shr     r9, 40
    and     r9d, 15                             ; 0 .. 15
    lea     edx, [r9 + 127 - 6]
    shl     edx, 23
    or      r8d, edx
    mov     [rdi + rcx * 4], r8d
    inc     ecx
    cmp     ecx, NX
    jb      .gen
    ; exact ties: block 3 of every row holds 508 = 127 * 4, so d = 4 exactly (508 * (1/127) rounds to 4), and 31
    ; values (k + 0.5) * 4, k = 37 j mod 127, signs alternating: x / d = k + 0.5 exactly, either neighbour accepted
    xor     r10d, r10d
.tie_row:
    mov     eax, r10d
    imul    eax, S01
    lea     rsi, [rdi + rax * 4 + 96 * 4]
    mov     dword [rsi], 0x43fe0000             ; 508.0
    mov     ecx, 1
.tie:
    imul    eax, ecx, 37
    xor     edx, edx
    mov     r8d, 127
    div     r8d                                 ; edx = k
    lea     eax, [rdx * 4 + 2]                  ; (k + 0.5) * 4 = 4k + 2
    cvtsi2ss xmm0, eax
    test    ecx, 1
    jz      .tpos
    movd    eax, xmm0
    or      eax, 0x80000000
    movd    xmm0, eax
.tpos:
    movss   [rsi + rcx * 4], xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .tie
    inc     r10d
    cmp     r10d, ROWS
    jb      .tie_row
    mov     rdi, r12
    mov     rsi, [xh]
    mov     edx, NX * 4
    call    gpu_dma_copy
    mov     rdi, r13
    mov     al, MARKB
    mov     ecx, NOUT
    rep     stosb
    sfence
    mov     rdi, rbp
    mov     rsi, r13
    mov     edx, NOUT
    call    gpu_dma_copy
    inc     r15d                                ; 5: launch
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_GRID_X], (NE0 + 255) / 256
    mov     dword [rsi + LP_GRID_Y], NE1
    mov     dword [rsi + LP_GRID_Z], NE2 * NE3
    mov     dword [rsi + LP_BLOCK_X], 256
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [rbx + W_CB0]
    mov     [rsi + LP_CB0_VA], rax
    lea     rax, [rbx + W_REL]
    mov     [rsi + LP_RELEASE0_VA], rax
    mov     dword [rsi + LP_RELEASE0_PAYLOAD], 0x5106
    lea     rdi, [mr]
    mov     esi, r14d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    lea     rsi, [lp]
    mov     [rsi + LP_CB0_SIZE], eax
    mov     rdi, rbx
    lea     rsi, [mr]
    mov     edx, r14d
    lea     rcx, [lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .fail
    lea     rdi, [rbx + W_CB0]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     r8, [rbx + W_CB0 + 0x140]           ; the parameters, at the cubin's offsets
%ifdef REPLAY
    lea     rdi, [rbx + W_CB0 + 0x140]          ; the census's block, then its two pointers
    lea     rsi, [rb_block]
    mov     ecx, RB_BYTES
    rep     movsb
    lea     r8, [rbx + W_CB0 + 0x140]
    mov     [r8 + RB_REL0_OFF], r12             ; x
    mov     [r8 + RB_REL1_OFF], rbp             ; vy
%else
    mov     [r8 + 0], r12                       ; x
    mov     [r8 + 8], rbp                       ; vy
    mov     qword [r8 + 16], NE00
    mov     qword [r8 + 24], S01
    mov     qword [r8 + 32], S01 * NE1
    mov     qword [r8 + 40], S01 * NE1 * NE2
    mov     qword [r8 + 48], NE0
    mov     dword [r8 + 56], NE1
    lea     rdi, [r8 + 60]
    mov     esi, NE2
    call    fastdiv
%endif
    lea     rdi, [rbx + W_PB]
    mov     rsi, rbx
    call    gp10x_push_launch
    mov     rdi, rax
    lea     rsi, [rbx + W_SEM]
    mov     edx, 1
    call    gp10x_push_sem_release
    lea     rdi, [rbx + W_PB]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [rbx + W_SEM]
    mov     esi, 1
    call    gpu_wait_u64
    cmp     dword [rbx + W_REL], 0x5106
    jne     .fail
    inc     r15d                                ; 6: read back, then check block by block
%ifdef SELFTEST
    call    emulate
%ifdef SELFTEST_BREAK
    xor     byte [r13 + 36 * 7 + 9], 1
%endif
%else
    mov     rdi, r13
    mov     rsi, rbp
    mov     edx, NOUT
    call    gpu_dma_copy
%endif
    xor     ecx, ecx                            ; unrun: every byte still holds the marker
.um:
    cmp     byte [r13 + rcx], MARKB
    jne     .check
    inc     ecx
    cmp     ecx, NOUT
    jb      .um
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.check:
    xor     r10d, r10d                          ; row (i3, i2, i1 in order)
.row:
    cmp     r10d, ROWS
    jae     .good
    mov     eax, r10d
    imul    eax, S01                            ; rows are S01 apart in x for every (i1, i2, i3) here
    mov     rsi, [xh]
    lea     rsi, [rsi + rax * 4]
    xor     r11d, r11d                          ; block in the row
.blk:
    cmp     r11d, NE0 / 32
    jae     .rnext
    xor     ecx, ecx
.v:
    mov     eax, r11d
    shl     eax, 5
    add     eax, ecx                            ; i0
    xorps   xmm0, xmm0
    cmp     eax, NE00
    jae     .vz
    movss   xmm0, [rsi + rax * 4]
.vz:
    movss   [vals + rcx * 4], xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .v
    mov     eax, r10d
    imul    eax, NE0 / 32
    add     eax, r11d
    imul    eax, 36
    mov     r12d, eax                           ; the block's offset in the output
    lea     rdi, [r13 + rax]
    push    rsi
    push    r10
    push    r11
    sub     rsp, 8
    call    check_block
    add     rsp, 8
    pop     r11
    pop     r10
    pop     rsi
    cmp     eax, -1
    jne     .wrong
    inc     r11d
    jmp     .blk
.rnext:
    inc     r10d
    jmp     .row
.good:
    lea     rdi, [s_ok]
    call    sys_write_str
    mov     edi, [nearq]
    call    sys_print_u64
    lea     rdi, [s_ok2]
    call    sys_write_str
    mov     edi, [otherq]
    call    sys_print_u64
    lea     rdi, [s_ok3]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.wrong:                                         ; report the first wrong byte
    add     r12d, eax
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [got]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, [expv]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.fail:
    lea     rdi, [s_fail]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

; init_fastdiv_values (ggml-cuda common.cuh): rdi = uint3 destination, esi = d -> <mp, L, d>
fastdiv:
    xor     ecx, ecx
.l:
    mov     eax, 1
    shl     eax, cl
    cmp     eax, esi
    jae     .have
    inc     ecx
    jmp     .l
.have:
    mov     eax, 1
    shl     rax, cl
    mov     r8d, esi
    sub     rax, r8
    shl     rax, 32
    xor     edx, edx
    div     r8
    inc     eax
    mov     [rdi], eax
    mov     [rdi + 4], ecx
    mov     [rdi + 8], esi
    ret

%ifdef SELFTEST
; quantize_q8_1 on the CPU as the kernel indexes it, from the parameter block (rbx + W_CB0 + 0x140): per (z, y, bx)
; and warp of 32 threads, i0 = bx * 256 + t; i3 = fastdiv(z, ne2), i2 = z - i3 * ne2; i1 = y; i_cont; xi from the
; strides (0 past ne00); the warp's block then quantized into vy at i_cont / 32 (r13 stands for vy)
emulate:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    lea     r15, [rbx + W_CB0 + 0x140]
    xor     ebp, ebp                            ; z
.z:
    cmp     ebp, NE2 * NE3
    jae     .zd
    mov     eax, ebp
    mov     r8d, [r15 + 60]                     ; mp
    mul     r8d
    mov     eax, edx
    add     eax, ebp
    mov     ecx, [r15 + 64]
    shr     eax, cl                             ; i3 = fastdiv(z, ne2)
    mov     r14d, eax
    imul    eax, [r15 + 68]
    mov     r12d, ebp
    sub     r12d, eax                           ; i2
    xor     ebx, ebx                            ; y = i1
.y:
    cmp     ebx, [r15 + 56]
    jae     .yd
    xor     r9d, r9d                            ; i0 of the warp's first thread
.w:
    cmp     r9, [r15 + 48]                      ; ne0
    jae     .wd
    xor     ecx, ecx
.t:
    lea     eax, [r9 + rcx]                     ; i0
    xorps   xmm0, xmm0
    cmp     rax, [r15 + 16]                     ; ne00
    jae     .tz
    mov     r10, r14
    imul    r10, [r15 + 40]
    mov     r11, r12
    imul    r11, [r15 + 32]
    add     r10, r11
    mov     r11, rbx
    imul    r11, [r15 + 24]
    add     r10, r11
    add     r10, rax
    mov     r11, [xh]
    movss   xmm0, [r11 + r10 * 4]
.tz:
    movss   [vals + rcx * 4], xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .t
    ; i_cont of the warp's first thread: ((i3 * ne2 + i2) * ne1 + i1) * ne0 + i0; its block i_cont / 32
    mov     eax, r14d
    imul    eax, [r15 + 68]
    add     eax, r12d
    imul    eax, [r15 + 56]
    add     eax, ebx
    imul    rax, [r15 + 48]
    add     rax, r9
    shr     rax, 5
    imul    rax, rax, 36
    lea     rdi, [r13 + rax]
    push    r9
    sub     rsp, 8
    call    quant_block
    add     rsp, 8
    pop     r9
    add     r9, 32
    jmp     .w
.wd:
    inc     ebx
    jmp     .y
.yd:
    inc     ebp
    jmp     .z
.zd:
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
