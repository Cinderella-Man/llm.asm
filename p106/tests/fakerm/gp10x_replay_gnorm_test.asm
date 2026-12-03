; ============================================================================
; gp10x_replay_gnorm_test.asm - the Gated DeltaNet output's gated norm replayed from the census (LA55): launch 19 of a
; verify pass on card 0, gated_rms_norm_f32 (llama-server.128) with its 116-byte census block (192 rows of 128: 48
; heads x 4 tokens, contiguous; eps 1e-6), only x (offset 0), the norm weights blk.0.ssm_norm (32), the gate z (40)
; and dst (72) moved to this test's buffers. The kernel, per row: scale = rsqrt(mean(x * x) + eps), dst = scale * x *
; w * sigmoid(z). Inputs: x and z uniform in [-4, 4), w in [0.5, 1.5). The CPU: the sigmoid with glibc's expf
; (gp10x_expf), the rest in double; each output within 1e-5 of it, relative.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU leaves out the gate (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_gnorm_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL != 4 || RB_REL0_OFF != 0 || RB_REL1_OFF != 32 || RB_REL2_OFF != 40 || RB_REL3_OFF != 72
%error "the include is not the gated norm launch this test checks (x, w, z, dst at 0, 32, 40, 72)"
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module
extern gp10x_expf

; the shape from the census's block: ncols @80, ne1 @88, ne2 @96, nrows @104, the strides @8 .. @24 and @48 .. @64
%define NC          RB_W32_80
%define NROW        RB_W32_104
%if RB_W32_8 != NC || RB_W32_16 != NC * RB_W32_88 || RB_W32_48 != NC || RB_W32_56 != NC * RB_W32_88 || NROW != RB_W32_88 * RB_W32_96
%error "the census's strides are not the contiguous rows this test lays its buffers out as"
%endif
%define N           (NC * NROW)                 ; outputs, x and z values
%define NY          N                           ; x
%define NWB         (N * 4)                     ; z's bytes
%define NP          NC                          ; the norm weights
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: gated_rms_norm_f32 with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_tol:      dq 1.0e-5
d_tiny:     dq 1.0e-30
d_one:      dq 1.0
f_scale:    dd 0x33800000                       ; 2^-24
f_two:      dd 2.0
f_one:      dd 1.0
f_eight:    dd 8.0
f_four:     dd 4.0
f_half_n:   dd 0.5

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
hx:         resq 1                              ; host copies of x, z and the norm weights
hw:         resq 1
hp:         resq 1
vp:         resq 1                              ; the norm weights in VRAM

section .text
global _start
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
    inc     r15d                                ; 2: load the module
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 3: find the census's kernel by its name
    lea     rdi, [mr]
    lea     rsi, [rb_name]
    call    gp10x_module_find
    test    eax, eax
    js      .fail
    mov     r14d, eax
    inc     r15d                                ; 4: buffers
    mov     edi, NY * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; y (VRAM)
    mov     edi, N * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax                            ; dst (VRAM)
    mov     edi, NWB
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    push    rax                                 ; [rsp + 8] after the next push: the weights (VRAM)
    sub     rsp, 8
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; host: the marker, then the read-back
    mov     edi, NY * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hx], rax
    mov     edi, NWB
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hw], rax
    mov     edi, NP * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hp], rax
    mov     edi, NP * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [vp], rax
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: x and z = u * 8 - 4, w = u + 0.5, u = (xorshift >> 40) * 2^-24 in [0, 1)
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [hx]
    mov     ecx, NY
    call    gen_w
    mov     rdi, [hw]
    mov     ecx, N
    call    gen_w
    mov     rdi, [hp]
    mov     ecx, NP
    call    gen_n
    ; y and the weights to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [hx]
    mov     edx, NY * 4
    call    gpu_dma_copy
    mov     rdi, [rsp + 8]
    mov     rsi, [hw]
    mov     edx, NWB
    call    gpu_dma_copy
    mov     rdi, [vp]
    mov     rsi, [hp]
    mov     edx, NP * 4
    call    gpu_dma_copy
    mov     rdi, r13
    mov     eax, MARK
    mov     ecx, N
    rep     stosd
    sfence
    mov     rdi, rbp
    mov     rsi, r13
    mov     edx, N * 4
    call    gpu_dma_copy
    inc     r15d                                ; 5: the launch, as the census recorded it
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_GRID_X], RB_GRID_X
    mov     dword [rsi + LP_GRID_Y], RB_GRID_Y
    mov     dword [rsi + LP_GRID_Z], RB_GRID_Z
    mov     dword [rsi + LP_BLOCK_X], RB_BLOCK_X
    mov     dword [rsi + LP_BLOCK_Y], RB_BLOCK_Y
    mov     dword [rsi + LP_BLOCK_Z], RB_BLOCK_Z
    mov     dword [rsi + LP_SMEM], RB_SMEM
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
    lea     rdi, [rbx + W_CB0 + 0x140]          ; the census's block, then its three pointers
    lea     rsi, [rb_block]
    mov     ecx, RB_BYTES
    rep     movsb
    lea     r8, [rbx + W_CB0 + 0x140]
    mov     [r8 + RB_REL0_OFF], r12             ; x
    mov     rax, [vp]
    mov     [r8 + RB_REL1_OFF], rax             ; the norm weights
    mov     rax, [rsp + 8]
    mov     [r8 + RB_REL2_OFF], rax             ; z
    mov     [r8 + RB_REL3_OFF], rbp             ; dst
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
    inc     r15d                                ; 6: read back and compare with the CPU
    mov     rdi, r13
    mov     rsi, rbp
    mov     edx, N * 4
    call    gpu_dma_copy
    mov     rsi, [hx]
    mov     rdi, [hw]
    xor     edx, edx                            ; outputs still holding the marker
    xor     r10d, r10d                          ; row
.row:
    cmp     r10d, NROW
    jae     .done
    imul    r11d, r10d, NC                      ; the row's first value
    mov     rsi, [hx]
    xorpd   xmm6, xmm6
    xor     ecx, ecx
.sq:
    lea     eax, [r11d + ecx]
    cvtss2sd xmm0, [rsi + rax * 4]
    mulsd   xmm0, xmm0
    addsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, NC
    jb      .sq
    mov     eax, NC
    cvtsi2sd xmm0, eax
    divsd   xmm6, xmm0
    lea     rax, [rb_block + 112]               ; the census's eps
    cvtss2sd xmm0, [rax]
    addsd   xmm6, xmm0
    sqrtsd  xmm6, xmm6
    movsd   xmm0, [d_one]
    divsd   xmm0, xmm6
    movapd  xmm6, xmm0                          ; scale
    xor     r9d, r9d                            ; column
.col:
    cmp     r9d, NC
    jae     .rownext
    lea     r14d, [r11d + r9d]                  ; the value's index
    push    rdx                                 ; the marker count (expf uses rdx)
    mov     rdi, [hw]
    mov     eax, [rdi + r14 * 4]
%ifndef REPLAY_BREAK
    xor     eax, 0x80000000
    movd    xmm0, eax
    call    gp10x_expf                          ; expf(-z), as glibc
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [d_one]
    movsd   xmm1, [d_one]
    divsd   xmm1, xmm0                          ; sigmoid(z)
%else
    movsd   xmm1, [d_one]
%endif
    pop     rdx
    mov     rsi, [hx]
    cvtss2sd xmm0, [rsi + r14 * 4]
    mulsd   xmm0, xmm6
    mov     rdi, [hp]
    cvtss2sd xmm2, [rdi + r9 * 4]               ; w
    mulsd   xmm0, xmm2
    mulsd   xmm0, xmm1                          ; the CPU's value
    cmp     dword [r13 + r14 * 4], MARK
    jne     .cmp
    inc     edx
    jmp     .cnext
.cmp:
    movapd  xmm7, xmm0
    andpd   xmm7, [abs_mask]
    mulsd   xmm7, [d_tol]
    addsd   xmm7, [d_tiny]
    cvtss2sd xmm4, [r13 + r14 * 4]
    subsd   xmm4, xmm0
    andpd   xmm4, [abs_mask]
    ucomisd xmm4, xmm7
    mov     eax, r14d
    ja      .wrong
.cnext:
    inc     r9d
    jmp     .col
.rownext:
    inc     r10d
    jmp     .row
.done:
    cmp     edx, N
    je      .unrun
    test    edx, edx
    jnz     .fail
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.wrong:
    mov     r12d, eax                           ; the float's index
    cvtsd2ss xmm0, xmm0
    movd    r14d, xmm0
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [r13 + r12 * 4]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, r14d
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

; gen(rdi = floats, ecx = count, rax = xorshift state) -> rax = state: u * 2 - 1
gen:
    call    next_u
    mulss   xmm0, [f_two]
    subss   xmm0, [f_one]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen
    ret

; gen_w(rdi = floats, ecx = count, rax) -> rax: u * 8 - 4
gen_w:
    call    next_u
    mulss   xmm0, [f_eight]
    subss   xmm0, [f_four]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen_w
    ret

; gen_n(rdi = floats, ecx = count, rax) -> rax: u + 0.5
gen_n:
    call    next_u
    addss   xmm0, [f_half_n]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen_n
    ret

; next_u(rax = state) -> rax = next state, xmm0 = u in [0, 1) (24 bits); clobbers rdx
next_u:
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 40
    cvtsi2ss xmm0, edx
    mulss   xmm0, [f_scale]
    ret
