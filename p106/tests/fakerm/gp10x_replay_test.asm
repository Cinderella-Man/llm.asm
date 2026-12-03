; ============================================================================
; gp10x_replay_test.asm - the first of Miner Llama's launches replayed from the census (LA55): launch 1 of a verify
; pass on card 0, the hyper-connection mixer's fused norm rms_norm_f32<float, 1024, 1, true, true, false, false, float>
; (llama-server.22), with the parameter block exactly as the census recorded it (replay_block.inc, generated from
; p106/docs/tables/replay_verify_pass.tsv.gz by replay_block.py) and only its three relocated pointers set to this
; test's buffers: x (offset 0), dst (8) and the norm's weights, blk.0.hc_attn_norm (64). Every other value (2,560
; columns, 4 rows of 4 channels, the strides, eps = 1e-6, the weights' fast-division constants: 2,560 columns, 4 rows,
; broadcast over the channels) is the census's. Inputs: x uniform in [-2, 2), the weights uniform in [0.5, 1.5), from
; a xorshift. The CPU computes in double what the kernel computes: per row r and channel c,
; y = x / sqrt(mean(x * x) + eps) * w[r]; each of the 40,960 outputs must be within 1e-5 of it, relative.
; The sizes come from the block itself (columns @16, channels @20, x's row and channel strides @32 and @40, the
; weights' strides @72 and @80, their rows and channels as the divisors of the packed constants @116 and @128; the
; rows are the grid's x), so -DREPLAY_INC='"<include>"' replays the other rms_norm_f32 instances: launch 195, the
; 32-thread one (2 rows of 128, the indexer's key norm), and launch 202, the 128-thread one (24 heads of 256 over 4
; tokens, x read with a row stride of 512, the attention's query norm).
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU reads the weights at column c ^ 1 instead of c (a negative control: must report a
; difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL != 3 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 64
%error "replay_block.inc is not the rms_norm launch this test checks (x at 0, dst at 8, the weights at 64)"
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module

%define NCOLS       RB_W32_16                   ; ncols
%define NROWS       RB_GRID_X                   ; the kernel's rows are its grid x
%define NCH         RB_W32_20                   ; nchannels
%define SROW        RB_W32_32                   ; x's row stride, in floats
%define SCH         RB_W32_40                   ; x's channel stride
%define MSROW       RB_W32_72                   ; the weights' row and channel strides
%define MSCH        RB_W32_80
%define MROWS       RB_W32_116                  ; the weights' rows and channels (the packed divisors' d)
%define MCH         RB_W32_128
%define N           (NCOLS * NROWS * NCH)       ; dst, contiguous
%defstr RB_BX_STR RB_BLOCK_X
%define NX          ((NCH - 1) * SCH + (NROWS - 1) * SROW + NCOLS)
%define NW          ((MCH - 1) * MSCH + (MROWS - 1) * MSROW + NCOLS)
%if RB_W32_24 != 1 || RB_GRID_Y != NCH || RB_GRID_Z != 1 || RB_W32_36 || RB_W32_44 || RB_W32_76 || RB_W32_84 || (NCOLS % 4)
%error "a launch this test does not size: more than one sample, channels beyond the grid, 64-bit strides, or ragged columns"
%endif
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: rms_norm_f32<", RB_BX_STR, "> with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_one:      dq 1.0
d_tol:      dq 1.0e-5
f_scale:    dd 0x33800000                       ; 2^-24
f_four:     dd 4.0
f_two:      dd 2.0
f_half:     dd 0.5

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
hx:         resq 1                              ; host copies of x and the weights
hw:         resq 1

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
    mov     edi, NX * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; x (VRAM)
    mov     edi, N * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax                            ; dst (VRAM)
    mov     edi, NW * 4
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
    mov     edi, NX * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hx], rax
    mov     edi, NW * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hw], rax
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: x = u * 4 - 2, w = u + 0.5, u = (xorshift >> 40) * 2^-24 in [0, 1)
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [hx]
    mov     ecx, NX
    call    gen
    mov     rdi, [hw]
    mov     ecx, NW
    call    gen_w
    ; x and the weights to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [hx]
    mov     edx, NX * 4
    call    gpu_dma_copy
    mov     rdi, [rsp + 8]
    mov     rsi, [hw]
    mov     edx, NW * 4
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
    mov     [r8 + RB_REL1_OFF], rbp             ; dst
    mov     rax, [rsp + 8]
    mov     [r8 + RB_REL2_OFF], rax             ; the weights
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
    xor     r9d, r9d                            ; group g = channel * NROWS + row: dst's row g
    xor     r12d, r12d                          ; row
    xor     r14d, r14d                          ; channel
.grp:
    cmp     r9d, NROWS * NCH
    jae     .done
    imul    r10d, r14d, SCH
    imul    eax, r12d, SROW
    add     r10d, eax                           ; the group's first x
    imul    ebx, r9d, NCOLS                     ; its first output
    push    rdx
    xor     edx, edx
    mov     eax, r14d
    mov     r8d, MCH
    div     r8d
    imul    r11d, edx, MSCH                     ; the weights' channel: channel % MCH
    xor     edx, edx
    mov     eax, r12d
    mov     r8d, MROWS
    div     r8d
    imul    edx, edx, MSROW                     ; and row: row % MROWS
    add     r11d, edx                           ; the group's weights
    pop     rdx
    xorpd   xmm1, xmm1
    xor     ecx, ecx
.sq:
    lea     eax, [r10d + ecx]
    cvtss2sd xmm0, [rsi + rax * 4]
    mulsd   xmm0, xmm0
    addsd   xmm1, xmm0
    inc     ecx
    cmp     ecx, NCOLS
    jb      .sq
    mov     eax, NCOLS
    cvtsi2sd xmm6, eax
    divsd   xmm1, xmm6
    lea     rax, [rb_block + 56]                ; eps (float @56), the census's value
    cvtss2sd xmm0, [rax]
    addsd   xmm1, xmm0
    sqrtsd  xmm1, xmm1
    movsd   xmm2, [d_one]
    divsd   xmm2, xmm1                          ; 1 / sqrt(mean + eps)
    xor     ecx, ecx
.val:
    lea     eax, [ebx + ecx]
    mov     r8d, [r13 + rax * 4]
    cmp     r8d, MARK
    jne     .cmp
    inc     edx
    jmp     .vnext
.cmp:
    lea     r8d, [r10d + ecx]
    cvtss2sd xmm0, [rsi + r8 * 4]
    mulsd   xmm0, xmm2
    mov     r8d, ecx
%ifdef REPLAY_BREAK                             ; negative control: the weights' neighbouring column
    xor     r8d, 1
%endif
    add     r8d, r11d
    cvtss2sd xmm3, [rdi + r8 * 4]
    mulsd   xmm0, xmm3                          ; the CPU's value
    cvtss2sd xmm4, [r13 + rax * 4]
    subsd   xmm4, xmm0
    andpd   xmm4, [abs_mask]
    movapd  xmm5, xmm0
    andpd   xmm5, [abs_mask]
    mulsd   xmm5, [d_tol]
    ucomisd xmm4, xmm5
    ja      .wrong
.vnext:
    inc     ecx
    cmp     ecx, NCOLS
    jb      .val
    inc     r9d
    inc     r12d
    cmp     r12d, NROWS
    jb      .grp
    xor     r12d, r12d
    inc     r14d
    jmp     .grp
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

; gen(rdi = floats, ecx = count, rax = xorshift state) -> rax = state: x = u * 4 - 2
gen:
    call    next_u
    mulss   xmm0, [f_four]
    subss   xmm0, [f_two]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen
    ret

; gen_w(rdi, ecx, rax) -> rax: w = u + 0.5
gen_w:
    call    next_u
    addss   xmm0, [f_half]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen_w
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
