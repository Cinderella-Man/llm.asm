; ============================================================================
; gp10x_replay_mmv_test.asm - the second launch replayed from the census (LA55): launch 2 of a verify pass on card 0,
; the hyper-connection mixer's BF16 product mul_mat_vec_bf16_pascal<32, 4, 4, false> (llama-server.13) with the
; parameter block exactly as the census recorded it (replay_mmv_block.inc, from replay_verify_pass.tsv.gz by
; replay_block.py), only its three pointers moved to this test's buffers: the weights blk.0.hc_attn_down (offset 0),
; the activations y (8) and dst (24). The census's values: 320 rows of 1,280 16-byte chunks (10,240 BF16 weights a
; row), 4 token columns 2,560 float4 apart, dst columns 320 floats apart. Built with -DREPLAY_INC='"<include>"' it
; replays any instance of the kernel family with contiguous rows and columns: the shape comes from the block (the kit
; does launches 5, 10 and 22 too: G 8, 128 and 128 lanes a group, 4, 2 and 1 rows a group). Inputs: the weights the upper halves of
; floats uniform in [-1, 1), the activations uniform in [-1, 1). The CPU computes each of the 1,280 sums in double;
; each output must be within 1e-5 of the sum of its terms' magnitudes from it.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU takes the next row's weights (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_mmv_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL != 3 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 24
%error "replay_mmv_block.inc is not the BF16 product this test checks (the weights at 0, y at 8, dst at 24)"
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module

; the shape from the census's block: nrows @32, nchunks @36, stride_row @40, stride_col_y4 @44, stride_col_dst @48
%define NR          RB_W32_32                   ; rows
%define K           (RB_W32_36 * 8)             ; weights a row (nchunks x 8)
%define T           4                           ; token columns (the kernels' T: every census instance has 4)
%if RB_W32_40 != RB_W32_36 || RB_W32_44 != 2 * RB_W32_36 || RB_W32_48 != RB_W32_32
%error "the census's strides are not contiguous rows and columns, which this test lays its buffers out as"
%endif
%define N           (T * NR)                    ; outputs
%define NY          (T * K)                     ; activations
%define NWB         (NR * K * 2)                ; weight bytes (BF16)
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: mul_mat_vec_bf16_pascal with the census's parameter block, every sum within 1e-5 of the CPU", 10, 0
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_tol:      dq 1.0e-5
d_tiny:     dq 1.0e-30
f_scale:    dd 0x33800000                       ; 2^-24
f_two:      dd 2.0
f_one:      dd 1.0

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
hx:         resq 1                              ; host copies of the activations and the weights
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
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: y = u * 2 - 1, the weights the upper halves of u * 2 - 1, u = (xorshift >> 40) * 2^-24 in [0, 1)
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [hx]
    mov     ecx, NY
    call    gen
    mov     rdi, [hw]
    mov     ecx, NR * K
    call    gen_w
    ; y and the weights to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [hx]
    mov     edx, NY * 4
    call    gpu_dma_copy
    mov     rdi, [rsp + 8]
    mov     rsi, [hw]
    mov     edx, NWB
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
    mov     rax, [rsp + 8]
    mov     [r8 + RB_REL0_OFF], rax             ; the weights
    mov     [r8 + RB_REL1_OFF], r12             ; y
    mov     [r8 + RB_REL2_OFF], rbp             ; dst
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
    xor     r9d, r9d                            ; token column
.col:
    cmp     r9d, T
    jae     .done
    xor     r10d, r10d                          ; row
.row:
    cmp     r10d, NR
    jae     .colnext
    mov     r11d, r10d
%ifdef REPLAY_BREAK
    inc     r11d                                ; negative control: the next row's weights
    cmp     r11d, NR
    jb      .rb
    xor     r11d, r11d
.rb:
%endif
    imul    r11d, r11d, K                       ; the row's first weight
    imul    r8d, r9d, K                         ; the column's first activation
    xorpd   xmm1, xmm1                          ; the sum
    xorpd   xmm6, xmm6                          ; the sum of the terms' magnitudes
    xor     ecx, ecx
.k:
    lea     eax, [r11d + ecx]
    movzx   eax, word [rdi + rax * 2]
    shl     eax, 16
    movd    xmm0, eax
    cvtss2sd xmm0, xmm0
    lea     eax, [r8d + ecx]
    cvtss2sd xmm3, [rsi + rax * 4]
    mulsd   xmm0, xmm3
    addsd   xmm1, xmm0
    andpd   xmm0, [abs_mask]
    addsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, K
    jb      .k
    imul    eax, r9d, NR
    add     eax, r10d                           ; dst[column * 320 + row]
    cmp     dword [r13 + rax * 4], MARK
    jne     .cmp
    inc     edx
    jmp     .rnext
.cmp:
    movapd  xmm0, xmm1
    cvtss2sd xmm4, [r13 + rax * 4]
    subsd   xmm4, xmm1
    andpd   xmm4, [abs_mask]
    mulsd   xmm6, [d_tol]
    addsd   xmm6, [d_tiny]
    ucomisd xmm4, xmm6
    ja      .wrong
.rnext:
    inc     r10d
    jmp     .row
.colnext:
    inc     r9d
    jmp     .col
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

; gen_w(rdi = BF16 values, ecx = count, rax) -> rax: the upper half of u * 2 - 1
gen_w:
    call    next_u
    mulss   xmm0, [f_two]
    subss   xmm0, [f_one]
    movd    edx, xmm0
    shr     edx, 16
    mov     [rdi], dx
    add     rdi, 2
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
