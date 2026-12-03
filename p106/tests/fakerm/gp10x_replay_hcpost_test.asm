; ============================================================================
; gp10x_replay_hcpost_test.asm - the hyper-connection mixer's output replayed from the census (LA55): launch 23 of a
; verify pass on card 0, dsv4_hc_post_f32<false, true> (llama-server.122) with its 176-byte census block (2,560
; values, 4 streams, 4 tokens, contiguous; no mixing matrix; gate scales 0.25 in and 2 out), only x (offset 0), the
; residual (8), post (16) and dst (32) moved to this test's buffers. The kernel: p = 2 * sigmoid(0.25 * post[h, t]),
; dst[i0, h, t] = x[i0, t] * p + residual[i0, h, t]. Inputs: x and the residual uniform in [-1, 1), post in [-4, 4).
; The CPU: the sigmoid with glibc's expf (gp10x_expf), the rest in double; each output within 1e-5 of
; |x * p| + |residual| from it.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU leaves out the residual (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_hcpost_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL != 4 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 16 || RB_REL3_OFF != 32
%error "the include is not the hyper-connection post launch this test checks (x, residual, post, dst at 0, 8, 16, 32)"
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module
extern gp10x_expf

; the shape from the census's block: n_embd @40, hc @48, n_tokens @56, the strides @64 .. @160 (8 bytes each)
%define NE          RB_W32_40
%define HC          RB_W32_48
%define NT          RB_W32_56
%if RB_W32_64 != 1 || RB_W32_72 != NE || RB_W32_80 != 1 || RB_W32_88 != NE || RB_W32_96 != NE * HC || RB_W32_104 != 1 || RB_W32_112 != HC || RB_W32_144 != 1 || RB_W32_152 != NE || RB_W32_160 != NE * HC
%error "the census's strides are not the contiguous layout this test lays its buffers out as"
%endif
%define N           (NE * HC * NT)              ; outputs, and the residual's values
%define NY          (NE * NT)                   ; x values
%define NWB         (NE * HC * NT * 4)          ; the residual's bytes
%define NP          (HC * NT)                   ; post values
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: dsv4_hc_post_f32 with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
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

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
hx:         resq 1                              ; host copies of x, the residual and post
hw:         resq 1
hp:         resq 1
vp:         resq 1                              ; post in VRAM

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
    ; the inputs: x and the residual = u * 2 - 1, post = u * 8 - 4, u = (xorshift >> 40) * 2^-24 in [0, 1)
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [hx]
    mov     ecx, NY
    call    gen
    mov     rdi, [hw]
    mov     ecx, N
    call    gen
    mov     rdi, [hp]
    mov     ecx, NP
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
    mov     rax, [rsp + 8]
    mov     [r8 + RB_REL0_OFF], r12             ; x
    mov     [r8 + RB_REL1_OFF], rax             ; the residual
    mov     rax, [vp]
    mov     [r8 + RB_REL2_OFF], rax             ; post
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
    xor     r9d, r9d                            ; output index ir = i0 + h * NE + t * NE * HC
.val:
    cmp     r9d, N
    jae     .done
    push    rdx                                 ; the marker count (div and expf use rdx)
    mov     eax, r9d
    xor     edx, edx
    mov     ecx, NE
    div     ecx                                 ; eax = h + t * HC, edx = i0
    mov     r10d, edx                           ; i0
    mov     r11d, eax                           ; h + t * HC: post's index (sp0 1, sp1 HC)
    xor     edx, edx
    mov     ecx, HC
    div     ecx                                 ; eax = t
    imul    eax, eax, NE
    add     eax, r10d                           ; x's index i0 + t * NE
    mov     r14d, eax
    mov     rdi, [hp]
    movss   xmm0, [rdi + r11 * 4]
    lea     rax, [rb_block + 168]               ; the census's gate_scale_in
    mulss   xmm0, [rax]
    movd    eax, xmm0
    xor     eax, 0x80000000
    movd    xmm0, eax
    call    gp10x_expf                          ; expf(-(gate_scale_in * post)), as glibc
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [d_one]
    movsd   xmm1, [d_one]
    divsd   xmm1, xmm0                          ; sigmoid
    lea     rax, [rb_block + 172]               ; gate_scale_out
    cvtss2sd xmm0, [rax]
    mulsd   xmm1, xmm0                          ; p
    mov     rsi, [hx]
    cvtss2sd xmm0, [rsi + r14 * 4]
    mulsd   xmm0, xmm1                          ; x * p
    movapd  xmm7, xmm0
    andpd   xmm7, [abs_mask]
    mov     rdi, [hw]
    cvtss2sd xmm2, [rdi + r9 * 4]               ; the residual
%ifndef REPLAY_BREAK
    addsd   xmm0, xmm2
%endif
    andpd   xmm2, [abs_mask]
    addsd   xmm7, xmm2
    pop     rdx
    cmp     dword [r13 + r9 * 4], MARK
    jne     .cmp
    inc     edx
    jmp     .vnext
.cmp:
    movapd  xmm6, xmm0
    cvtss2sd xmm4, [r13 + r9 * 4]
    subsd   xmm4, xmm6
    andpd   xmm4, [abs_mask]
    mulsd   xmm7, [d_tol]
    addsd   xmm7, [d_tiny]
    ucomisd xmm4, xmm7
    mov     eax, r9d
    ja      .wrong
.vnext:
    inc     r9d
    jmp     .val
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
