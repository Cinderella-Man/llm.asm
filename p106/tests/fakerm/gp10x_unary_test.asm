; ============================================================================
; gp10x_unary_test.asm - one of Miner Llama's compiled arithmetic kernels on real inputs, every output checked against
; the CPU: unary_op_kernel<&op_relu_sqr, float> (ggml-cuda unary.cu: r = fmaxf(x[i], 0), dst[i] = r * r, for i < k)
; from the module image test_module (llama-server.51), found by its mangled name, over 65,536 floats in VRAM: signs
; mixed, magnitudes from about 1e-15 to 1e18 (no denormal inputs or results, no overflow), zeros of both signs among
; them. Its parameters (x, dst, k) are where the cubin and the fork's declaration put them (kernel_params.py). The
; output buffer starts filled with a marker, so a kernel that did not run is told from one that computed wrong.
;   -DSELFTEST: the kernel is emulated on the CPU (fmaxf(x, 0) squared, from the inputs and k as written in the
;   parameter block) into the read-back buffer, and the same check runs (for the fake driver, which runs no kernels);
;   -DSELFTEST_BREAK also corrupts one value, which the check must report.
; Exit 0 and "relu_sqr kernel output ok: 65536 values, each equal to the CPU's" on a card. Exit 3 and "relu_sqr
; kernel launched; its output was not written" when nothing changed (the fake GPU does not run kernels). Exit 1
; otherwise.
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

%define N           65536
%define MARK        0x7fc0a5a5                  ; a NaN the kernel cannot make from these inputs
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
name:       db "_Z15unary_op_kernelIXadL_ZN38_INTERNAL_1859afda_8_unary_cu_eb6d536611op_relu_sqrEfEEfEvPKT0_PS1_i", 0
s_fail:     db "relu_sqr test failed at step ", 0
s_ok:       db "relu_sqr kernel output ok: 65536 values, each equal to the CPU's", 10, 0
s_unrun:    db "relu_sqr kernel launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "relu_sqr kernel output differs from the CPU's at element ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 4
zero_f:     dd 0.0

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
rng:        resq 1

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
    inc     r15d                                ; 4: buffers: x and dst in VRAM, a host buffer for x, the marker, the read-back
    mov     edi, N * 4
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
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; host: x, then the marker, then the read-back
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [rng], rax                          ; (kept in rng for now: the host copy of x)
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: sign, exponent 2^-50 .. 2^60, mantissa from a xorshift; every 97th a zero (both signs)
    mov     rdi, [rng]
    mov     rax, 0x9E3779B97F4A7C15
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
    and     r8d, 0x807fffff                     ; sign and mantissa
    mov     r9, rax
    shr     r9, 32
    xor     edx, edx
    push    rax
    mov     eax, r9d
    mov     r10d, 111
    div     r10d                                ; 0..110
    pop     rax
    lea     edx, [rdx + 127 - 50]               ; biased exponent for 2^-50 .. 2^60
    shl     edx, 23
    or      r8d, edx
    imul    edx, ecx, 0x8f1bbcdd
    cmp     edx, 0x02a00000                     ; about 1 in 97: a zero of the same sign
    ja      .put
    and     r8d, 0x80000000
.put:
    mov     [rdi + rcx * 4], r8d
    inc     ecx
    cmp     ecx, N
    jb      .gen
    ; x to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [rng]
    mov     edx, N * 4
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
    inc     r15d                                ; 5: launch
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_GRID_X], N / 256
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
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
    mov     [rbx + W_CB0 + 0x140], r12          ; x
    mov     [rbx + W_CB0 + 0x148], rbp          ; dst
    mov     dword [rbx + W_CB0 + 0x150], N      ; k (int)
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
%ifdef SELFTEST
    mov     rsi, [rng]                          ; emulate: dst[i] = r * r, r = fmaxf(x[i], 0), for i < k (as written)
    mov     r8d, [rbx + W_CB0 + 0x150]
    xor     ecx, ecx
.em:
    cmp     ecx, r8d
    jae     .emd
    movss   xmm0, [rsi + rcx * 4]
    xorps   xmm1, xmm1
    maxss   xmm1, xmm0                          ; the larger of 0 and x (0 for NaN or a zero of either sign)
    mulss   xmm1, xmm1
    movss   [r13 + rcx * 4], xmm1
    inc     ecx
    jmp     .em
.emd:
%ifdef SELFTEST_BREAK
    xor     dword [r13 + 1234 * 4], 1
%endif
%else
    mov     rdi, r13
    mov     rsi, rbp
    mov     edx, N * 4
    call    gpu_dma_copy
%endif
    mov     rsi, [rng]                          ; the host copy of x
    xor     ecx, ecx
    xor     edx, edx                            ; elements still holding the marker
.chk:
    mov     eax, [r13 + rcx * 4]
    cmp     eax, MARK
    jne     .cmp
    inc     edx
    jmp     .next
.cmp:
    movss   xmm0, [rsi + rcx * 4]
    xorps   xmm1, xmm1
    comiss  xmm0, xmm1
    ja      .pos
    xorps   xmm0, xmm0                          ; x <= 0 (or a zero of either sign): r = +0
.pos:
    mulss   xmm0, xmm0                          ; r * r
    movd    r8d, xmm0
    cmp     eax, r8d
    jne     .wrong
.next:
    inc     ecx
    cmp     ecx, N
    jb      .chk
    cmp     edx, N
    je      .unrun
    test    edx, edx
    jnz     .marker_left
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.marker_left:
    xor     ecx, ecx
.find:
    cmp     dword [r13 + rcx * 4], MARK
    je      .wrong_m
    inc     ecx
    jmp     .find
.wrong_m:
    mov     eax, MARK
    xor     r8d, r8d
.wrong:
    mov     r12d, ecx
    mov     r13d, eax
    mov     r14d, r8d
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, r13d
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
