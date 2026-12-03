; ============================================================================
; gp10x_fill_test.asm - one of Miner Llama's compiled kernels run with real data: fill_kernel<float> (ggml-cuda
; fill.cu: dst[i] = value for i < k) from the module image test_module (llama-server.124), found by its mangled name,
; launched over 65,536 floats of VRAM with value 3.25, then the buffer copied back and every element checked.
; Exit 0 and "fill kernel output ok: 65536 values" on a card. Exit 3 and "fill kernel launched; its output was not
; written" when the launch completed but no element changed (the fake GPU does not run kernels). Exit 1 otherwise.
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
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
name:       db "_Z11fill_kernelIfEvPT_lS0_", 0
s_fail:     db "fill test failed at step ", 0
s_ok:       db "fill kernel output ok: 65536 values", 10, 0
s_unrun:    db "fill kernel launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "fill kernel output wrong at element ", 0
s_nl:       db 10, 0

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE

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
    inc     r15d                                ; 4: buffers
    mov     edi, N * 4
    xor     esi, esi                            ; VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; dst
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; read-back
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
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
    mov     [rbx + W_CB0 + 0x140], r12          ; dst
    mov     qword [rbx + W_CB0 + 0x148], N      ; k (int64)
    mov     dword [rbx + W_CB0 + 0x150], 0x40500000   ; value = 3.25f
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
    inc     r15d                                ; 6: read back and check
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, N * 4
    call    gpu_dma_copy
    xor     ecx, ecx
    xor     edx, edx                            ; elements still zero
.chk:
    mov     eax, [r13 + rcx * 4]
    cmp     eax, 0x40500000
    je      .next
    test    eax, eax
    jnz     .wrong
    inc     edx
.next:
    inc     ecx
    cmp     ecx, N
    jb      .chk
    cmp     edx, N
    je      .unrun
    test    edx, edx
    jnz     .wrong_zero
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.wrong_zero:
    xor     ecx, ecx
.wrong:
    mov     r12d, ecx
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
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
