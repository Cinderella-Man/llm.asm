; ============================================================================
; gp10x_driver_test.asm - drives the Pascal driver layer (00-engine/kernels/sm61/nvrm_gp10x.asm) the way the engine
; will: gpu_init, a round trip of 64 KiB through VRAM on the copy engine, and one QMD launch of the smoke kernel with
; its completion semaphore, then a host semaphore after it. Prints "copy ok" and "launch ok" and exits 0 when each
; step ends as it should. Run it under p106/tests/fakerm/fakerm (no card; the fake GPU writes the semaphores but does
; not run the kernel) or, once LA12's rig run comes, on a P106 as it is.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu, g_gpu_verbose
extern sys_write_str, sys_print_hex64, sys_print_u64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release
extern k_smoke_sm61, k_smoke_sm61_end

%include "nvrm_gp10x.inc"
%define NBYTES      0x10000
; the work buffer (system memory, CPU-mapped at its GPU VA)
%define W_QMD       0x0000          ; 256-byte QMD, 256-byte aligned
%define W_CB0       0x0100          ; constant bank 0: 0x140 driver area + 16 bytes of parameters
%define W_REL0      0x0400          ; the QMD's completion semaphore
%define W_PB        0x2000          ; push buffer
%define W_SEM       0x3000          ; host semaphore after the launch
%define W_OUT       0x8000          ; the kernel's output (out[tid] = tid * 3 + base)
%define REL0_VALUE  0x5106
%define CB0_SIZE    0x150

section .rodata
s_init:     db "gpu_init failed on card 0 stage/status ", 0
s_alloc:    db "gpu_alloc failed", 10, 0
s_copy:     db "copy mismatch", 10, 0
s_copy_ok:  db "copy ok", 10, 0
s_rel:      db "release0 not written", 10, 0
s_ok:       db "launch ok", 10, 0
s_sm_ok:    db "smoke output: ok (out[tid] = tid * 3 + 7 for tid 0-63)", 10, 0
s_sm_none:  db "smoke output: not written (no card ran the kernel)", 10, 0
s_sm_bad:   db "smoke output: wrong at tid ", 0
s_nl:       db 10, 0

section .bss
alignb 16
lp:         resb LP_SIZE
p_src:      resq 1
p_vram:     resq 1
p_back:     resq 1
p_work:     resq 1

section .text
global _start
_start:
    mov     rax, [rsp]                          ; argc; "-v": gpu_init reports its steps on stderr
    cmp     rax, 2
    jb      .quiet
    mov     rax, [rsp + 16]
    cmp     word [rax], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
    and     rsp, -16
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .init_fail

    ; ---- buffers: source and destination in system memory (CPU-visible), the middle one in VRAM only
    mov     edi, NBYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_src], rax
    mov     edi, NBYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_vram], rax
    mov     edi, NBYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_back], rax

    mov     rdi, [p_src]
    xor     ecx, ecx
.fill:
    imul    eax, ecx, 0x9e3779b1
    mov     [rdi + rcx * 4], eax
    inc     ecx
    cmp     ecx, NBYTES / 4
    jb      .fill

    mov     rdi, [p_vram]
    mov     rsi, [p_src]
    mov     edx, NBYTES
    call    gpu_dma_copy
    mov     rdi, [p_back]
    mov     rsi, [p_vram]
    mov     edx, NBYTES
    call    gpu_dma_copy
    mov     rsi, [p_src]
    mov     rdi, [p_back]
    mov     ecx, NBYTES / 8
    repe    cmpsq
    jne     .copy_fail
    lea     rdi, [s_copy_ok]
    call    sys_write_str

    ; ---- one launch: the smoke kernel into the code arena at offset 0
    lea     rbx, [g_gpu]
    mov     rdi, [rbx + GPU_CODE_VA]
    lea     rsi, [k_smoke_sm61]
    lea     rcx, [k_smoke_sm61_end]
    sub     rcx, rsi
    rep     movsb

    mov     edi, NBYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_work], rax
    mov     r12, rax

    lea     rsi, [lp]
    mov     dword [rsi + LP_PROGRAM_OFFSET], 0
    mov     dword [rsi + LP_GRID_X], 2
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 64
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_SMEM], 0
    mov     dword [rsi + LP_REGS], 8
    mov     dword [rsi + LP_BARRIERS], 1
    mov     dword [rsi + LP_LOCAL_LOW], 0
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r12 + W_CB0]
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], CB0_SIZE
    lea     rax, [r12 + W_REL0]
    mov     [rsi + LP_RELEASE0_VA], rax
    mov     dword [rsi + LP_RELEASE0_PAYLOAD], REL0_VALUE
    lea     rdi, [r12 + W_QMD]
    call    gp10x_fill_qmd
    lea     rdi, [r12 + W_CB0]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     rax, [r12 + W_OUT]
    mov     [r12 + W_CB0 + 0x140], rax          ; out
    mov     dword [r12 + W_CB0 + 0x148], 7      ; base

    lea     rdi, [r12 + W_PB]
    lea     rsi, [r12 + W_QMD]
    call    gp10x_push_launch
    mov     rdi, rax
    lea     rsi, [r12 + W_SEM]
    mov     edx, 1
    call    gp10x_push_sem_release
    lea     rdi, [r12 + W_PB]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [r12 + W_SEM]
    mov     esi, 1
    call    gpu_wait_u64
    cmp     dword [r12 + W_REL0], REL0_VALUE
    jne     .rel_fail
    lea     rdi, [s_ok]
    call    sys_write_str
    ; what the smoke kernel wrote: out[tid] = tid * 3 + base (base 7, tid = threadIdx.x: 0-63 in both blocks)
    xor     ecx, ecx
    xor     edx, edx                            ; elements still zero
.sm:
    imul    eax, ecx, 3
    add     eax, 7
    cmp     [r12 + W_OUT + rcx * 4], eax
    je      .sm_next
    cmp     dword [r12 + W_OUT + rcx * 4], 0
    jne     .sm_bad
    inc     edx
.sm_next:
    inc     ecx
    cmp     ecx, 64
    jb      .sm
    cmp     edx, 64
    je      .sm_none
    test    edx, edx
    jnz     .sm_bad_zero
    lea     rdi, [s_sm_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.sm_none:
    lea     rdi, [s_sm_none]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.sm_bad_zero:
    xor     ecx, ecx
.sm_bad:
    mov     ebx, ecx
    lea     rdi, [s_sm_bad]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit

.init_fail:
    push    rax
    lea     rdi, [s_init]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rbx, [g_gpu]
    mov     edi, [rbx + GPU_LAST_ERR]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.alloc_fail:
    lea     rdi, [s_alloc]
    jmp     .fail
.copy_fail:
    lea     rdi, [s_copy]
    jmp     .fail
.rel_fail:
    lea     rdi, [s_rel]
.fail:
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
