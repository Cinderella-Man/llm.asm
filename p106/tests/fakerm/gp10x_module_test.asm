; ============================================================================
; gp10x_module_test.asm - load a module image of compiled kernels (symbol test_module, from gen_module.py) onto card
; 0 with gp10x_module.asm, then launch every kernel in it once (one block of 32 threads, constant bank 0 with zero
; parameters, a completion semaphore), each launch descriptor filled by gp10x_module_qmd with all the banks the kernel
; reads. Prints "module loaded" and "module launches ok: N" and exits 0. Under p106/tests/fakerm/fakerm the kernels do
; not run; the fake GPU checks and logs each launch's descriptor, banks and code (check_fakerm.py --module).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module, g_gpu_cur
section .data
g_gpu_cur_ptr: dq g_gpu_cur

%define MK_BANK0_BYTES  48
%define SLOT            0x800           ; per kernel: QMD at +0, constant bank 0 at +0x100
%define W_REL           0xe000          ; release0 words, one a kernel
%define W_PB            0xf000          ; push buffer
%define W_SEM           0xff00          ; host semaphore

section .rodata
s_init:     db "gpu_init failed on card 0 stage/status ", 0
s_load:     db "module load failed: ", 0
s_loaded:   db "module loaded", 10, 0
s_alloc:    db "gpu_alloc failed", 10, 0
s_qmd:      db "module qmd failed", 10, 0
s_rel:      db "release0 not written for kernel ", 0
s_ok:       db "module launches ok: ", 0
s_nl:       db 10, 0

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE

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
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .load_fail
    lea     rdi, [s_loaded]
    call    sys_write_str

    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     r12, rax                            ; work buffer
    mov     r14d, [test_module + 4]             ; kernels in the module
    xor     r13d, r13d                          ; kernel index
    xor     r15d, r15d                          ; host semaphore value
.kernel:
    cmp     r13d, r14d
    jae     .all
    mov     ebx, r13d
    imul    ebx, ebx, SLOT
    add     rbx, r12                            ; this kernel's QMD
    lea     rdi, [lp]                           ; a fresh LP record
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_GRID_X], 1
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 32
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [rbx + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    lea     rdi, [mr]
    mov     esi, r13d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0_BYTES]
    lea     rsi, [lp]
    mov     [rsi + LP_CB0_SIZE], eax
    lea     rax, [r12 + W_REL + r13 * 4]
    mov     [rsi + LP_RELEASE0_VA], rax
    lea     eax, [r13 + 1]
    mov     [rsi + LP_RELEASE0_PAYLOAD], eax
    lea     rdi, [rbx + 0x100]
    call    gp10x_fill_cbuf0                    ; the parameters after 0x140 stay zero
    mov     rdi, rbx
    lea     rsi, [mr]
    mov     edx, r13d
    lea     rcx, [lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .qmd_fail
    lea     rdi, [r12 + W_PB]
    mov     rsi, rbx
    call    gp10x_push_launch
    inc     r15d
    mov     rdi, rax
    lea     rsi, [r12 + W_SEM]
    mov     edx, r15d
    call    gp10x_push_sem_release
    lea     rdi, [r12 + W_PB]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [r12 + W_SEM]
    mov     esi, r15d
    call    gpu_wait_u64
    lea     eax, [r13 + 1]
    cmp     [r12 + W_REL + r13 * 4], eax
    jne     .rel_fail
    inc     r13d
    jmp     .kernel
.all:
    lea     rdi, [s_ok]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit

.init_fail:
    mov     rbx, rax
    lea     rdi, [s_init]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_hex64
    mov     rbx, [rel g_gpu_cur_ptr]
    mov     rbx, [rbx]
    mov     edi, [rbx + GPU_LAST_ERR]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    jmp     .fail
.load_fail:
    mov     rbx, rax
    lea     rdi, [s_load]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_hex64
    lea     rdi, [s_nl]
    jmp     .fail
.alloc_fail:
    lea     rdi, [s_alloc]
    jmp     .fail
.qmd_fail:
    lea     rdi, [s_qmd]
    jmp     .fail
.rel_fail:
    lea     rdi, [s_rel]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [s_nl]
.fail:
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
