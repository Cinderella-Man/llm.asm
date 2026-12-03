; ============================================================================
; sm61_throughput.asm - QUEUES LA23 on a card: how many instructions per clock each pipe sustains on a P106 SM with
; many warps (FFMA, FADD, IADD, XMAD, IDP.4A, LOP3, SHL; MUFU.RCP, LDS, SHFL). Runs the throughput kernels
; (p106/tools/sm61/gen_timing.py --throughput) on card 0, one block of 1,024 threads per SM (5 blocks): every thread
; runs independent chains (8, or 6 for the variable-latency ones) and stores its clock readings. Per block: the first
; start and the last end over its threads; the median block gives "<op> <x.y> per clock per SM" (thread-instructions),
; with the five blocks' cycle counts. Exit 0 on a card; exit 3 with "timing kernels launched; nothing written" when
; no kernel ran (the fake driver).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_u64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release
extern ttiming_kernels, ttiming_table, ttiming_count, ttiming_names

%define BLOCKS      5
%define THREADS     1024

section .rodata
s_sp:       db " ", 0
s_rate:     db " per clock per SM (thread-instructions; block cycles:", 0
s_close:    db ")", 10, 0
s_dot:      db ".", 0
s_nl:       db 10, 0
s_unrun:    db "timing kernels launched; nothing written (no card ran them)", 10, 0
s_fail:     db "timing failed at step ", 0

section .bss
alignb 16
lp:         resb LP_SIZE
res:        resq 1                      ; one kernel's results: per thread clock 1, clock 2, result, 0
work:       resq 1
cyc:        resq BLOCKS
summary:    resq 64 * 8                 ; per kernel: median cycles, then the five blocks' cycles
ran:        resq 1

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
    inc     r15d                                ; 2: the code
    mov     rbx, [g_gpu_cur]
    mov     rdi, [rbx + GPU_CODE_VA]
    lea     rsi, [ttiming_kernels]
    lea     rcx, [ttiming_names]
    sub     rcx, rsi
    rep     movsb
    inc     r15d                                ; 3: the buffers
    mov     edi, BLOCKS * THREADS * 16
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [res], rax
    mov     edi, 0x4000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [work], rax
    inc     r15d                                ; 4: the launches
    xor     r12d, r12d
.k:
    cmp     r12, [ttiming_count]
    jae     .report
    ; clear the results
    mov     rdi, [res]
    xor     eax, eax
    mov     ecx, BLOCKS * THREADS * 2
    rep     stosq
    mov     r13, [work]
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    imul    rax, r12, 24
    lea     rcx, [ttiming_table]
    mov     rax, [rcx + rax]
    mov     [rsi + LP_PROGRAM_OFFSET], eax
    mov     dword [rsi + LP_GRID_X], BLOCKS
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], THREADS
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_REGS], 32
    mov     dword [rsi + LP_SMEM], 256
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r13 + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], 0x150
    mov     rdi, r13
    call    gp10x_fill_qmd
    lea     rdi, [r13 + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    mov     rax, [res]
    mov     [r13 + 0x100 + 0x140], rax          ; out
    lea     rdi, [r13 + 0x1000]
    mov     rsi, r13
    call    gp10x_push_launch
    mov     rdi, rax
    lea     rsi, [r13 + 0x3000]
    lea     edx, [r12 + 1]
    call    gp10x_push_sem_release
    lea     rdi, [r13 + 0x1000]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [r13 + 0x3000]
    lea     esi, [r12 + 1]
    call    gpu_wait_u64
    ; per block: the first start and the last end over its threads
    mov     rsi, [res]
    xor     ebx, ebx                            ; block
.blk:
    cmp     ebx, BLOCKS
    jae     .median
    mov     r8d, -1                             ; first start
    xor     r9d, r9d                            ; last end
    xor     ecx, ecx
.thr:
    cmp     ecx, THREADS
    jae     .blk_done
    mov     eax, [rsi]
    or      [ran], rax
    cmp     eax, r8d
    cmovb   r8d, eax
    mov     eax, [rsi + 4]
    cmp     eax, r9d
    cmova   r9d, eax
    add     rsi, 16
    inc     ecx
    jmp     .thr
.blk_done:
    sub     r9d, r8d
    mov     [cyc + rbx * 8], r9
    inc     ebx
    jmp     .blk
.median:
    ; keep the five, sorted, and the median (index 2)
    imul    rdi, r12, 64
    lea     rax, [summary]
    add     rdi, rax
    xor     ecx, ecx
.cp:
    mov     rax, [cyc + rcx * 8]
    mov     [rdi + 8 + rcx * 8], rax
    inc     ecx
    cmp     ecx, BLOCKS
    jb      .cp
    mov     ecx, 1                              ; insertion sort of cyc[]
.s:
    cmp     ecx, BLOCKS
    jae     .sd
    mov     rax, [cyc + rcx * 8]
    mov     edx, ecx
.si:
    test    edx, edx
    jz      .sp
    cmp     [cyc + rdx * 8 - 8], rax
    jbe     .sp
    mov     r8, [cyc + rdx * 8 - 8]
    mov     [cyc + rdx * 8], r8
    dec     edx
    jmp     .si
.sp:
    mov     [cyc + rdx * 8], rax
    inc     ecx
    jmp     .s
.sd:
    mov     rax, [cyc + 16]
    mov     [rdi], rax
    inc     r12
    jmp     .k
.report:
    cmp     qword [ran], 0
    je      .unrun
    xor     r12d, r12d
.op:
    cmp     r12, [ttiming_count]
    jae     .done
    mov     rdi, r12
    shl     rdi, 4
    lea     rax, [ttiming_names]
    add     rdi, rax
    call    sys_write_str
    lea     rdi, [s_sp]
    call    sys_write_str
    ; rate x 10 = instructions a thread x 1024 x 10 / median cycles
    imul    rax, r12, 24
    lea     rcx, [ttiming_table]
    mov     eax, [rcx + rax + 8]
    imul    rax, rax, THREADS * 10
    imul    rdi, r12, 64
    lea     rcx, [summary]
    mov     rcx, [rcx + rdi]
    test    rcx, rcx
    jnz     .div
    inc     rcx
.div:
    xor     edx, edx
    div     rcx
    xor     edx, edx
    mov     ecx, 10
    div     rcx
    push    rdx
    push    rdx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_dot]
    call    sys_write_str
    pop     rdi
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_rate]
    call    sys_write_str
    xor     ebx, ebx
.pc:
    cmp     ebx, BLOCKS
    jae     .pcd
    lea     rdi, [s_sp]
    call    sys_write_str
    imul    rdi, r12, 64
    lea     rax, [summary]
    add     rax, rdi
    mov     rdi, [rax + 8 + rbx * 8]
    call    sys_print_u64
    inc     ebx
    jmp     .pc
.pcd:
    lea     rdi, [s_close]
    call    sys_write_str
    inc     r12
    jmp     .op
.done:
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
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
