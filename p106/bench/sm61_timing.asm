; ============================================================================
; sm61_timing.asm - QUEUES LA23 on a card: fixed-latency instructions' latencies on the P106, measured by correctness
; (counting chains: IADD, FFMA, XMAD, IDP.4A, ISCADD, FADD.FTZ; identity steps paired with IADD: MOV, PRMT, SEL,
; IMNMX, LOP, LOP3, BFE, SHL).
; Runs the timing kernels (p106/tools/sm61/gen_timing.py; linked in as timing_kernels/timing_table) one thread each
; on card 0: a chain of 48 dependent instructions at stall s gives the right result only when s >= the latency.
; Prints per instruction the results by stall and the smallest stall that is right ("<op> latency <n> cycles"), and
; the clock count of that run. Exit 0 on a card; exit 3 with "timing kernels launched; nothing written" when no kernel
; ran (the fake driver).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release
extern timing_kernels, timing_table, timing_count, timing_ops, timing_names

section .rodata
s_lat:      db " latency ", 0
s_cyc:      db " cycles; clock for the 48 at that stall: ", 0
s_none:     db " no stall gave the right result", 10, 0
s_by:       db "  results by stall 1-15:", 0
s_sp:       db " ", 0
s_nl:       db 10, 0
s_unrun:    db "timing kernels launched; nothing written (no card ran them)", 10, 0
s_fail:     db "timing failed at step ", 0

section .bss
alignb 16
lp:         resb LP_SIZE
res:        resq 1                      ; results: per kernel R0, clock 1, clock 2, 0
work:       resq 1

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
    inc     r15d
    ; the kernels into the code arena, at its start
    mov     rbx, [g_gpu_cur]
    mov     rdi, [rbx + GPU_CODE_VA]
    lea     rsi, [timing_kernels]
    lea     rcx, [timing_count]
    sub     rcx, rsi
    rep     movsb
    mov     edi, 0x10000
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
    inc     r15d
    ; each kernel: one thread, its results at res + k * 16
    xor     r12d, r12d
.k:
    cmp     r12, [timing_count]
    jae     .report
    mov     r13, [work]
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    imul    rax, r12, 24
    lea     rcx, [timing_table]
    mov     rax, [rcx + rax]
    mov     [rsi + LP_PROGRAM_OFFSET], eax
    mov     dword [rsi + LP_GRID_X], 1
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 1
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_REGS], 16
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r13 + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], 0x150
    mov     rdi, r13
    call    gp10x_fill_qmd
    lea     rdi, [r13 + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    mov     rax, r12
    shl     rax, 4
    add     rax, [res]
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
    inc     r12
    jmp     .k
.report:
    ; nothing written at all: no card ran the kernels
    mov     rsi, [res]
    mov     rcx, [timing_count]
    shl     rcx, 1
    xor     eax, eax
.any:
    or      rax, [rsi]
    add     rsi, 8
    dec     rcx
    jnz     .any
    test    rax, rax
    jz      .unrun
    ; per instruction (3), per stall (15): the result against the expected one
    xor     r12d, r12d                          ; instruction
.op:
    cmp     r12, [timing_ops]
    jae     .done
    mov     rdi, r12
    shl     rdi, 4
    lea     rax, [timing_names]
    add     rdi, rax                            ; 16 bytes a name
    call    sys_write_str
    mov     r14d, -1                            ; the first right stall's kernel
    xor     r13d, r13d                          ; stall - 1
.st:
    cmp     r13d, 15
    jae     .st_done
    imul    eax, r12d, 15
    add     eax, r13d                           ; kernel index
    imul    rcx, rax, 24
    lea     rdx, [timing_table]
    mov     ecx, [rdx + rcx + 16]               ; expected
    mov     rdx, [res]
    shl     rax, 4
    cmp     [rdx + rax], ecx
    jne     .st_next
    test    r14d, r14d
    jns     .st_next
    mov     r14d, eax
    shr     r14d, 4
.st_next:
    inc     r13d
    jmp     .st
.st_done:
    test    r14d, r14d
    js      .none
    lea     rdi, [s_lat]
    call    sys_write_str
    imul    eax, r12d, 15
    mov     edi, r14d
    sub     edi, eax
    inc     edi
    call    sys_print_u64
    lea     rdi, [s_cyc]
    call    sys_write_str
    mov     rdx, [res]
    mov     eax, r14d
    shl     rax, 4
    mov     edi, [rdx + rax + 8]
    sub     edi, [rdx + rax + 4]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    jmp     .results
.none:
    lea     rdi, [s_none]
    call    sys_write_str
.results:
    lea     rdi, [s_by]
    call    sys_write_str
    xor     r13d, r13d
.rs:
    cmp     r13d, 15
    jae     .rs_done
    lea     rdi, [s_sp]
    call    sys_write_str
    imul    eax, r12d, 15
    add     eax, r13d
    shl     rax, 4
    mov     rdx, [res]
    mov     edi, [rdx + rax]
    call    sys_print_hex64
    inc     r13d
    jmp     .rs
.rs_done:
    lea     rdi, [s_nl]
    call    sys_write_str
    inc     r12d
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
