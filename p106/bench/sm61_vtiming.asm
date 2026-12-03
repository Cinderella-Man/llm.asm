; ============================================================================
; sm61_vtiming.asm - QUEUES LA23 on a card: the P106's variable-latency instructions, timed with the clock (MUFU,
; I2F+F2I, POPC, FLO, SHFL, BAR.SYNC, LDS, and LDG through L2 and L1 from VRAM and from host memory).
; Runs the variable-latency kernels (p106/tools/sm61/gen_timing.py --variable; linked in as vtiming_kernels/
; vtiming_table) one thread each on card 0: per instruction a chain of 16 and of 32 dependent steps, each step waiting
; on the step before's scoreboard. Prints per instruction "<op> <x.y> cycles a step", that is (clock for 32 - clock for
; 16) / 16, then both clock counts. The loads chase a word that holds its own address (low 32 bits), in VRAM and in
; host memory, written here before the launches. Exit 0 on a card; exit 3 with "timing kernels launched; nothing
; written" when no kernel ran (the fake driver).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_u64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release
extern vtiming_kernels, vtiming_table, vtiming_count, vtiming_ops, vtiming_names

section .rodata
s_sp:       db " ", 0
s_cyc:      db " cycles a step (clock for 16 steps: ", 0
s_32:       db ", for 32: ", 0
s_res:      db "; result ", 0
s_close:    db ")", 10, 0
s_dot:      db ".", 0
s_neg:      db " the 32-step chain was not slower than the 16-step one", 10, 0
s_nl:       db 10, 0
s_unrun:    db "timing kernels launched; nothing written (no card ran them)", 10, 0
s_fail:     db "timing failed at step ", 0

section .bss
alignb 16
lp:         resb LP_SIZE
res:        resq 1                      ; results: per kernel R0 (or the load's register), clock 1, clock 2, 0
work:       resq 1
vram:       resq 1                      ; a VRAM page whose first word holds its own address (low 32 bits)
hostw:      resq 1                      ; the same in host memory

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
    lea     rsi, [vtiming_kernels]
    lea     rcx, [vtiming_ops]
    sub     rcx, rsi
    rep     movsb
    inc     r15d                                ; 3: the buffers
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
    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [vram], rax
    mov     [rax], eax                          ; the word holds its own address's low half
    mov     edi, 0x1000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hostw], rax
    mov     [rax], eax
    sfence
    inc     r15d                                ; 4: the launches
    xor     r12d, r12d
.k:
    cmp     r12, [vtiming_count]
    jae     .report
    mov     r13, [work]
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    imul    rax, r12, 24
    lea     rcx, [vtiming_table]
    mov     rax, [rcx + rax]
    mov     [rsi + LP_PROGRAM_OFFSET], eax
    mov     dword [rsi + LP_GRID_X], 1
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 1
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_REGS], 16
    mov     dword [rsi + LP_SMEM], 256          ; the LDS chain's word
    mov     dword [rsi + LP_BARRIERS], 1        ; the BAR.SYNC chain uses barrier 0: declared, or the card faults
                                                ; (Xid 13, illegal instruction parameter, seen on a P106 2026-12-03)
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r13 + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], 0x160
    mov     rdi, r13
    call    gp10x_fill_qmd
    lea     rdi, [r13 + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    mov     rax, r12
    shl     rax, 4
    add     rax, [res]
    mov     [r13 + 0x100 + 0x140], rax          ; out
    mov     rax, [vram]
    mov     [r13 + 0x100 + 0x148], rax          ; the VRAM word
    mov     rax, [hostw]
    mov     [r13 + 0x100 + 0x150], rax          ; the host word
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
    mov     rsi, [res]
    mov     rcx, [vtiming_count]
    shl     rcx, 1
    xor     eax, eax
.any:
    or      rax, [rsi]
    add     rsi, 8
    dec     rcx
    jnz     .any
    test    rax, rax
    jz      .unrun
    xor     r12d, r12d                          ; instruction: kernels 2i (16 steps) and 2i + 1 (32 steps)
.op:
    cmp     r12, [vtiming_ops]
    jae     .done
    mov     rdi, r12
    shl     rdi, 4
    lea     rax, [vtiming_names]
    add     rdi, rax
    call    sys_write_str
    mov     rdx, [res]
    mov     rax, r12
    shl     rax, 5                              ; 2 kernels x 16 bytes
    mov     r13d, [rdx + rax + 8]
    sub     r13d, [rdx + rax + 4]               ; clock for 16 steps
    mov     r14d, [rdx + rax + 16 + 8]
    sub     r14d, [rdx + rax + 16 + 4]          ; clock for 32 steps
    cmp     r14d, r13d
    jbe     .neg
    lea     rdi, [s_sp]
    call    sys_write_str
    mov     eax, r14d
    sub     eax, r13d
    imul    eax, eax, 10
    shr     eax, 4                              ; tenths of a cycle a step
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    push    rdx
    push    rdx
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [s_dot]
    call    sys_write_str
    pop     rdi
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_cyc]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [s_32]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [s_res]
    call    sys_write_str
    mov     rdx, [res]
    mov     rax, r12
    shl     rax, 5
    mov     edi, [rdx + rax + 16]
    call    sys_print_u64
    lea     rdi, [s_close]
    call    sys_write_str
    jmp     .next
.neg:
    lea     rdi, [s_neg]
    call    sys_write_str
.next:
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
