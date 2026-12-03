; ============================================================================
; launch_cost.asm - what one kernel launch costs on a P106 when a push buffer replays a list of them (the port's way
; to run a pass, in place of CUDA graphs; Miner Llama's decode is about 2,500 launch groups a token). A kernel that
; only exits, one block of 32 threads, launched N times from one push buffer (N = 1, 16, 256, 1,024), back to back and
; with WAIT_FOR_IDLE after each (as gp10x_graph.asm orders a stream), then one semaphore release; timed from the
; submission to the semaphore, the least of 5 tries. Prints per N and kind the time and the time a launch, and the
; slope between N = 16 and N = 1,024 (the cost of one more launch, without the submission and the wait). Card 0.
; Exit 0; on the fake driver the kernels do not run but the semaphores are released, so it completes (times mean
; nothing there).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%include "sass_sm61_forms.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_u64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release

%define TRIES 5

section .rodata
align 256, db 0
k_exit:
%define S61_KBASE k_exit
    S61_CTRL S61C(15,1,7,7,0,0), S61C(15,1,7,7,0,0), S61C(15,1,7,7,0,0)
    EXIT 7, 0
    NOP 7, 0
    NOP 7, 0
%undef S61_KBASE
k_exit_end:
counts:     dd 1, 16, 256, 1024
s_bb:       db "launch cost, back to back, ", 0
s_wfi:      db "launch cost, WAIT_FOR_IDLE after each, ", 0
s_n:        db " launches: ", 0
s_us:       db " us (", 0
s_ns:       db " ns a launch)", 10, 0
s_slope:    db "  one more launch (16 to 1,024): ", 0
s_slope2:   db " ns", 10, 0
s_fail:     db "launch_cost failed at step ", 0
s_nl:       db 10, 0

section .bss
alignb 16
lp:         resb LP_SIZE
work:       resq 1                      ; QMD at +0, constant bank 0 at +0x100, the semaphore at +0x800
pb:         resq 1
ts:         resq 2
seq:        resq 1
best:       resq 8                      ; per count: the least ns, for one kind

section .text
global _start

now_ns:
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    rax, rax, 1000000000
    add     rax, [ts + 8]
    ret

; one kind: esi = 1 for WAIT_FOR_IDLE after each launch; fills best[] and prints its lines (rdi = label)
run_kind:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r15, rdi                    ; label
    mov     r14d, esi                   ; wait for idle?
    xor     ebp, ebp                    ; count index
.count:
    cmp     ebp, 4
    jae     .slope
    lea     rax, [counts]
    mov     r13d, [rax + rbp * 4]       ; N
    mov     qword [best + rbp * 8], -1
    xor     ebx, ebx                    ; try
.try:
    cmp     ebx, TRIES
    jae     .print
    ; the push buffer: N launches (and waits), then the release
    mov     rdi, [pb]
    xor     r12d, r12d
.l:
    cmp     r12d, r13d
    jae     .rel
    mov     rsi, [work]
    call    gp10x_push_launch
    mov     rdi, rax
    test    r14d, r14d
    jz      .nl
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
.nl:
    inc     r12d
    jmp     .l
.rel:
    inc     qword [seq]
    mov     rsi, [work]
    add     rsi, 0x800
    mov     edx, [seq]
    call    gp10x_push_sem_release
    sub     rax, [pb]
    shr     rax, 2
    mov     r12, rax                    ; dwords
    sfence
    call    now_ns
    push    rax
    push    rax
    mov     rdi, [pb]
    mov     rsi, r12
    call    gpu_submit_compute
    mov     rdi, [work]
    add     rdi, 0x800
    mov     esi, [seq]
    call    gpu_wait_u64
    call    now_ns
    pop     rcx
    pop     rcx
    sub     rax, rcx
    cmp     rax, [best + rbp * 8]
    jae     .nb
    mov     [best + rbp * 8], rax
.nb:
    inc     ebx
    jmp     .try
.print:
    mov     rdi, r15
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [s_n]
    call    sys_write_str
    mov     rax, [best + rbp * 8]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_us]
    call    sys_write_str
    mov     rax, [best + rbp * 8]
    xor     edx, edx
    mov     ecx, r13d
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_ns]
    call    sys_write_str
    inc     ebp
    jmp     .count
.slope:
    lea     rdi, [s_slope]
    call    sys_write_str
    mov     rax, [best + 3 * 8]
    sub     rax, [best + 1 * 8]
    jae     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     ecx, 1024 - 16
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_slope2]
    call    sys_write_str
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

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
    inc     r15d                        ; 2: the kernel
    mov     rbx, [g_gpu_cur]
    mov     rdi, [rbx + GPU_CODE_VA]
    lea     rsi, [k_exit]
    mov     ecx, k_exit_end - k_exit
    rep     movsb
    inc     r15d                        ; 3: the buffers
    mov     edi, 0x1000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [work], rax
    mov     qword [rax + 0x800], 0
    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [pb], rax
    inc     r15d                        ; 4: the descriptor, written once and launched N times
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_PROGRAM_OFFSET], 0
    mov     dword [rsi + LP_GRID_X], 1
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 32
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
    mov     dword [rsi + LP_REGS], 8
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    mov     rax, [work]
    add     rax, 0x100
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], 0x150
    mov     rdi, [work]
    call    gp10x_fill_qmd
    mov     rdi, [work]
    add     rdi, 0x100
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    inc     r15d                        ; 5: the runs
    lea     rdi, [s_bb]
    xor     esi, esi
    call    run_kind
    lea     rdi, [s_wfi]
    mov     esi, 1
    call    run_kind
    xor     edi, edi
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
