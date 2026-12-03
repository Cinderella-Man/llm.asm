; ============================================================================
; gp10x_multi_test.asm - N_CARDS Pascal cards (default 9, the rigs' count) in one process through nvrm_gp10x.asm:
; every card initialised (one client, one UVM address space), then on each card a 64 KiB round trip through its VRAM
; (CPU-mapped on odd cards, to map through each card's own device after all cards are open)
; and one launch of the smoke kernel with its completion semaphore, then a chain that hands 64 KiB from card to card
; through host memory with the CPU in between (the shape of Miner Llama's hop between cards). Prints "cards ok" and
; "chain ok" and exits 0 when every step ends as it should. Run it under p106/tests/fakerm/fakerm with
; FAKERM_CARDS=N_CARDS (no card), or on a rig as it is.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"

%ifndef N_CARDS
%define N_CARDS 9
%endif

extern gpu_init, gpu_select, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_hex64, sys_print_u64
extern gp10x_fill_qmd, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release
extern k_smoke_sm61, k_smoke_sm61_end

%include "nvrm_gp10x.inc"
%define SYS_CPU             (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)

%define NBYTES      0x10000
%define W_QMD       0x0000
%define W_CB0       0x0100
%define W_REL0      0x0400
%define W_PB        0x2000
%define W_SEM       0x3000
%define W_OUT       0x8000
%define CB0_SIZE    0x150

section .rodata
s_init:     db "gpu_init failed on card ", 0
s_stage:    db " stage/status ", 0   ; "gpu_init failed on card N stage/status <code> <RM status>"
s_alloc:    db "gpu_alloc failed", 10, 0
s_copy:     db "copy mismatch on card ", 0
s_rel:      db "release0 not written on card ", 0
s_chain:    db "chain mismatch", 10, 0
s_cards:    db "cards ok: ", 0
s_chain_ok: db "chain ok", 10, 0
s_nl:       db 10, 0

section .bss
alignb 16
lp:         resb LP_SIZE
p_src:      resq N_CARDS
p_vram:     resq N_CARDS
p_back:     resq N_CARDS
p_work:     resq N_CARDS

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
    xor     r12d, r12d
.init:
    mov     edi, r12d
    call    gpu_init
    test    rax, rax
    jnz     .init_fail
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .init

    xor     r12d, r12d
.card:
    mov     edi, r12d
    call    gpu_select
    mov     edi, NBYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_src]
    mov     [rcx + r12 * 8], rax
    mov     edi, NBYTES
    mov     esi, r12d                               ; VRAM; on odd cards also CPU-mapped (through the card's device)
    and     esi, 1
    shl     esi, 1                                  ; GPU_ALLOC_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_vram]
    mov     [rcx + r12 * 8], rax
    mov     edi, NBYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_back]
    mov     [rcx + r12 * 8], rax
    mov     edi, NBYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_work]
    mov     [rcx + r12 * 8], rax

    ; this card's pattern
    lea     rcx, [p_src]
    mov     rdi, [rcx + r12 * 8]
    mov     edx, r12d
    shl     edx, 24
    xor     ecx, ecx
.fill:
    imul    eax, ecx, 0x9e3779b1
    xor     eax, edx
    mov     [rdi + rcx * 4], eax
    inc     ecx
    cmp     ecx, NBYTES / 4
    jb      .fill

    lea     rcx, [p_vram]
    mov     rdi, [rcx + r12 * 8]
    lea     rcx, [p_src]
    mov     rsi, [rcx + r12 * 8]
    mov     edx, NBYTES
    call    gpu_dma_copy
    lea     rcx, [p_back]
    mov     rdi, [rcx + r12 * 8]
    lea     rcx, [p_vram]
    mov     rsi, [rcx + r12 * 8]
    mov     edx, NBYTES
    call    gpu_dma_copy
    lea     rcx, [p_src]
    mov     rsi, [rcx + r12 * 8]
    lea     rcx, [p_back]
    mov     rdi, [rcx + r12 * 8]
    mov     ecx, NBYTES / 8
    repe    cmpsq
    jne     .copy_fail

    ; the smoke kernel into this card's code arena, one launch
    mov     rbx, [g_gpu_cur]
    mov     rdi, [rbx + GPU_CODE_VA]
    lea     rsi, [k_smoke_sm61]
    lea     rcx, [k_smoke_sm61_end]
    sub     rcx, rsi
    rep     movsb
    lea     rcx, [p_work]
    mov     r13, [rcx + r12 * 8]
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
    lea     rax, [r13 + W_CB0]
    mov     [rsi + LP_CB0_VA], rax
    mov     dword [rsi + LP_CB0_SIZE], CB0_SIZE
    lea     rax, [r13 + W_REL0]
    mov     [rsi + LP_RELEASE0_VA], rax
    lea     eax, [r12 + 0x5100]
    mov     [rsi + LP_RELEASE0_PAYLOAD], eax
    lea     rdi, [r13 + W_QMD]
    call    gp10x_fill_qmd
    lea     rdi, [r13 + W_CB0]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     rax, [r13 + W_OUT]
    mov     [r13 + W_CB0 + 0x140], rax
    mov     [r13 + W_CB0 + 0x148], r12d             ; base = the card's index
    lea     rdi, [r13 + W_PB]
    lea     rsi, [r13 + W_QMD]
    call    gp10x_push_launch
    mov     rdi, rax
    lea     rsi, [r13 + W_SEM]
    mov     edx, 1
    call    gp10x_push_sem_release
    lea     rdi, [r13 + W_PB]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [r13 + W_SEM]
    mov     esi, 1
    call    gpu_wait_u64
    lea     eax, [r12 + 0x5100]
    cmp     [r13 + W_REL0], eax
    jne     .rel_fail

    inc     r12d
    cmp     r12d, N_CARDS
    jb      .card
    lea     rdi, [s_cards]
    call    sys_write_str
    mov     edi, N_CARDS
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str

    ; ---- the chain: card 0's pattern goes through every card's VRAM, the CPU copying between neighbours
    xor     r12d, r12d
.chain:
    mov     edi, r12d
    call    gpu_select
    test    r12d, r12d
    jz      .hop
    lea     rcx, [p_back]
    mov     rsi, [rcx + r12 * 8 - 8]                ; the previous card's result
    lea     rcx, [p_src]
    mov     rdi, [rcx + r12 * 8]
    mov     ecx, NBYTES / 8
    rep     movsq
.hop:
    lea     rcx, [p_vram]
    mov     rdi, [rcx + r12 * 8]
    lea     rcx, [p_src]
    mov     rsi, [rcx + r12 * 8]
    mov     edx, NBYTES
    call    gpu_dma_copy
    lea     rcx, [p_back]
    mov     rdi, [rcx + r12 * 8]
    lea     rcx, [p_vram]
    mov     rsi, [rcx + r12 * 8]
    mov     edx, NBYTES
    call    gpu_dma_copy
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .chain
    ; card 0's source still holds card 0's pattern
    mov     rsi, [p_src]
    lea     rcx, [p_back]
    mov     rdi, [rcx + (N_CARDS - 1) * 8]
    mov     ecx, NBYTES / 8
    repe    cmpsq
    jne     .chain_fail
    lea     rdi, [s_chain_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit

.init_fail:
    mov     rbx, rax
    lea     rdi, [s_init]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_stage]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_hex64
    mov     rbx, [g_gpu_cur]
    mov     edi, [rbx + GPU_LAST_ERR]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.alloc_fail:
    lea     rdi, [s_alloc]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.copy_fail:
    lea     rdi, [s_copy]
    jmp     .card_fail
.rel_fail:
    lea     rdi, [s_rel]
.card_fail:
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.chain_fail:
    lea     rdi, [s_chain]
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
