; ============================================================================
; gp10x_hop_test.asm - the CPU-free hop between cards: 64 KiB go from card 0 through every card's VRAM to card
; N_CARDS-1 (default 9) with no CPU step on the way. Each card i owns a host buffer H_i (data and a semaphore) shared
; with card i+1 (gpu_share). Card i copies its result into H_i and releases H_i's semaphore; card i+1's copy channel
; acquires that semaphore before it reads H_i. All nine cards' work is submitted before any of it runs, the last card
; first, so only the semaphores can order it. The CPU then waits for the last card's semaphore and compares the bytes.
; Prints "hop ok through N cards" and exits 0. Run under p106/tests/fakerm/fakerm with FAKERM_CARDS=N_CARDS, or on a rig.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

%ifndef N_CARDS
%define N_CARDS 9
%endif

extern gpu_init, gpu_select, gpu_alloc, gpu_share, gpu_submit_copy, gpu_wait_u64, g_gpu_cur, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_push_copy, gp10x_push_sem_release, gp10x_push_sem_acquire_geq

%define NBYTES      0x10000
%define H_BYTES     0x20000             ; data at +0, the semaphore at +H_SEM
%define H_SEM       0x10000
%define SYS_CPU     (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)

section .rodata
s_init:     db "gpu_init failed on card ", 0
s_stage:    db " stage/status ", 0
s_alloc:    db "gpu_alloc failed", 10, 0
s_share:    db "gpu_share failed on card ", 0
s_bad:      db "hop mismatch", 10, 0
s_ok:       db "hop ok through ", 0
s_cards:    db " cards", 10, 0
s_nl:       db 10, 0

section .bss
alignb 16
p_vram:     resq N_CARDS
p_h:        resq N_CARDS
p_pb:       resq N_CARDS
p_pbn:      resq N_CARDS                ; dwords in each card's push buffer
p_src:      resq 1
p_out:      resq 1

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

    ; ---- buffers: per card its VRAM, its hop buffer H (shared with the next card) and a push buffer
    xor     r12d, r12d
.bufs:
    mov     edi, r12d
    call    gpu_select
    mov     edi, NBYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_vram]
    mov     [rcx + r12 * 8], rax
    mov     edi, 0x1000
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_pb]
    mov     [rcx + r12 * 8], rax
    lea     eax, [r12 + 1]
    cmp     eax, N_CARDS
    je      .last_bufs
    mov     edi, H_BYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    lea     rcx, [p_h]
    mov     [rcx + r12 * 8], rax
    mov     qword [rax + H_SEM], 0
    mov     rdi, rax                            ; share H_i with card i+1
    mov     esi, H_BYTES
    lea     ecx, [r12 + 1]
    call    gpu_share
    test    rax, rax
    jnz     .share_fail
    inc     r12d
    jmp     .bufs
.last_bufs:
    mov     edi, 0                              ; card 0's source
    call    gpu_select
    mov     edi, NBYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_src], rax
    mov     rdi, rax
    xor     ecx, ecx
.fill:
    imul    eax, ecx, 0x2545f491
    xor     eax, 0x5106
    mov     [rdi + rcx * 4], eax
    inc     ecx
    cmp     ecx, NBYTES / 4
    jb      .fill
    mov     edi, N_CARDS - 1                    ; the last card's output
    call    gpu_select
    mov     edi, NBYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_fail
    mov     [p_out], rax

    ; ---- every card's commands, written before anything is submitted
    xor     r12d, r12d
.cmds:
    lea     rcx, [p_pb]
    mov     r13, [rcx + r12 * 8]                ; push buffer; its last 0x100 bytes hold the final semaphore
    mov     rdi, r13
    test    r12d, r12d
    jnz     .from_prev
    mov     rdx, [p_src]                        ; card 0: its own source
    jmp     .in
.from_prev:
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8 - 8]
    add     rsi, H_SEM
    mov     edx, 1
    call    gp10x_push_sem_acquire_geq          ; wait for card i-1's release, in this channel
    mov     rdi, rax
    lea     rcx, [p_h]
    mov     rdx, [rcx + r12 * 8 - 8]            ; card i-1's hop buffer, seen at the same address
.in:
    lea     rcx, [p_vram]
    mov     rsi, [rcx + r12 * 8]
    mov     ecx, NBYTES
    call    gp10x_push_copy                     ; into this card's VRAM
    mov     rdi, rax
    lea     rcx, [p_vram]
    mov     rdx, [rcx + r12 * 8]
    lea     eax, [r12 + 1]
    cmp     eax, N_CARDS
    je      .to_out
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8]
    mov     ecx, NBYTES
    call    gp10x_push_copy                     ; out to this card's hop buffer
    mov     rdi, rax
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8]
    add     rsi, H_SEM
    jmp     .release
.to_out:
    mov     rsi, [p_out]
    mov     ecx, NBYTES
    call    gp10x_push_copy                     ; the last card: to its output
    mov     rdi, rax
    lea     rsi, [r13 + 0xf00]                  ; the final semaphore
    mov     qword [rsi], 0
.release:
    mov     edx, 1
    call    gp10x_push_sem_release
    sub     rax, r13
    shr     rax, 2
    lea     rcx, [p_pbn]
    mov     [rcx + r12 * 8], rax
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .cmds

    ; ---- submit, the last card first
    mov     r12d, N_CARDS - 1
.submit:
    mov     edi, r12d
    call    gpu_select
    lea     rcx, [p_pb]
    mov     rdi, [rcx + r12 * 8]
    lea     rcx, [p_pbn]
    mov     rsi, [rcx + r12 * 8]
    call    gpu_submit_copy
    dec     r12d
    jns     .submit

    lea     rcx, [p_pb]
    mov     rdi, [rcx + (N_CARDS - 1) * 8]
    add     rdi, 0xf00
    mov     esi, 1
    call    gpu_wait_u64
    mov     rsi, [p_src]
    mov     rdi, [p_out]
    mov     ecx, NBYTES / 8
    repe    cmpsq
    jne     .bad
    lea     rdi, [s_ok]
    call    sys_write_str
    mov     edi, N_CARDS
    call    sys_print_u64
    lea     rdi, [s_cards]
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
.share_fail:
    lea     rdi, [s_share]
.card_fail:
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.alloc_fail:
    lea     rdi, [s_alloc]
    jmp     .fail
.bad:
    lea     rdi, [s_bad]
.fail:
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
