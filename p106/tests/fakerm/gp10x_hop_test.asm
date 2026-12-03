; ============================================================================
; gp10x_hop_test.asm - the CPU-free hop between cards: 64 KiB go from card 0 through every card's VRAM to card
; N_CARDS-1 (default 9) with no CPU step on the way. Each card i owns a host buffer H_i (data and a semaphore) shared
; with card i+1 (gpu_share). Card i copies its result into H_i and releases H_i's semaphore; card i+1's copy channel
; acquires that semaphore before it reads H_i. All nine cards' work is submitted before any of it runs, the last card
; first, so only the semaphores can order it. The CPU then waits for the last card's semaphore and compares the bytes.
; Prints "hop ok through N cards", then times the chain (QUEUES LA33r): 20 runs at Flash-Next's decode hop size
; (10,880 bytes: the Q8_0 residual of 4 x 2,560 values) and 20 at 64 KiB, each run checked; per size the mean and least
; time a run (N-1 hops, every card copying in and out, the host's submission of N push buffers included) and the mean
; a hop; then the decode size again in 2, 4 and 8 chunks a hop (each chunk released and acquired on its own, so card i+1
; copies a chunk while card i copies the next); then a four-token verify hop (43,520 bytes) whole and in 2, 4 and 8
; chunks. Built with -DN_CARDS=2 it times one hop alone (card 0 to card 1), but each card's channel then also carries the
; source and output copies; built with -DHOP_ONLY each timed run is the hop alone: card 0's bytes are put in its VRAM
; and the last card's copied out to be checked outside the clock, each run with new bytes. Exits 0. Run under p106/tests/fakerm/fakerm with FAKERM_CARDS=N_CARDS,
; or on a rig.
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
%ifdef HOP_ONLY
s_tim:      db "hop-only timing, ", 0
%else
s_tim:      db "hop timing, ", 0
%endif
s_in:       db " bytes in ", 0
s_chunks:   db " chunks through ", 0
s_tim2:     db " bytes through ", 0
s_tim3:     db " cards: mean ", 0
s_tim4:     db " us a run, least ", 0
s_tim5:     db " us; mean ", 0
s_tim6:     db " us a hop (20 runs, each checked)", 10, 0
s_tbad:     db "hop timing: a run's output differs", 10, 0
s_nl:       db 10, 0

section .bss
alignb 16
p_vram:     resq N_CARDS
p_h:        resq N_CARDS
p_pb:       resq N_CARDS
p_pbn:      resq N_CARDS                ; dwords in each card's push buffer
p_src:      resq 1
p_out:      resq 1
t_sum:      resq 1
t_min:      resq 1
t_ts:       resq 2
t_val:      resq 1
hop_k:      resd 1                      ; chunks a hop (1: the whole hop at once)
hop_cs:     resd 1                      ; bytes a chunk
hop_len:    resd 1                      ; this chunk's bytes
hop_keff:   resd 1                      ; the chunks the last run used
hop_mode:   resd 1                      ; 1: the hop alone (card 0 copies nothing in, the last card nothing out)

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

    ; ---- every card's commands, written before anything is submitted; then the chain runs once
    lea     rcx, [p_pb]
    mov     rax, [rcx + (N_CARDS - 1) * 8]
    mov     qword [rax + 0xf00], 0              ; the final semaphore
    mov     dword [hop_k], 1
    mov     r14d, 1                             ; this run (semaphore values run * 16 + chunk + 1)
    mov     r15d, NBYTES                        ; the bytes handed on
    call    hop_run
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
    mov     dword [t_val], 1
    mov     edi, 10880
    call    hop_timing
    test    eax, eax
    jnz     .tbad
    mov     edi, NBYTES
    call    hop_timing
    test    eax, eax
    jnz     .tbad
    mov     dword [hop_k], 2                    ; the decode hop in chunks: card i+1 starts on a chunk while card i
.chunked:                                       ; copies the next
    mov     edi, 10880
    call    hop_timing
    test    eax, eax
    jnz     .tbad
    mov     eax, [hop_k]
    shl     eax, 1
    mov     [hop_k], eax
    cmp     eax, 8
    jbe     .chunked
    mov     dword [hop_k], 1                    ; a four-token verify hop (43,520 bytes), whole and in 2, 4 and 8
.verify:                                        ; chunks: the hop Miner Llama's preset cuts in 4
    mov     edi, 43520
    call    hop_timing
    test    eax, eax
    jnz     .tbad
    mov     eax, [hop_k]
    shl     eax, 1
    mov     [hop_k], eax
    cmp     eax, 8
    jbe     .verify
    xor     edi, edi
    jmp     .exit
.tbad:
    lea     rdi, [s_tbad]
    jmp     .fail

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

hop_run:                                        ; r14d = the run, r15d = bytes, [hop_k] = chunks a hop
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     eax, r15d                           ; chunk bytes: ceil(bytes / chunks), a multiple of 16
    mov     ecx, [hop_k]
    add     eax, ecx
    dec     eax
    xor     edx, edx
    div     ecx
    add     eax, 15
    and     eax, -16
    mov     [hop_cs], eax
    xor     r12d, r12d
.cmds:
    lea     rcx, [p_pb]
    mov     r13, [rcx + r12 * 8]                ; push buffer; its last 0x100 bytes hold the final semaphore
    mov     rdi, r13
    xor     ebx, ebx                            ; chunk
.chunk:
    mov     eax, ebx
    imul    eax, [hop_cs]
    cmp     eax, r15d
    jae     .chunks_done
    mov     ebp, eax                            ; this chunk's offset
    mov     ecx, r15d
    sub     ecx, ebp
    cmp     ecx, [hop_cs]
    jbe     .len
    mov     ecx, [hop_cs]
.len:
    mov     [hop_len], ecx
    test    r12d, r12d
    jnz     .from_prev
    cmp     dword [hop_mode], 0
    jne     .after_in                           ; the hop alone: card 0's bytes are already in its VRAM
    mov     rdx, [p_src]                        ; card 0: its own source
    add     rdx, rbp
    jmp     .in
.from_prev:
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8 - 8]
    add     rsi, H_SEM
    mov     edx, r14d
    shl     edx, 4
    lea     edx, [rdx + rbx + 1]
    call    gp10x_push_sem_acquire_geq          ; wait for card i-1's release of this chunk, in this channel
    mov     rdi, rax
    lea     rcx, [p_h]
    mov     rdx, [rcx + r12 * 8 - 8]            ; card i-1's hop buffer, seen at the same address
    add     rdx, rbp
.in:
    lea     rcx, [p_vram]
    mov     rsi, [rcx + r12 * 8]
    add     rsi, rbp
    mov     ecx, [hop_len]
    call    gp10x_push_copy                     ; into this card's VRAM
    mov     rdi, rax
.after_in:
    lea     rcx, [p_vram]
    mov     rdx, [rcx + r12 * 8]
    add     rdx, rbp
    lea     eax, [r12 + 1]
    cmp     eax, N_CARDS
    je      .to_out
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8]
    add     rsi, rbp
    mov     ecx, [hop_len]
    call    gp10x_push_copy                     ; out to this card's hop buffer
    mov     rdi, rax
    lea     rcx, [p_h]
    mov     rsi, [rcx + r12 * 8]
    add     rsi, H_SEM
    jmp     .release
.to_out:
    cmp     dword [hop_mode], 0
    jne     .final                              ; the hop alone: the bytes stay in the last card's VRAM
    mov     rsi, [p_out]
    add     rsi, rbp
    mov     ecx, [hop_len]
    call    gp10x_push_copy                     ; the last card: to its output
    mov     rdi, rax
.final:
    lea     rsi, [r13 + 0xf00]                  ; the final semaphore
.release:
    mov     edx, r14d
    shl     edx, 4
    lea     edx, [rdx + rbx + 1]
    call    gp10x_push_sem_release
    mov     rdi, rax
    inc     ebx
    jmp     .chunk
.chunks_done:
    mov     [hop_keff], ebx                     ; the chunks this run used
    mov     rax, rdi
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
    mov     esi, r14d
    shl     esi, 4
    add     esi, [hop_keff]
    call    gpu_wait_u64
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef HOP_ONLY
; card 0: edi bytes from the source into its VRAM; released at its push buffer + 0xf00 with the run's value, waited for
hop_prep:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    xor     edi, edi
    call    gpu_select
    mov     r12, [p_pb]
    lea     r13, [r12 + 0xf00]
    mov     qword [r13], 0
    mov     rdi, r12
    mov     rsi, [p_vram]
    mov     rdx, [p_src]
    mov     ecx, ebx
    call    gp10x_push_copy
    mov     rdi, rax
    mov     rsi, r13
    mov     edx, [t_val]
    call    gp10x_push_sem_release
    mov     rsi, rax
    sub     rsi, r12
    shr     rsi, 2
    mov     rdi, r12
    call    gpu_submit_copy
    mov     rdi, r13
    mov     esi, [t_val]
    call    gpu_wait_u64
    pop     r13
    pop     r12
    pop     rbx
    ret

; the last card: edi bytes from its VRAM to the output; released on the final semaphore with run * 16 + 15, waited for
hop_drain:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     edi, N_CARDS - 1
    call    gpu_select
    lea     rcx, [p_pb]
    mov     r12, [rcx + (N_CARDS - 1) * 8]
    lea     r13, [r12 + 0xf00]
    mov     rdi, r12
    mov     rsi, [p_out]
    lea     rcx, [p_vram]
    mov     rdx, [rcx + (N_CARDS - 1) * 8]
    mov     ecx, ebx
    call    gp10x_push_copy
    mov     rdi, rax
    mov     rsi, r13
    mov     edx, [t_val]
    shl     edx, 4
    add     edx, 15
    call    gp10x_push_sem_release
    mov     rsi, rax
    sub     rsi, r12
    shr     rsi, 2
    mov     rdi, r12
    call    gpu_submit_copy
    mov     rdi, r13
    mov     esi, [t_val]
    shl     esi, 4
    add     esi, 15
    call    gpu_wait_u64
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

now_us:                                         ; -> rax = CLOCK_MONOTONIC in microseconds
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [t_ts]
    syscall
    mov     rax, [t_ts]
    imul    rax, rax, 1000000
    mov     rcx, rax
    mov     rax, [t_ts + 8]
    xor     edx, edx
    mov     r8d, 1000
    div     r8
    add     rax, rcx
    ret

; 20 timed runs of edi bytes; each run's output cleared first and compared after (outside the clock) -> eax = 0, or 1
hop_timing:
    push    rbx
    push    rbp
    push    r12
    mov     ebp, edi                            ; bytes
    mov     qword [t_sum], 0
    mov     qword [t_min], -1
    xor     ebx, ebx
.run:
    cmp     ebx, 20
    jae     .report
    mov     rdi, [p_out]
    xor     eax, eax
    mov     ecx, ebp
    rep     stosb
    sfence
    inc     dword [t_val]
    mov     r14d, [t_val]
    mov     r15d, ebp
%ifdef HOP_ONLY
    mov     rdi, [p_src]                        ; new bytes each run: qword j = run << 32 | j
    mov     eax, r14d
    shl     rax, 32
    mov     ecx, ebp
    shr     ecx, 3
.pat:
    mov     [rdi], rax
    add     rdi, 8
    inc     rax
    dec     ecx
    jnz     .pat
    sfence
    mov     edi, ebp
    call    hop_prep                            ; card 0's VRAM gets them, outside the clock
    mov     dword [hop_mode], 1
%endif
    call    now_us
    mov     r12, rax
    call    hop_run
    call    now_us
    sub     rax, r12
%ifdef HOP_ONLY
    mov     dword [hop_mode], 0
    push    rax
    push    rax
    mov     edi, ebp
    call    hop_drain                           ; the last card's VRAM out to be checked, outside the clock
    pop     rax
    pop     rax
%endif
    add     [t_sum], rax
    cmp     rax, [t_min]
    jae     .nomin
    mov     [t_min], rax
.nomin:
    mov     rsi, [p_src]
    mov     rdi, [p_out]
    mov     ecx, ebp
    repe    cmpsb
    jne     .bad
    inc     ebx
    jmp     .run
.report:
    lea     rdi, [s_tim]
    call    sys_write_str
    mov     edi, ebp
    call    sys_print_u64
    cmp     dword [hop_k], 1
    jbe     .nochunks
    lea     rdi, [s_in]
    call    sys_write_str
    mov     edi, [hop_k]
    call    sys_print_u64
    lea     rdi, [s_chunks]
    call    sys_write_str
    jmp     .named
.nochunks:
    lea     rdi, [s_tim2]
    call    sys_write_str
.named:
    mov     edi, N_CARDS
    call    sys_print_u64
    lea     rdi, [s_tim3]
    call    sys_write_str
    mov     rax, [t_sum]
    xor     edx, edx
    mov     ecx, 20
    div     rcx
    mov     rbx, rax
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_tim4]
    call    sys_write_str
    mov     rdi, [t_min]
    call    sys_print_u64
    lea     rdi, [s_tim5]
    call    sys_write_str
    mov     rax, rbx
    xor     edx, edx
    mov     ecx, N_CARDS - 1
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_tim6]
    call    sys_write_str
    xor     eax, eax
    jmp     .ret
.bad:
    mov     eax, 1
.ret:
    pop     r12
    pop     rbp
    pop     rbx
    ret
