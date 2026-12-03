; ============================================================================
; pcie_bw.asm - each card's PCIe bandwidth through its copy engine (the P106s of these rigs sit on PCIe 1.0 x1
; risers: this bounds the model load, LA31r, and every hop through host memory), and all cards' at once.
;   per card: 8 MiB from host memory to VRAM and back, in 1 MiB copies (each one submitted and waited, as gpu_dma_copy
;   does), the bytes that come back compared with the ones sent; MB/s each way;
;   all cards at once: each card's 8 MiB host-to-VRAM copies in one push buffer, every card submitted before any is
;   waited for; the total MB/s.
; Prints "card i: host to VRAM x MB/s, VRAM to host y MB/s, data ok" per card and the all-cards line. Exit 0 when every
; card's data came back right. Run under p106/tests/fakerm/fakerm with FAKERM_CARDS=N_CARDS, or on a rig.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

%ifndef N_CARDS
%define N_CARDS 9
%endif

extern gpu_init, gpu_select, gpu_alloc, gpu_dma_copy, gpu_submit_copy, gpu_wait_u64, g_gpu_verbose
extern sys_write_str, sys_print_u64
extern gp10x_push_copy, gp10x_push_sem_release

%define BYTES       (8 << 20)
%define CHUNK       (1 << 20)
%define SYS_CPU     (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)

section .rodata
s_card:     db "card ", 0
s_h2d:      db ": host to VRAM ", 0
s_d2h:      db " MB/s, VRAM to host ", 0
s_ok:       db " MB/s, data ok", 10, 0
s_bad:      db " MB/s, DATA DIFFERS", 10, 0
s_all:      db "all ", 0
s_all2:     db " cards at once, host to VRAM: ", 0
s_all3:     db " MB/s in all", 10, 0
s_fail:     db "pcie_bw failed at step ", 0
s_nl:       db 10, 0

section .bss
alignb 16
p_src:      resq N_CARDS
p_dst:      resq N_CARDS
p_vram:     resq N_CARDS
p_pb:       resq N_CARDS
ts:         resq 2
bad:        resq 1

section .text
global _start

now_us:
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    rax, rax, 1000000
    mov     rcx, rax
    mov     rax, [ts + 8]
    xor     edx, edx
    mov     r8d, 1000
    div     r8
    add     rax, rcx
    ret

; rdi = microseconds for BYTES -> prints MB/s (decimal MB, 10^6 bytes)
print_mbs:
    test    rdi, rdi
    jnz     .d
    inc     rdi
.d:
    mov     rax, BYTES
    xor     edx, edx
    div     rdi                         ; bytes per microsecond = MB/s
    mov     rdi, rax
    jmp     sys_print_u64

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
    xor     r12d, r12d
.init:
    mov     edi, r12d
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .init
    inc     r15d                        ; 2: buffers
    xor     r12d, r12d
.bufs:
    mov     edi, r12d
    call    gpu_select
    mov     edi, BYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [p_src + r12 * 8], rax
    mov     rdi, rax                    ; a pattern that differs per card and per word
    xor     ecx, ecx
.fill:
    imul    eax, ecx, 0x2545f491
    xor     eax, r12d
    mov     [rdi + rcx * 4], eax
    inc     ecx
    cmp     ecx, BYTES / 4
    jb      .fill
    mov     edi, BYTES
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [p_dst + r12 * 8], rax
    mov     edi, BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [p_vram + r12 * 8], rax
    mov     edi, 0x1000
    mov     esi, SYS_CPU
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [p_pb + r12 * 8], rax
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .bufs
    inc     r15d                        ; 3: each card alone
    xor     r12d, r12d
.card:
    cmp     r12d, N_CARDS
    jae     .together
    mov     edi, r12d
    call    gpu_select
    ; host to VRAM
    call    now_us
    mov     r13, rax
    xor     ebx, ebx
.h2d:
    mov     rdi, [p_vram + r12 * 8]
    add     rdi, rbx
    mov     rsi, [p_src + r12 * 8]
    add     rsi, rbx
    mov     edx, CHUNK
    call    gpu_dma_copy
    add     ebx, CHUNK
    cmp     ebx, BYTES
    jb      .h2d
    call    now_us
    sub     rax, r13
    mov     r14, rax                    ; host to VRAM, us
    ; VRAM to host, into a cleared buffer
    mov     rdi, [p_dst + r12 * 8]
    xor     eax, eax
    mov     ecx, BYTES / 8
    rep     stosq
    sfence
    call    now_us
    mov     r13, rax
    xor     ebx, ebx
.d2h:
    mov     rdi, [p_dst + r12 * 8]
    add     rdi, rbx
    mov     rsi, [p_vram + r12 * 8]
    add     rsi, rbx
    mov     edx, CHUNK
    call    gpu_dma_copy
    add     ebx, CHUNK
    cmp     ebx, BYTES
    jb      .d2h
    call    now_us
    sub     rax, r13
    mov     r13, rax                    ; VRAM to host, us
    ; report
    lea     rdi, [s_card]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_h2d]
    call    sys_write_str
    mov     rdi, r14
    call    print_mbs
    lea     rdi, [s_d2h]
    call    sys_write_str
    mov     rdi, r13
    call    print_mbs
    mov     rsi, [p_src + r12 * 8]
    mov     rdi, [p_dst + r12 * 8]
    mov     ecx, BYTES / 8
    repe    cmpsq
    lea     rdi, [s_ok]
    je      .rep
    lea     rdi, [s_bad]
    inc     qword [bad]
.rep:
    call    sys_write_str
    inc     r12d
    jmp     .card
.together:
    inc     r15d                        ; 4: all cards at once
    xor     r12d, r12d
.pbs:
    mov     rdi, [p_pb + r12 * 8]
    xor     ebx, ebx
.pc:
    mov     rsi, [p_vram + r12 * 8]
    add     rsi, rbx
    mov     rdx, [p_src + r12 * 8]
    add     rdx, rbx
    mov     ecx, CHUNK
    call    gp10x_push_copy
    mov     rdi, rax
    add     ebx, CHUNK
    cmp     ebx, BYTES
    jb      .pc
    mov     rsi, [p_pb + r12 * 8]
    add     rsi, 0xf00                  ; this card's semaphore
    mov     qword [rsi], 0
    mov     edx, 1
    call    gp10x_push_sem_release
    sub     rax, [p_pb + r12 * 8]
    shr     rax, 2
    mov     [p_dst + r12 * 8], rax      ; (the destination buffers are done with: their slots hold the dword counts)
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .pbs
    sfence
    call    now_us
    mov     r13, rax
    xor     r12d, r12d
.sub:
    mov     edi, r12d
    call    gpu_select
    mov     rdi, [p_pb + r12 * 8]
    mov     rsi, [p_dst + r12 * 8]
    call    gpu_submit_copy
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .sub
    xor     r12d, r12d
.wait:
    mov     rdi, [p_pb + r12 * 8]
    add     rdi, 0xf00
    mov     esi, 1
    call    gpu_wait_u64
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .wait
    call    now_us
    sub     rax, r13
    mov     r13, rax
    lea     rdi, [s_all]
    call    sys_write_str
    mov     edi, N_CARDS
    call    sys_print_u64
    lea     rdi, [s_all2]
    call    sys_write_str
    test    r13, r13
    jnz     .dv
    inc     r13
.dv:
    mov     rax, BYTES * N_CARDS
    xor     edx, edx
    div     r13
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_all3]
    call    sys_write_str
    xor     edi, edi
    cmp     qword [bad], 0
    je      .exit
    mov     edi, 2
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
