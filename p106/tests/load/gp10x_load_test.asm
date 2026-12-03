; gp10x_load_test.asm - load a GGUF model (argv[1]: its first shard) onto N_CARDS cards (default 9) with the v5
; preset's split (-ts 6,6,6,6,5,6,5,6,3, -ngl 99) through gguf_p106.asm and gp10x_load.asm, then read every placed
; tensor back from VRAM with the copy engine and compare it with the file. Prints one line a tensor
; ("T <name> <card> ok|BAD", card -1 = left on the host) and "loaded <n> tensors (<bytes> bytes) on <N> cards, all
; verified" when every byte matches. Run under p106/tests/fakerm/fakerm with FAKERM_CARDS=N_CARDS, or on a rig.
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

%ifndef N_CARDS
%define N_CARDS 9
%endif
%define STAGING     0x40000
%define RB_BYTES    0x400000            ; read-back buffer per card

extern gpu_init, gpu_select, gpu_alloc, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gguf_open, gguf_find_kv, g_gguf, g_gguf_tensors, gp10x_load_model, gguf_willneed

%define GM_NTENSORS 4
%define GM_BASE     16
%define GT_NAME     0
%define GT_SHARD    48
%define GT_OFFSET   56
%define GT_BYTES    64
%define GT_SIZE     80
%define GK_VALUE    16

section .rodata
split:      dd 6.0, 6.0, 6.0, 6.0, 5.0, 6.0, 5.0, 6.0, 3.0, 1.0, 1.0, 1.0
k_blocks:   db "qwen4exp.block_count", 0
s_open:     db "gguf_open failed: ", 0
s_init:     db "gpu_init failed on card ", 0
s_load:     db "gp10x_load_model failed: ", 0
s_t:        db "T ", 0
s_sp:       db " ", 0
s_ok:       db " ok", 10, 0
s_bad:      db " BAD", 10, 0
s_loaded:   db "loaded ", 0
s_tensors:  db " tensors (", 0
s_bytes:    db " bytes) on ", 0
s_cards:    db " cards, all verified", 10, 0
s_mismatch: db "some tensors differ", 10, 0
s_nl:       db 10, 0
s_minus1:   db "-1", 0

section .bss
alignb 16
ld:         resb 168
place:      resd 8192
vaddr:      resq 8192
rb:         resq N_CARDS                ; read-back buffers
argv1:      resq 1

section .text
global _start
_start:
    mov     rax, [rsp]
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    cmp     rax, 3
    jb      .quiet
    mov     rcx, [rsp + 24]
    cmp     word [rcx], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
    and     rsp, -16
    sub     rsp, 64                         ; [rsp + 8 .. 32]: the read-back loop's cursors
    mov     rdi, [argv1]
    call    gguf_open
    test    rax, rax
    jnz     .open_fail
    xor     r12d, r12d
.init:
    mov     edi, r12d
    call    gpu_init
    test    rax, rax
    jnz     .init_fail
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .init

    lea     rbx, [ld]
    lea     rax, [split]
    mov     [rbx + 0], rax
    mov     dword [rbx + 8], N_CARDS
    lea     rdi, [k_blocks]
    call    gguf_find_kv
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [rbx + 12], eax                 ; n_layer
    mov     dword [rbx + 16], 99
    mov     dword [rbx + 20], STAGING
    lea     rax, [place]
    mov     [rbx + 24], rax
    lea     rax, [vaddr]
    mov     [rbx + 32], rax
    mov     rdi, rbx
    call    gp10x_load_model
    test    rax, rax
    jnz     .load_fail

    ; ---- read every placed tensor back and compare
    xor     r12d, r12d                      ; tensor
    xor     r15d, r15d                      ; mismatches
    xor     ebp, ebp                        ; bytes placed
.t:
    lea     rax, [g_gguf]
    cmp     r12d, [rax + GM_NTENSORS]
    jae     .summary
    imul    r13, r12, GT_SIZE
    lea     rax, [g_gguf_tensors]
    add     r13, rax
    lea     rdi, [s_t]
    call    sys_write_str
    mov     rsi, [r13 + GT_NAME]            ; the name (GGUF string)
    mov     rdx, [rsi]
    add     rsi, 8
    mov     edi, 1
    mov     eax, 1
    syscall
    lea     rdi, [s_sp]
    call    sys_write_str
    lea     rcx, [place]
    movsxd  r14, dword [rcx + r12 * 4]
    test    r14, r14
    jns     .on_card
    lea     rdi, [s_minus1]
    call    sys_write_str
    lea     rdi, [s_ok]
    call    sys_write_str
    jmp     .t_next
.on_card:
    mov     rdi, r14
    call    sys_print_u64
    mov     edi, r14d
    call    gpu_select
    lea     rcx, [rb]
    cmp     qword [rcx + r14 * 8], 0
    jne     .have_rb
    mov     edi, RB_BYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED   ; the CPU compares it
    call    gpu_alloc
    lea     rcx, [rb]
    mov     [rcx + r14 * 8], rax
.have_rb:
    mov     eax, [r13 + GT_SHARD]
    lea     rcx, [g_gguf]
    mov     rbx, [rcx + GM_BASE + rax * 8]
    add     rbx, [r13 + GT_OFFSET]          ; the file's bytes
    lea     rcx, [vaddr]
    mov     rax, [rcx + r12 * 8]
    mov     [rsp + 8], rax                  ; VRAM cursor
    mov     rax, [r13 + GT_BYTES]
    add     rbp, rax
    mov     [rsp + 16], rax                 ; bytes left
    xor     ecx, ecx
    mov     [rsp + 24], rcx                 ; this tensor differs
.part:
    mov     rdx, [rsp + 16]
    test    rdx, rdx
    jz      .t_done
    mov     eax, RB_BYTES
    cmp     rdx, rax
    cmova   rdx, rax
    mov     [rsp + 32], rdx
    lea     rcx, [rb]
    mov     rdi, [rcx + r14 * 8]
    mov     rsi, [rsp + 8]
    call    gpu_dma_copy                    ; VRAM -> read-back buffer
    mov     rdi, rbx                        ; this part of the file and the next asked for ahead
    mov     esi, 2 * RB_BYTES
    call    gguf_willneed
    lea     rcx, [rb]
    mov     rsi, [rcx + r14 * 8]
    mov     rdi, rbx
    mov     rcx, [rsp + 32]
    repe    cmpsb
    je      .same
    mov     qword [rsp + 24], 1
.same:
    mov     rdx, [rsp + 32]
    add     rbx, rdx
    add     [rsp + 8], rdx
    sub     [rsp + 16], rdx
    jmp     .part
.t_done:
    cmp     qword [rsp + 24], 0
    jne     .t_bad
    lea     rdi, [s_ok]
    call    sys_write_str
    jmp     .t_next
.t_bad:
    inc     r15d
    lea     rdi, [s_bad]
    call    sys_write_str
.t_next:
    inc     r12d
    jmp     .t
.summary:
    test    r15d, r15d
    jnz     .mismatch
    lea     rdi, [s_loaded]
    call    sys_write_str
    lea     rax, [g_gguf]
    mov     edi, [rax + GM_NTENSORS]
    call    sys_print_u64
    lea     rdi, [s_tensors]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [s_bytes]
    call    sys_write_str
    mov     edi, N_CARDS
    call    sys_print_u64
    lea     rdi, [s_cards]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.mismatch:
    lea     rdi, [s_mismatch]
    jmp     .fail
.open_fail:
    mov     rbx, rax
    lea     rdi, [s_open]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_hex64
    lea     rdi, [s_nl]
    jmp     .fail
.init_fail:
    lea     rdi, [s_init]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_nl]
    jmp     .fail
.load_fail:
    mov     rbx, rax
    lea     rdi, [s_load]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_hex64
    lea     rdi, [s_nl]
.fail:
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
