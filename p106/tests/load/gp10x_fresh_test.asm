; gp10x_fresh_test.asm - the port's own start state (LA86, gp10x_fresh.asm) for one card of a census, read back for the
; desk check against Miner Llama's window-1 "before" dumps (p106/tests/load/check_fresh.sh, start_state.py check).
;
;   gp10x_fresh_test <out dir> <census card>        (under p106/tests/fakerm/fakerm, or on a rig)
;
; Every window-1 buffer of the census card (start_state.inc's fr_regs, in their order) is allocated on card 0 and
; filled with 0xA5 bytes first (a card's memory may hold anything, and the fake card's starts zeroed), then given the
; port's start state: gp10x_fresh_tables once (the warm-up's passes, fr_warm), gp10x_fresh_fill on each buffer, with
; the pool tables' rows on the card's tables buffer (fr_tabs). Each buffer is then read back with the copy engine to
; <out dir>/c<census card>_<its index>.bin. Prints the rows the tables hold and one line a buffer; exit 0, or 2 when a
; step fails.
bits 64
default rel

%include "nvrm_gp10x.inc"
%include "start_state.inc"

%define STAGE       (16 << 20)                  ; the staging buffer: zeros, the tables, the read-back
%define PS_CAP_ROWS 32832                       ; the pool tables' rows, kpool_pad(32,768) (gp10x_inputs.asm)

extern gpu_init, gpu_alloc, gpu_dma_copy, sys_write_str, sys_print_u64
extern gp10x_fresh_tables, gp10x_fresh_fill

section .rodata
s_init:     db "gpu_init failed", 10, 0
s_fail:     db "failed at step ", 0
s_rows:     db "pool tables after the warm-up: ", 0
s_rows2:    db " rows held", 10, 0
s_buf:      db "buffer ", 0
s_sp:       db " ", 0
s_tab:      db " (the pool tables)", 0
s_done:     db " made and read back", 10, 0
s_nl:       db 10, 0

section .bss
alignb 16
ps:         resq 5
po:         resq 4
ps_cells:   resd PS_CAP_ROWS
ps_idxs:    resd PS_CAP_ROWS * 4
ps_chg:     resd PS_CAP_ROWS
pos_b:      resd 64
row_b:      resq 16
rng_b:      resd 32
kp_b:       resd 65536
fr:         resq 4
stage:      resq 1
outdir:     resq 1
card:       resq 1
path:       resb 4096

section .text
global _start
_start:
    mov     rax, [rsp]
    cmp     rax, 3
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [outdir], rcx
    mov     rsi, [rsp + 24]
    xor     eax, eax                            ; the census card, decimal
.dig:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dig_end
    imul    rax, rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .dig
.dig_end:
    mov     [card], rax
    and     rsp, -16
    mov     r15d, 1                             ; 1: the card
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 2: the staging
    mov     edi, STAGE
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [stage], rax
    inc     r15d                                ; 3: the tables after the warm-up
    lea     rax, [ps]
    mov     qword [rax], PS_CAP_ROWS
    mov     qword [rax + 8], 0
    lea     rcx, [ps_cells]
    mov     [rax + 16], rcx
    lea     rcx, [ps_idxs]
    mov     [rax + 24], rcx
    lea     rcx, [ps_chg]
    mov     [rax + 32], rcx
    lea     rax, [po]
    lea     rcx, [pos_b]
    mov     [rax], rcx
    lea     rcx, [row_b]
    mov     [rax + 8], rcx
    lea     rcx, [rng_b]
    mov     [rax + 16], rcx
    lea     rcx, [kp_b]
    mov     [rax + 24], rcx
    lea     rdi, [ps]
    lea     rsi, [po]
    lea     rdx, [fr_warm]
    mov     ecx, FR_NWARM
    call    gp10x_fresh_tables
    push    rax
    lea     rdi, [s_rows]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_rows2]
    call    sys_write_str
    lea     rbx, [fr]
    mov     rax, [stage]
    mov     [rbx], rax
    mov     qword [rbx + 8], STAGE
    lea     rax, [ps]
    mov     [rbx + 16], rax
    xor     r12d, r12d                          ; fr_regs entry
    xor     r13d, r13d                          ; the buffer's index on the census card
.reg:
    cmp     r12d, FR_NREG
    jae     .done
    imul    eax, r12d, 24
    lea     rcx, [fr_regs]
    add     rcx, rax
    mov     rax, [rcx]
    cmp     rax, [card]
    jne     .reg_next
    mov     r14, rcx                            ; the entry: card, census address, bytes
    mov     r15d, 4                             ; 4: the buffer
    mov     rdi, [r14 + 16]
    add     rdi, 0xff                           ; whole 256-byte steps, as the replay tests allocate
    and     rdi, -0x100
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax
    mov     rdi, [stage]                        ; 0xA5 everywhere first
    mov     ecx, STAGE
    mov     al, 0xa5
    rep     stosb
    xor     ebx, ebx
.poison:
    mov     rdx, [r14 + 16]
    sub     rdx, rbx
    jbe     .poisoned
    cmp     rdx, STAGE
    jbe     .p1
    mov     edx, STAGE
.p1:
    push    rdx
    lea     rdi, [rbp + rbx]
    mov     rsi, [stage]
    sub     rsp, 8
    call    gpu_dma_copy
    add     rsp, 8
    pop     rdx
    add     rbx, rdx
    jmp     .poison
.poisoned:
    lea     rbx, [fr]                           ; the pool tables' rows if this is the card's tables buffer
    mov     qword [rbx + 24], 0
    mov     rax, [card]
    shl     rax, 4
    lea     rcx, [fr_tabs]
    mov     rdx, [rcx + rax]
    cmp     rdx, [r14 + 8]
    jne     .fill
    mov     rdx, [rcx + rax + 8]
    mov     [rbx + 24], rdx
.fill:
    mov     r15d, 5                             ; 5: the start state
    mov     rdi, rbp
    mov     rsi, [r14 + 16]
    mov     rdx, rbx
    call    gp10x_fresh_fill
    test    rax, rax
    jnz     .fail
    mov     r15d, 6                             ; 6: the read-back
    call    make_path
    mov     eax, 2                              ; open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644)
    lea     rdi, [path]
    mov     esi, 0x241
    mov     edx, 0o644
    syscall
    test    rax, rax
    js      .fail
    push    rax
    sub     rsp, 8
    xor     ebx, ebx
.rb:
    mov     rdx, [r14 + 16]
    sub     rdx, rbx
    jbe     .rb_done
    cmp     rdx, STAGE
    jbe     .r1
    mov     edx, STAGE
.r1:
    mov     [rsp], rdx
    mov     rdi, [stage]
    lea     rsi, [rbp + rbx]
    call    gpu_dma_copy
    mov     rdi, [rsp + 8]                      ; the file
    mov     rsi, [stage]
    mov     rdx, [rsp]
    call    write_full
    test    rax, rax
    js      .fail
    add     rbx, [rsp]
    jmp     .rb
.rb_done:
    add     rsp, 8
    pop     rdi
    mov     eax, 3                              ; close
    syscall
    lea     rdi, [s_buf]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [s_sp]
    call    sys_write_str
    mov     rdi, [r14 + 16]
    call    sys_print_u64
    cmp     qword [fr + 24], 0
    je      .nt
    lea     rdi, [s_tab]
    call    sys_write_str
.nt:
    lea     rdi, [s_done]
    call    sys_write_str
    inc     r13d
.reg_next:
    inc     r12d
    jmp     .reg
.done:
    mov     eax, 60
    xor     edi, edi
    syscall
.usage:
.fail:
    lea     rdi, [s_fail]
    call    sys_write_str
    mov     rdi, r15
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     eax, 60
    mov     edi, 2
    syscall

; make_path: path = <out dir>/c<card>_<r13>.bin
make_path:
    lea     rdi, [path]
    mov     rsi, [outdir]
.cp:
    mov     al, [rsi]
    test    al, al
    jz      .cp_end
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .cp
.cp_end:
    mov     byte [rdi], '/'
    mov     byte [rdi + 1], 'c'
    add     rdi, 2
    mov     rax, [card]
    call    put_dec
    mov     byte [rdi], '_'
    inc     rdi
    mov     rax, r13
    call    put_dec
    mov     dword [rdi], '.bin'
    mov     byte [rdi + 4], 0
    ret

; put_dec(rax, rdi = out) -> rdi past the digits
put_dec:
    sub     rsp, 32
    mov     rsi, rsp
    xor     ecx, ecx
    mov     r8d, 10
.d:
    xor     edx, edx
    div     r8
    add     dl, '0'
    mov     [rsi + rcx], dl
    inc     ecx
    test    rax, rax
    jnz     .d
.o:
    dec     ecx
    mov     al, [rsi + rcx]
    mov     [rdi], al
    inc     rdi
    test    ecx, ecx
    jnz     .o
    add     rsp, 32
    ret

; write_full(rdi = fd, rsi = bytes, rdx = count) -> rax = 0, or < 0
write_full:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.w:
    test    r13, r13
    jz      .ok
    mov     eax, 1
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .w
.ok:
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret
