; qmd_push_harness.asm - drive 00-engine/kernels/sm61/gp10x_launch.asm with the records qmd_push_test.py writes
; (the same records qmd_push_oracle.c reads) and write the same output.
bits 64
default rel
%include "gp10x_launch.inc"
extern gp10x_fill_qmd, gp10x_qmd_bind_cbuf, gp10x_push_compute_init, gp10x_push_launch
extern gp10x_push_sem_release, gp10x_push_sem_acquire_geq, gp10x_gpfifo_entry, gp10x_fill_cbuf0, gp10x_push_copy
global _start
section .bss
alignb 64
inb:   resb 4 << 20
outb:  resb 16 << 20
push:  resb 4096
qmdb:  resb 256
section .text
_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 4 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     rbx, [inb]                  ; read cursor
    lea     r13, [inb]
    add     r13, r12                    ; end
    lea     r14, [outb]                 ; write cursor
.next:
    cmp     rbx, r13
    jae     .out
    mov     eax, [rbx]
    add     rbx, 4
    cmp     eax, 1
    je      .qmd
    cmp     eax, 2
    je      .init
    cmp     eax, 3
    je      .launch
    cmp     eax, 4
    je      .rel
    cmp     eax, 5
    je      .acq
    cmp     eax, 6
    je      .gp
    cmp     eax, 7
    je      .cb0
    cmp     eax, 8
    je      .qmdb
    cmp     eax, 9
    je      .copy
    jmp     .bad
.qmd:
    lea     rdi, [qmdb]
    mov     rsi, rbx
    call    gp10x_fill_qmd
    lea     rsi, [qmdb]
    mov     rdi, r14
    mov     ecx, 256
    rep     movsb
    mov     r14, rdi
    add     rbx, LP_SIZE
    jmp     .next
.qmdb:                                  ; record 8: an LP record, a count, then (bank, size, VA) triples -> the QMD
    lea     rdi, [qmdb]
    mov     rsi, rbx
    call    gp10x_fill_qmd
    add     rbx, LP_SIZE
    mov     r15d, [rbx]
    add     rbx, 4
.bind:
    test    r15d, r15d
    jz      .qmdb_out
    lea     rdi, [qmdb]
    mov     esi, [rbx]
    mov     ecx, [rbx + 4]
    mov     rdx, [rbx + 8]
    call    gp10x_qmd_bind_cbuf
    add     rbx, 16
    dec     r15d
    jmp     .bind
.qmdb_out:
    lea     rsi, [qmdb]
    mov     rdi, r14
    mov     ecx, 256
    rep     movsb
    mov     r14, rdi
    jmp     .next
.copy:                                  ; record 9: destination, source, bytes -> the copy's command words
    lea     rdi, [push]
    mov     rsi, [rbx]
    mov     rdx, [rbx + 8]
    mov     ecx, [rbx + 16]
    call    gp10x_push_copy
    add     rbx, 20
    jmp     .emit
.init:
    lea     rdi, [push]
    mov     rsi, rbx
    call    gp10x_push_compute_init
    add     rbx, CI_SIZE
    jmp     .emit
.launch:
    lea     rdi, [push]
    mov     rsi, [rbx]
    call    gp10x_push_launch
    add     rbx, 8
    jmp     .emit
.rel:
    lea     rdi, [push]
    mov     rsi, [rbx]
    mov     edx, [rbx + 8]
    call    gp10x_push_sem_release
    add     rbx, 12
    jmp     .emit
.acq:
    lea     rdi, [push]
    mov     rsi, [rbx]
    mov     edx, [rbx + 8]
    call    gp10x_push_sem_acquire_geq
    add     rbx, 12
    jmp     .emit
.gp:
    mov     rdi, [rbx]
    mov     esi, [rbx + 8]
    call    gp10x_gpfifo_entry
    mov     [r14], rax
    add     r14, 8
    add     rbx, 12
    jmp     .next
.cb0:                                   ; record 7: an LP record -> the 0x140-byte reserved area
    mov     rdi, r14
    mov     rsi, rbx
    call    gp10x_fill_cbuf0
    add     r14, 0x140
    add     rbx, LP_SIZE
    jmp     .next
.emit:                                  ; rax = end of the words written at [push]
    lea     rsi, [push]
    sub     rax, rsi
    shr     rax, 2
    mov     [r14], eax
    add     r14, 4
    mov     rdi, r14
    mov     ecx, eax
    rep     movsd
    mov     r14, rdi
    jmp     .next
.out:
    lea     rsi, [outb]
    mov     rdx, r14
    sub     rdx, rsi
.wr:
    test    rdx, rdx
    jz      .exit
    mov     eax, 1
    mov     edi, 1
    syscall
    test    rax, rax
    jle     .bad
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
.bad:
    mov     eax, 60
    mov     edi, 3
    syscall
