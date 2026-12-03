; inputs_harness.asm - inputs_test.py's records through gp10x_inputs.asm. No libc.
; Records on stdin, each a u32 kind:
;   1, u32 blocks, the Q3_K blocks -> the values (float32)
;   2, u32 blocks, the IQ4_NL blocks -> the values
;   3, u32 s, u32 n -> the pass's positions, cache rows, pool ranges, u32 the k-pool update's floats, the floats
;   4 -> the state zeroed (a new server: its first pass sends every row)
bits 64
default rel
extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small
global _start
%define CAP     32832
section .bss
alignb 64
ps:     resq 5
po:     resq 4
cells:  resd CAP
idxs:   resd CAP * 4
chg:    resd CAP
posb:   resd 4 * 65536
rowb:   resq 65536
rngb:   resd 2 * 65536
kpb:    resd 1 << 20
inb:    resb 64 << 20
outb:   resb 256 << 20
section .text
_start:
    xor     r12d, r12d
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [inb]
    add     rsi, r12
    mov     edx, 64 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    lea     r13, [inb]                          ; in
    lea     r14, [inb]
    add     r14, r12                            ; end
    lea     r15, [outb]                         ; out
    call    reset
.rec:
    cmp     r13, r14
    jae     .write
    mov     eax, [r13]
    add     r13, 4
    cmp     eax, 1
    je      .q3k
    cmp     eax, 2
    je      .iq4
    cmp     eax, 3
    je      .pass
    call    reset
    jmp     .rec
.q3k:
    mov     edx, [r13]
    lea     rsi, [r13 + 4]
    imul    rbx, rdx, 110
    mov     rdi, r15
    mov     ebp, edx
    call    gp10x_q3k_rows
    shl     rbp, 10                             ; 256 floats a block
    add     r15, rbp
    lea     r13, [r13 + 4 + rbx]
    jmp     .rec
.iq4:
    mov     edx, [r13]
    lea     rsi, [r13 + 4]
    imul    rbx, rdx, 18
    mov     rdi, r15
    mov     ebp, edx
    call    gp10x_iq4nl_rows
    shl     rbp, 7                              ; 32 floats a block
    add     r15, rbp
    lea     r13, [r13 + 4 + rbx]
    jmp     .rec
.pass:
    mov     esi, [r13]
    mov     edx, [r13 + 4]
    add     r13, 8
    mov     ebp, edx                            ; n
    lea     rdi, [ps]
    lea     rcx, [po]
    call    gp10x_pass_small
    mov     rbx, rax                            ; the update's floats
    lea     rsi, [posb]                         ; positions: 16n bytes
    mov     rcx, rbp
    shl     rcx, 4
    mov     rdi, r15
    rep     movsb
    lea     rsi, [rowb]                         ; cache rows: 8n
    lea     rcx, [rbp * 8]
    rep     movsb
    lea     rsi, [rngb]                         ; ranges: 8n
    lea     rcx, [rbp * 8]
    rep     movsb
    mov     [rdi], ebx
    add     rdi, 4
    lea     rsi, [kpb]
    lea     rcx, [rbx * 4]
    rep     movsb
    mov     r15, rdi
    jmp     .rec
.write:
    lea     rsi, [outb]
    mov     rdx, r15
    sub     rdx, rsi
.w:
    test    rdx, rdx
    jz      .exit
    mov     eax, 1
    mov     edi, 1
    push    rdx
    push    rsi
    syscall
    pop     rsi
    pop     rdx
    test    rax, rax
    jle     .bad
    add     rsi, rax
    sub     rdx, rax
    jmp     .w
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
.bad:
    mov     eax, 60
    mov     edi, 3
    syscall

; the state zeroed, its buffers attached
reset:
    lea     rdi, [cells]
    mov     ecx, CAP * 5
    xor     eax, eax
    rep     stosd
    lea     rax, [ps]
    mov     qword [rax], CAP
    mov     qword [rax + 8], 0
    lea     rcx, [cells]
    mov     [rax + 16], rcx
    lea     rcx, [idxs]
    mov     [rax + 24], rcx
    lea     rcx, [chg]
    mov     [rax + 32], rcx
    lea     rax, [po]
    lea     rcx, [posb]
    mov     [rax], rcx
    lea     rcx, [rowb]
    mov     [rax + 8], rcx
    lea     rcx, [rngb]
    mov     [rax + 16], rcx
    lea     rcx, [kpb]
    mov     [rax + 24], rcx
    ret
