; spec_harness.asm - spec_test.py's records through gp10x_spec.asm, answered in spec_oracle.cpp's format. No libc.
bits 64
default rel
extern gp10x_mt_seed, gp10x_mt_next, gp10x_draft_sample, gp10x_reject_verify
global _start

%define RV_N        0
%define RV_STOP     4
%define RV_DRAFT    8
%define RV_ROWS     16
%define RV_Q        24
%define RV_EOG      32
%define RV_NEOG     40
%define RV_MT       48
%define RV_OUT      56
%define RV_NOUT     64
%define RV_DRAWS    68
%define RV_SIZE     72
%define RW_CAND     0
%define RW_N        8
%define RW_ID       12
%define RW_MASK     16
%define RW_SCREEN   24
%define RW_SIZE     32
%define QR_CAND     0
%define QR_N        8
%define QR_SIZE     16

section .bss
alignb 64
mt:     resb 2504
rv:     resb RV_SIZE
rows:   resb RW_SIZE * 1024
qs:     resb QR_SIZE * 1024
toks:   resd 1024
td:     resb 12 * 65536
inb:    resb 64 << 20
outb:   resb 64 << 20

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
    lea     rbx, [inb]                  ; cursor
    lea     r13, [inb]
    add     r13, r12                    ; end
    lea     r14, [outb]                 ; output cursor
.rec:
    cmp     rbx, r13
    jae     .flush
    mov     eax, [rbx]
    cmp     eax, 1
    je      .draft
    cmp     eax, 2
    je      .verify
    mov     edi, 2
    jmp     .exit

.draft:
    mov     r15d, [rbx + 4]             ; n
    ; the generator: seed, then skip outputs
    lea     rdi, [mt]
    mov     esi, [rbx + 16]
    call    gp10x_mt_seed
    mov     ebp, [rbx + 20]
.skip1:
    test    ebp, ebp
    jz      .copy
    lea     rdi, [mt]
    call    gp10x_mt_next
    dec     ebp
    jmp     .skip1
.copy:                                  ; (id, logit) -> (id, logit, 0)
    lea     rsi, [rbx + 24]
    lea     rdi, [td]
    xor     ecx, ecx
.cp:
    cmp     ecx, r15d
    jae     .call1
    mov     eax, [rsi + rcx * 8]
    mov     [rdi], eax
    mov     eax, [rsi + rcx * 8 + 4]
    mov     [rdi + 4], eax
    mov     dword [rdi + 8], 0
    add     rdi, 12
    inc     ecx
    jmp     .cp
.call1:
    lea     rdi, [td]
    mov     esi, r15d
    mov     edx, [rbx + 8]
    movss   xmm0, [rbx + 12]
    lea     rcx, [mt]
    call    gp10x_draft_sample
    mov     [r14], eax
    mov     [r14 + 4], edx
    add     r14, 8
    lea     rsi, [td]
    imul    ecx, edx, 12
    mov     rdi, r14
    rep     movsb
    mov     r14, rdi
    lea     rdi, [mt]
    call    gp10x_mt_next
    mov     [r14], eax
    add     r14, 4
    lea     rbx, [rbx + 24 + r15 * 8]
    jmp     .rec

.verify:
    lea     rbp, [rv]
    mov     r15d, [rbx + 4]             ; n
    mov     [rbp + RV_N], r15d
    mov     eax, [rbx + 8]
    mov     [rbp + RV_STOP], eax
    lea     rdi, [mt]
    mov     esi, [rbx + 12]
    call    gp10x_mt_seed
    mov     r12d, [rbx + 16]
.skip2:
    test    r12d, r12d
    jz      .hdr
    lea     rdi, [mt]
    call    gp10x_mt_next
    dec     r12d
    jmp     .skip2
.hdr:
    lea     rax, [mt]
    mov     [rbp + RV_MT], rax
    mov     eax, [rbx + 20]
    mov     [rbp + RV_NEOG], eax
    lea     rcx, [rbx + 24]
    mov     [rbp + RV_EOG], rcx
    lea     rbx, [rcx + rax * 4]
    mov     [rbp + RV_DRAFT], rbx
    lea     rbx, [rbx + r15 * 4]
    lea     rax, [rows]
    mov     [rbp + RV_ROWS], rax
    lea     rax, [qs]
    mov     [rbp + RV_Q], rax
    lea     rax, [toks]
    mov     [rbp + RV_OUT], rax
    ; the rows
    xor     r12d, r12d
.row:
    cmp     r12d, r15d
    ja      .qrows
    imul    rdi, r12, RW_SIZE
    lea     rax, [rows]
    add     rdi, rax
    mov     ecx, [rbx]                  ; ncand
    mov     [rdi + RW_N], ecx
    mov     eax, [rbx + 4]
    mov     [rdi + RW_ID], eax
    mov     eax, [rbx + 12]
    mov     [rdi + RW_SCREEN], eax
    mov     edx, [rbx + 8]              ; has_mask
    lea     rax, [rbx + 16]
    mov     [rdi + RW_CAND], rax
    imul    rax, rcx, 12
    lea     rbx, [rbx + 16 + rax]
    mov     qword [rdi + RW_MASK], 0
    test    edx, edx
    jz      .row_next
    mov     [rdi + RW_MASK], rbx
    add     ecx, 3
    and     ecx, ~3
    add     rbx, rcx
.row_next:
    inc     r12d
    jmp     .row
.qrows:
    xor     r12d, r12d
.q:
    cmp     r12d, r15d
    jae     .call2
    imul    rdi, r12, QR_SIZE
    lea     rax, [qs]
    add     rdi, rax
    mov     ecx, [rbx]
    mov     [rdi + QR_N], ecx
    lea     rax, [rbx + 4]
    mov     [rdi + QR_CAND], rax
    imul    rax, rcx, 12
    lea     rbx, [rbx + 4 + rax]
    inc     r12d
    jmp     .q
.call2:
    lea     rdi, [rv]
    call    gp10x_reject_verify
    mov     [r14], eax
    add     r14, 4
    lea     rsi, [toks]
    mov     ecx, eax
    shl     ecx, 2
    mov     rdi, r14
    rep     movsb
    mov     r14, rdi
    mov     eax, [rv + RV_DRAWS]
    mov     [r14], eax
    lea     rdi, [mt]
    call    gp10x_mt_next
    mov     [r14 + 4], eax
    add     r14, 8
    jmp     .rec

.flush:
    lea     rsi, [outb]
    mov     rdx, r14
    sub     rdx, rsi
.wr:
    test    rdx, rdx
    jz      .ok
    mov     eax, 1
    mov     edi, 1
    push    rsi
    push    rdx
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .err
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.ok:
    xor     edi, edi
    jmp     .exit
.err:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
