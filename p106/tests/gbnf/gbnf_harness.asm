; ============================================================================
; gbnf_harness.asm - gp10x_gbnf.asm's parser on GBNF files, printed as gbnf_oracle.cpp prints the fork's parser:
; per file "ok <n rules> root <id>" and "<id>: type:value ..." per rule, or "error" ("capacity" when a table of this
; harness is full, which the fork would not refuse).
;   gbnf_harness [--init] <file>...   (--init: after gbnf_init, the start-up)
; ============================================================================
bits 64
default rel

extern gbnf_parse, gbnf_init

%define CAP_ELEMS   (4 << 20)
%define CAP_RULES   (1 << 20)
%define CAP_SYMS    (1 << 20)
%define CAP_NAMES   (16 << 20)
%define CAP_SCRATCH (1 << 20)
%define CAP_TMP     (1 << 20)
%define CAP_TEXT    (4 << 20)

section .rodata
s_ok:       db "ok ", 0
s_root:     db " root ", 0
s_error:    db "error", 10, 0
s_cap:      db "capacity", 10, 0

section .bss
alignb 16
g:          resb 144
elems:      resq CAP_ELEMS
rules:      resq CAP_RULES
syms:       resb 16 * CAP_SYMS
names:      resb CAP_NAMES
scratch:    resq CAP_SCRATCH
tmp:        resq CAP_TMP
text:       resb CAP_TEXT + 1
obuf:       resb 65536
olen:       resq 1
rootid:     resd 1
doinit:     resb 1

section .text
global _start

flush:
    mov     rdx, [olen]
    test    rdx, rdx
    jz      .r
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [obuf]
    syscall
    mov     qword [olen], 0
.r:
    ret

; al -> one byte out
out_ch:
    mov     rcx, [olen]
    lea     rdx, [obuf]
    mov     [rdx + rcx], al
    inc     rcx
    mov     [olen], rcx
    cmp     rcx, 65000
    jb      .r
    push    rax
    call    flush
    pop     rax
.r:
    ret

; rdi -> a NUL-terminated string out
out_str:
    mov     al, [rdi]
    test    al, al
    jz      .r
    push    rdi
    call    out_ch
    pop     rdi
    inc     rdi
    jmp     out_str
.r:
    ret

; rax -> its decimal digits out
out_u64:
    sub     rsp, 32
    lea     r8, [rsp + 32]
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .d
.o:
    lea     rax, [rsp + 32]
    cmp     r8, rax
    jae     .e
    mov     al, [r8]
    push    r8
    call    out_ch
    pop     r8
    inc     r8
    jmp     .o
.e:
    add     rsp, 32
    ret

_start:
    lea     rbx, [g]
    lea     rax, [elems]
    mov     [rbx + 0], rax
    mov     qword [rbx + 8], CAP_ELEMS
    lea     rax, [rules]
    mov     [rbx + 24], rax
    mov     qword [rbx + 32], CAP_RULES
    lea     rax, [syms]
    mov     [rbx + 48], rax
    mov     qword [rbx + 56], CAP_SYMS
    lea     rax, [names]
    mov     [rbx + 72], rax
    mov     qword [rbx + 80], CAP_NAMES
    lea     rax, [scratch]
    mov     [rbx + 96], rax
    mov     qword [rbx + 104], CAP_SCRATCH
    lea     rax, [tmp]
    mov     [rbx + 112], rax
    mov     qword [rbx + 120], CAP_TMP
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    and     rsp, -16
    mov     r14d, 1
    mov     byte [doinit], 0
    cmp     r12, 2
    jb      .file
    mov     rax, [r13 + 8]
    cmp     dword [rax], '--in'
    jne     .file
    cmp     word [rax + 4], 'it'
    jne     .file
    mov     byte [doinit], 1
    inc     r14
.file:
    cmp     r14, r12
    jae     .end
    mov     eax, 2                              ; open(path, O_RDONLY)
    mov     rdi, [r13 + r14 * 8]
    xor     esi, esi
    syscall
    test    eax, eax
    js      .bad
    mov     ebp, eax
    xor     r15d, r15d
.rd:
    xor     eax, eax
    mov     edi, ebp
    lea     rsi, [text]
    add     rsi, r15
    mov     edx, CAP_TEXT
    sub     rdx, r15
    jz      .rdd
    syscall
    test    rax, rax
    jle     .rdd
    add     r15, rax
    jmp     .rd
.rdd:
    lea     rax, [text]
    mov     byte [rax + r15], 0
    mov     eax, 3
    mov     edi, ebp
    syscall
    lea     rdi, [text]
    lea     rsi, [g]
    call    gbnf_parse
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    cmp     qword [g + 40], 0
    je      .err
    cmp     byte [doinit], 0
    je      .print
    mov     eax, [g + 128]
    mov     [rootid], eax
    lea     rdi, [g]
    call    gbnf_init
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    mov     eax, [rootid]
    mov     [g + 128], eax
.print:
    lea     rdi, [s_ok]
    call    out_str
    mov     rax, [g + 40]
    call    out_u64
    lea     rdi, [s_root]
    call    out_str
    mov     eax, [g + 128]
    cmp     eax, -1
    jne     .rootn
    mov     al, '-'
    call    out_ch
    mov     eax, 1
.rootn:
    call    out_u64
    mov     al, 10
    call    out_ch
    xor     ebx, ebx                            ; rule
.rule:
    cmp     rbx, [g + 40]
    jae     .next
    mov     rax, rbx
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     rdx, [g + 24]
    mov     eax, [rdx + rbx * 8]
    mov     ecx, [rdx + rbx * 8 + 4]
    mov     rdx, [g + 0]
    lea     rbp, [rdx + rax * 8]
    mov     r15d, ecx
.el:
    test    r15d, r15d
    jz      .eol
    mov     al, ' '
    call    out_ch
    mov     eax, [rbp]
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     eax, [rbp + 4]
    call    out_u64
    add     rbp, 8
    dec     r15d
    jmp     .el
.eol:
    mov     al, 10
    call    out_ch
    inc     rbx
    jmp     .rule
.cap:
    lea     rdi, [s_cap]
    call    out_str
    jmp     .next
.bad:
.err:
%ifdef DEBUG
    push    rax
    mov     al, '#'
    call    out_ch
    pop     rax
    call    out_u64
    mov     al, '@'
    call    out_ch
    mov     rax, [g + 136]
    lea     rdx, [text]
    sub     rax, rdx
    call    out_u64
%endif
    lea     rdi, [s_error]
    call    out_str
.next:
    inc     r14
    jmp     .file
.end:
    call    flush
    mov     eax, 60
    xor     edi, edi
    syscall
