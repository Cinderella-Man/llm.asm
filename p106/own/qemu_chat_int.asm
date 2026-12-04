; ============================================================================
; qemu_chat_int.asm - a stand-in for the chat's terminal calls (QUEUES LA100; p106/docs/own_program.md, "LA100: the
; chat"), run by own.bin's layer as the chat is (QEMU has no card): at the start the calls the chat makes once
; (rt_sigaction and rt_sigprocmask for SIGINT, ioctl TCGETS on stdout, getrandom twice, dup and dup2 as the resume does),
; each said; then a prompt "> " and, per line read as conv_getline reads it (ppoll on fd 0, then read), a "reply" of
; up to <words> words, one each 0.2 s (clock_gettime), with rt_sigpending asked between words as the chat asks between
; passes: a SIGINT pending is taken with rt_sigtimedwait and the reply stops ("^C after N words"). "/quit" ends it
; (exit 0).
;   qemu_chat_int [<words>]                     (default 40)
; Build: nasm -f elf64 -o i.o qemu_chat_int.asm && ld -static -nostdlib -o qemu_chat_int i.o (links at 0x400000)
; ============================================================================
bits 64
default rel

section .data
align 8
sa_int:     dq on_int, 0x04000000, restorer, 0
set_int:    dq 2
set_none:   dq 0
ts_zero:    dq 0, 0
s_start:    db "chat calls (LA100): rt_sigaction ", 0
s_mask:     db ", rt_sigprocmask ", 0
s_tty:      db ", TCGETS ", 0
s_rand:     db ", getrandom ", 0
s_dup:      db ", dup ", 0
s_dup2:     db ", dup2 ", 0
s_close:    db ", close ", 0
s_diff:     db " (two draws differ: ", 0
s_par:      db ")", 0
s_prompt:   db 10, "> ", 0
s_word:     db "w", 0
s_sp:       db " ", 0
s_nl:       db 10, 0
s_int:      db 10, "^C after ", 0
s_words:    db " words", 10, 0
s_done:     db "reply done: ", 0
s_eof:      db "the end of input", 10, 0
s_bye:      db "chat calls: ", 0
s_bye2:     db " lines, ", 0
s_bye3:     db " stopped by Ctrl-C", 10, 0
c_quit:     db "/quit"

section .bss
alignb 8
num:        resb 32
termios:    resb 64
rnd:        resq 2
ts:         resq 2
pend:       resq 1
sigint:     resq 1
nwords:     resq 1
nlines:     resq 1
nint:       resq 1
line:       resb 8192
pad:        resb 8192

section .text
global _start
_start:
    mov     qword [nwords], 40
    cmp     qword [rsp], 2
    jb      .go
    mov     rsi, [rsp + 16]
    xor     ebx, ebx
.dig:
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .dd
    imul    rbx, rbx, 10
    add     rbx, rax
    inc     rsi
    jmp     .dig
.dd:
    mov     [nwords], rbx
.go:
    lea     rsi, [s_start]
    call    puts
    mov     eax, 13                             ; rt_sigaction(SIGINT, handler, NULL, 8)
    mov     edi, 2
    lea     rsi, [sa_int]
    xor     edx, edx
    mov     r10d, 8
    syscall
    call    putd
    lea     rsi, [s_mask]
    call    puts
    mov     eax, 14                             ; rt_sigprocmask(SIG_BLOCK, SIGINT, NULL, 8)
    xor     edi, edi
    lea     rsi, [set_int]
    xor     edx, edx
    mov     r10d, 8
    syscall
    call    putd
    lea     rsi, [s_tty]
    call    puts
    mov     eax, 16                             ; ioctl(1, TCGETS)
    mov     edi, 1
    mov     esi, 0x5401
    lea     rdx, [termios]
    syscall
    call    putd
    lea     rsi, [s_rand]
    call    puts
    mov     eax, 318                            ; getrandom(8 bytes) twice
    lea     rdi, [rnd]
    mov     esi, 8
    xor     edx, edx
    syscall
    push    rax
    mov     eax, 318
    lea     rdi, [rnd + 8]
    mov     esi, 8
    xor     edx, edx
    syscall
    pop     rax
    call    putd
    lea     rsi, [s_diff]
    call    puts
    mov     rax, [rnd]
    cmp     rax, [rnd + 8]
    setne   al
    movzx   eax, al
    call    putd
    lea     rsi, [s_par]
    call    puts
    mov     eax, 32                             ; dup(1); dup2(2, 1); dup2(saved, 1); close(saved), as the resume
    mov     edi, 1
    syscall
    mov     r12, rax
    lea     rsi, [s_dup]
    call    puts
    mov     rax, r12
    call    putd
    mov     eax, 33
    mov     edi, 2
    mov     esi, 1
    syscall
    mov     r13, rax
    mov     eax, 33
    mov     edi, r12d
    mov     esi, 1
    syscall
    mov     eax, 3
    mov     edi, r12d
    syscall
    mov     r14, rax
    lea     rsi, [s_dup2]
    call    puts
    mov     rax, r13
    call    putd
    lea     rsi, [s_close]
    call    puts
    mov     rax, r14
    call    putd
    lea     rsi, [s_nl]
    call    puts
.prompt:
    lea     rsi, [s_prompt]
    call    puts
.poll:
    sub     rsp, 16                             ; ppoll(fd 0, POLLIN, NULL, Ctrl-C let through, 8)
    mov     dword [rsp], 0
    mov     dword [rsp + 4], 1
    mov     eax, 271
    mov     rdi, rsp
    mov     esi, 1
    xor     edx, edx
    lea     r10, [set_none]
    mov     r8d, 8
    syscall
    add     rsp, 16
    cmp     rax, -4
    je      .poll
    xor     eax, eax                            ; read(0, line)
    xor     edi, edi
    lea     rsi, [line]
    mov     edx, 8191
    syscall
    test    rax, rax
    jle     .eof
    mov     rbx, rax
    inc     qword [nlines]
    cmp     rbx, 6
    jb      .reply
    mov     eax, [c_quit]
    cmp     eax, [line]
    jne     .reply
    mov     al, [c_quit + 4]
    cmp     al, [line + 4]
    je      .quit
.reply:
    xor     r12d, r12d                          ; words so far
.w:
    cmp     r12, [nwords]
    jae     .rdone
    lea     rsi, [s_word]
    call    puts
    mov     rax, r12
    call    putd
    lea     rsi, [s_sp]
    call    puts
    inc     r12
    call    wait200
    mov     eax, 127                            ; rt_sigpending(set, 8), as conv_interrupted
    lea     rdi, [pend]
    mov     esi, 8
    syscall
    test    qword [pend], 2
    jz      .w
    mov     eax, 128                            ; rt_sigtimedwait(SIGINT, NULL, 0 s, 8)
    lea     rdi, [set_int]
    xor     esi, esi
    lea     rdx, [ts_zero]
    mov     r10d, 8
    syscall
    cmp     rax, 2
    jne     .w
    inc     qword [nint]
    lea     rsi, [s_int]
    call    puts
    mov     rax, r12
    call    putd
    lea     rsi, [s_words]
    call    puts
    jmp     .prompt
.rdone:
    lea     rsi, [s_nl]
    call    puts
    lea     rsi, [s_done]
    call    puts
    mov     rax, r12
    call    putd
    lea     rsi, [s_words]
    call    puts
    jmp     .prompt
.eof:
    lea     rsi, [s_eof]
    call    puts
.quit:
    lea     rsi, [s_bye]
    call    puts
    mov     rax, [nlines]
    call    putd
    lea     rsi, [s_bye2]
    call    puts
    mov     rax, [nint]
    call    putd
    lea     rsi, [s_bye3]
    call    puts
    xor     edi, edi
    mov     eax, 231
    syscall

on_int:
    mov     qword [sigint], 1
    ret
restorer:
    mov     eax, 15
    syscall

; wait200(): 0.2 s by clock_gettime(CLOCK_MONOTONIC)
wait200:
    push    r12
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    r12, rax, 1000
    mov     rax, [ts + 8]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    add     r12, rax
    add     r12, 200
.l:
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    rcx, rax, 1000
    mov     rax, [ts + 8]
    push    rcx
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    pop     rcx
    add     rax, rcx
    cmp     rax, r12
    jb      .l
    pop     r12
    ret

; puts(rsi = NUL-terminated) to stdout
puts:
    push    rax
    push    rdi
    push    rdx
    push    rcx
    push    r11
    mov     rdx, rsi
.n:
    cmp     byte [rdx], 0
    je      .w
    inc     rdx
    jmp     .n
.w:
    sub     rdx, rsi
    mov     eax, 1
    mov     edi, 1
    syscall
    pop     r11
    pop     rcx
    pop     rdx
    pop     rdi
    pop     rax
    ret

; putd(rax = signed value) to stdout
putd:
    push    rbx
    push    rsi
    lea     rsi, [num + 31]
    mov     byte [rsi], 0
    mov     rbx, rax
    test    rax, rax
    jns     .p
    neg     rax
.p:
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    test    rbx, rbx
    jns     .o
    dec     rsi
    mov     byte [rsi], '-'
.o:
    call    puts
    pop     rsi
    pop     rbx
    ret
