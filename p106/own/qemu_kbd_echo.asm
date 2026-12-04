; ============================================================================
; qemu_kbd_echo.asm - the keyboard's test program (QUEUES LA93; p106/docs/own_keyboard.md): run by own.bin's layer
; after the switch (or in QEMU) as the reply test is, it reads lines from its stdin, which after the switch is the
; keyboard's line editor, and prints each back with its length and how many reads it took (7 bytes a read, so a line
; comes in several parts as from a terminal). Its own prompt "you> " before every other line, none before the rest
; (the editor's "> " then). It ends at the end of input (Ctrl-D on an empty line), at a line "quit", or after
; <lines> lines, and exits 0.
;   qemu_kbd_echo <lines: 0 = no limit>
; Build: nasm -f elf64 -o e.o qemu_kbd_echo.asm && ld -static -nostdlib -o qemu_kbd_echo e.o (links at 0x400000)
; ============================================================================
bits 64
default rel

%define CHUNK 7

section .data
s_intro:    db "echo test (LA93): every line typed on the keyboard comes back from this program's stdin; Ctrl-D ends", 10
s_intro_n   equ $ - s_intro
s_prompt:   db "you> "
s_prompt_n  equ $ - s_prompt
s_echo:     db "echo: "
s_echo_n    equ $ - s_echo
s_open:     db " ("
s_open_n    equ $ - s_open
s_bytes:    db " bytes, "
s_bytes_n   equ $ - s_bytes
s_reads:    db " reads)", 10
s_reads_n   equ $ - s_reads
s_eof:      db "echo test: the end of input", 10
s_eof_n     equ $ - s_eof
s_end:      db "echo test: "
s_end_n     equ $ - s_end
s_end2:     db " lines read from stdin", 10
s_end2_n    equ $ - s_end2

section .bss
line:       resb 8192
num:        resb 32
nlines:     resq 1
nmax:       resq 1
pad:        resb 8192                           ; so the image has a page of .bss past its data (the loader's check)

section .text
global _start
_start:
    xor     ebx, ebx
    cmp     qword [rsp], 2
    jb      .noarg
    mov     rsi, [rsp + 16]                     ; argv[1]
.dig:
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .noarg
    imul    rbx, rbx, 10
    add     rbx, rax
    inc     rsi
    jmp     .dig
.noarg:
    mov     [nmax], rbx
    lea     rsi, [s_intro]
    mov     edx, s_intro_n
    call    out
.line:
    test    qword [nlines], 1
    jnz     .np
    lea     rsi, [s_prompt]
    mov     edx, s_prompt_n
    call    out
.np:
    xor     r12d, r12d                          ; bytes so far
    xor     r13d, r13d                          ; reads
.rd:
    cmp     r12, 8192 - CHUNK
    jae     .got
    xor     eax, eax                            ; read(0, line + r12, CHUNK)
    xor     edi, edi
    lea     rsi, [line]
    add     rsi, r12
    mov     edx, CHUNK
    syscall
    inc     r13
    test    rax, rax
    jle     .eof
    add     r12, rax
    lea     rsi, [line]
    cmp     byte [rsi + r12 - 1], 10
    jne     .rd
    dec     r12                                 ; without its newline
.got:
    lea     rsi, [s_echo]
    mov     edx, s_echo_n
    call    out
    lea     rsi, [line]
    mov     rdx, r12
    call    out
    lea     rsi, [s_open]
    mov     edx, s_open_n
    call    out
    mov     rax, r12
    call    outnum
    lea     rsi, [s_bytes]
    mov     edx, s_bytes_n
    call    out
    mov     rax, r13
    call    outnum
    lea     rsi, [s_reads]
    mov     edx, s_reads_n
    call    out
    inc     qword [nlines]
    cmp     r12, 4
    jne     .lim
    cmp     dword [line], 'quit'
    je      .done
.lim:
    mov     rax, [nmax]
    test    rax, rax
    jz      .line
    cmp     [nlines], rax
    jb      .line
    jmp     .done
.eof:
    lea     rsi, [s_eof]
    mov     edx, s_eof_n
    call    out
.done:
    lea     rsi, [s_end]
    mov     edx, s_end_n
    call    out
    mov     rax, [nlines]
    call    outnum
    lea     rsi, [s_end2]
    mov     edx, s_end2_n
    call    out
    mov     eax, 60
    xor     edi, edi
    syscall
    hlt

; out(rsi = text, rdx = bytes): write(1, ...)
out:
    test    rdx, rdx
    jz      .r
    mov     eax, 1
    mov     edi, 1
    syscall
.r:
    ret

; outnum(rax): in decimal
outnum:
    lea     rsi, [num + 31]
    mov     ecx, 10
    xor     r8d, r8d
.l:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    inc     r8
    test    rax, rax
    jnz     .l
    mov     rdx, r8
    jmp     out
