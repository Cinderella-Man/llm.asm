; ============================================================================
; qemu_fake_reply.asm - a stand-in for the reply test in QEMU (QUEUES LA90 step 2; p106/own/qemu_test.sh): QEMU has no
; P106, so the reply test itself stops at its first card; this program makes the same kinds of system calls through
; own.bin's layer and checks each answer, then prints the reply test's summary lines (Miner Llama's 24 tokens) and
; exits 0 if every check held (1 if not), so the layer's end screen (the tokens as text, PASS) can be seen.
;   qemu_fake_reply <a file handed over whole> <a file of which rows were handed over> <offset of a row> <its bytes>
;                   <its FNV-1a 64 hash, hex>
; Build: nasm -f elf64 -o f.o qemu_fake_reply.asm && ld -static -nostdlib -o qemu_fake_reply f.o (links at 0x400000)
; ============================================================================
bits 64
default rel

section .data
fails:      dq 0
s_start:    db "fake reply: the layer's system calls, checked one by one", 10, 0
s_ok:       db "  ok   ", 0
s_bad:      db "  FAIL ", 0
s_nl:       db 10, 0
s_c1:       db "open + fstat + read of the file handed over whole: size ", 0
s_c2:       db "pread of a handed-over row: FNV-1a ", 0
s_c3:       db "pread outside the handed-over rows: -EIO", 0
s_c4:       db "mmap fixed at 0x1009400000 (16 MiB of fresh memory, as the holder's staging buffer): written, read back", 0
s_c5:       db "mmap anywhere (1 MiB): at ", 0
s_c6:       db "open of a card's BAR0 that QEMU does not have: -ENOENT", 0
s_c7:       db "readlink /proc/self/exe: ", 0
s_c8:       db "clock_gettime twice: ns apart ", 0
s_c9:       db "a system call the layer does not serve (999): -ENOSYS", 0
s_c10:      db "write to a new file (the reply's inputs): bytes ", 0
s_c11:      db "read at the end of the file: 0", 0
s_tok:      db "reply, the port's tokens:  760 1156 6587 264 2716 12654 709 421 11039 1330 4947 13 1061 369 4145 13 353 "
            db "3172 3300 264 61446 709 321 264 ", 10
            db "reply, Miner Llama's:      760 1156 6587 264 2716 12654 709 421 11039 1330 4947 13 1061 369 4145 13 353 "
            db "3172 3300 264 61446 709 321 264 ", 10
            db "reply: the first 24 tokens as Miner Llama's", 10, 0
s_tok_bad:  db "reply: the first 0 tokens as Miner Llama's (a check failed)", 10, 0
p_card:     db "/sys/bus/pci/devices/0000:03:00.0/resource0", 0
p_exe:      db "/proc/self/exe", 0
p_out:      db "/tmp/fake_reply_out.bin", 0

section .bss
argv:       resq 8
st:         resb 144
buf:        resb 65536
lnk:        resb 256
ts1:        resq 2
ts2:        resq 2
numb:       resb 32

section .text
global _start
_start:
    mov     rcx, [rsp]
    cmp     rcx, 6
    jb      .usage
    lea     rsi, [rsp + 8]
    lea     rdi, [argv]
    mov     ecx, 6
    rep     movsq
    lea     rdi, [s_start]
    call    puts
    ; 1: a file handed over whole
    mov     eax, 2
    mov     rdi, [argv + 8]
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     r12, rax
    mov     eax, 5
    mov     edi, r12d
    lea     rsi, [st]
    syscall
    mov     r13, [st + 48]
    xor     eax, eax
    mov     edi, r12d
    lea     rsi, [buf]
    mov     edx, 65536
    syscall
    mov     r14, rax
    xor     eax, eax                            ; again: at the end now unless the file is longer than the buffer
    mov     edi, r12d
    lea     rsi, [buf]
    mov     edx, 16
    syscall
    mov     r15, rax
    mov     eax, 3
    mov     edi, r12d
    syscall
    xor     edi, edi
    test    r12, r12
    js      .c1
    cmp     r13, r14                            ; the size fstat gave = the bytes read (a file under 64 KiB)
    jne     .c1
    test    r13, r13
    jz      .c1
    inc     edi
.c1:
    lea     rsi, [s_c1]
    call    check
    mov     rdi, r13
    call    putu
    call    newline
    xor     edi, edi
    test    r15, r15
    jnz     .c11
    inc     edi
.c11:
    lea     rsi, [s_c11]
    call    check
    call    newline
    ; 2, 3: a file of which rows were handed over
    mov     eax, 2
    mov     rdi, [argv + 16]
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     r12, rax
    mov     rdi, [argv + 24]
    call    atou
    mov     r13, rax                            ; the row's offset
    mov     rdi, [argv + 32]
    call    atou
    mov     r14, rax                            ; its bytes
    mov     eax, 17
    mov     edi, r12d
    lea     rsi, [buf]
    mov     rdx, r14
    mov     r10, r13
    syscall
    mov     r15, rax
    lea     rdi, [buf]
    mov     rsi, r14
    call    fnv
    mov     rbx, rax
    mov     rdi, [argv + 40]
    call    atox
    xor     edi, edi
    cmp     r15, r14
    jne     .c2
    cmp     rax, rbx
    jne     .c2
    inc     edi
.c2:
    lea     rsi, [s_c2]
    call    check
    mov     rdi, rbx
    call    putx
    call    newline
    mov     eax, 17
    mov     edi, r12d
    lea     rsi, [buf]
    mov     edx, 16
    lea     r10, [r13 + r14]                    ; just past the row (nothing handed over there)
    add     r10, 4096
    syscall
    xor     edi, edi
    cmp     rax, -5
    jne     .c3
    inc     edi
.c3:
    lea     rsi, [s_c3]
    call    check
    call    newline
    ; 4: fresh memory at a fixed place above 64 GiB
    mov     eax, 9
    mov     rdi, 0x1009400000
    mov     esi, 16 << 20
    mov     edx, 3
    mov     r10d, 0x32                          ; MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED
    mov     r8, -1
    xor     r9d, r9d
    syscall
    xor     edi, edi
    mov     rcx, 0x1009400000
    cmp     rax, rcx
    jne     .c4
    cmp     qword [rax], 0                      ; zeroed
    jne     .c4
    mov     rdx, 0x123456789abcdef0
    mov     [rax], rdx
    mov     [rax + (16 << 20) - 8], rdx
    cmp     [rax], rdx
    jne     .c4
    cmp     [rax + (16 << 20) - 8], rdx
    jne     .c4
    inc     edi
.c4:
    lea     rsi, [s_c4]
    call    check
    call    newline
    ; 5: anywhere
    mov     eax, 9
    xor     edi, edi
    mov     esi, 1 << 20
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    syscall
    mov     rbx, rax
    xor     edi, edi
    cmp     rax, -4096
    jae     .c5
    mov     qword [rax + 4096], 7
    cmp     qword [rax + 4096], 7
    jne     .c5
    inc     edi
.c5:
    lea     rsi, [s_c5]
    call    check
    mov     rdi, rbx
    call    putx
    call    newline
    ; 6: no such card
    mov     eax, 2
    lea     rdi, [p_card]
    mov     esi, 2
    xor     edx, edx
    syscall
    xor     edi, edi
    cmp     rax, -2
    jne     .c6
    inc     edi
.c6:
    lea     rsi, [s_c6]
    call    check
    call    newline
    ; 7: readlink
    mov     eax, 89
    lea     rdi, [p_exe]
    lea     rsi, [lnk]
    mov     edx, 255
    syscall
    xor     edi, edi
    test    rax, rax
    jle     .c7
    lea     rcx, [lnk]
    mov     byte [rcx + rax], 0
    inc     edi
.c7:
    lea     rsi, [s_c7]
    call    check
    lea     rdi, [lnk]
    call    puts
    call    newline
    ; 8: the clock
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts1]
    syscall
    mov     ecx, 2000000
.spin:
    pause
    dec     ecx
    jnz     .spin
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts2]
    syscall
    mov     rax, [ts2]
    sub     rax, [ts1]
    imul    rax, rax, 1000000000
    add     rax, [ts2 + 8]
    sub     rax, [ts1 + 8]
    mov     rbx, rax
    xor     edi, edi
    test    rax, rax
    jle     .c8
    inc     edi
.c8:
    lea     rsi, [s_c8]
    call    check
    mov     rdi, rbx
    call    putu
    call    newline
    ; 9: not served
    mov     eax, 999
    syscall
    xor     edi, edi
    cmp     rax, -38
    jne     .c9
    inc     edi
.c9:
    lea     rsi, [s_c9]
    call    check
    call    newline
    ; 10: a file written
    mov     eax, 2
    lea     rdi, [p_out]
    mov     esi, 0x241
    mov     edx, 0o644
    syscall
    mov     r12, rax
    mov     eax, 1
    mov     edi, r12d
    lea     rsi, [buf]
    mov     edx, 1234
    syscall
    mov     rbx, rax
    mov     eax, 3
    mov     edi, r12d
    syscall
    xor     edi, edi
    cmp     rbx, 1234
    jne     .c10
    inc     edi
.c10:
    lea     rsi, [s_c10]
    call    check
    mov     rdi, rbx
    call    putu
    call    newline
    ; the reply test's summary lines, then exit 0 when every check held
    cmp     qword [fails], 0
    jne     .bad
    lea     rdi, [s_tok]
    call    puts
    xor     edi, edi
    jmp     .exit
.bad:
    lea     rdi, [s_tok_bad]
    call    puts
    mov     edi, 1
    jmp     .exit
.usage:
    mov     edi, 2
.exit:
    mov     eax, 60
    syscall

; check(edi = 1 ok / 0 fail, rsi = text): "  ok   text" or "  FAIL text"
check:
    push    rsi
    lea     rax, [s_ok]
    lea     rcx, [s_bad]
    test    edi, edi
    cmovz   rax, rcx
    jnz     .k
    inc     qword [fails]
.k:
    mov     rdi, rax
    call    puts
    pop     rdi
    jmp     puts

newline:
    lea     rdi, [s_nl]
puts:                                           ; rdi = text
    xor     edx, edx
.l:
    cmp     byte [rdi + rdx], 0
    je      .w
    inc     edx
    jmp     .l
.w:
    mov     rsi, rdi
    mov     eax, 1
    mov     edi, 1
    syscall
    ret

putu:                                           ; rdi = value
    lea     rsi, [numb + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    jmp     puts

putx:                                           ; rdi = value, 16 hex digits
    lea     rsi, [numb]
    mov     ecx, 16
.l:
    rol     rdi, 4
    mov     eax, edi
    and     eax, 15
    cmp     eax, 10
    jb      .d
    add     eax, 'a' - '0' - 10
.d:
    add     eax, '0'
    mov     [rsi], al
    inc     rsi
    dec     ecx
    jnz     .l
    mov     byte [rsi], 0
    lea     rdi, [numb]
    jmp     puts

atou:                                           ; rdi = decimal text -> rax
    xor     eax, eax
.l:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .l
.d:
    ret

atox:                                           ; rdi = hex text -> rax
    xor     eax, eax
.l:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .d
    movzx   ecx, byte [rdi]
    or      ecx, 0x20
    sub     ecx, 'a'
    cmp     ecx, 5
    ja      .e
    add     ecx, 10
.d:
    shl     rax, 4
    or      rax, rcx
    inc     rdi
    jmp     .l
.e:
    ret

fnv:                                            ; rdi = bytes, rsi = count -> rax (FNV-1a 64)
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
.l:
    test    rsi, rsi
    jz      .d
    movzx   ecx, byte [rdi]
    xor     rax, rcx
    imul    rax, r8
    inc     rdi
    dec     rsi
    jmp     .l
.d:
    ret
