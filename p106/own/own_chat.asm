; ============================================================================
; own_chat.asm - the chat program after the switch (QUEUES LA100; p106/docs/own_program.md, "LA100: the chat"),
; included by own.asm after the network (one flat image, every reference RIP-relative).
;
; `gp10x_chat --resume <state> <first shard> --chat [--seed N] [--max-tokens N]` (LA94, LA97) runs through
; own_layer.asm as the reply test does: from its holder's state, its files from the blob, the cards through their BARs.
; What it asks of the system beyond the reply test is served here:
;   - stdin and stdout as a terminal's: ppoll on fd 0 until a whole line is there (the console seam below), then read;
;     ioctl(TCGETS) answers -ENOTTY (own_layer.asm), so the reply comes as plain text with no terminal styles;
;   - Ctrl-C: rt_sigaction and rt_sigprocmask are taken (0); between passes the program asks rt_sigpending and takes
;     the signal with rt_sigtimedwait. A console has no Ctrl-C key, so here it is: the console's connection going away
;     while the program is not waiting for a line (Ctrl-C in nc ends nc and its connection), or a line holding only
;     Ctrl-C (0x03; in nc: Ctrl-V Ctrl-C Enter). While the program waits for a line both are dropped (the chat keeps
;     waiting; a new connection carries on, as LA103's console);
;   - getrandom (a fresh seed each turn without --seed): RDRAND, else the TSC mixed;
;   - dup and dup2 (the resume's report goes to stderr): the console's descriptors copied;
;   - the first shard mapped whole (the vocabulary and the chat template are read from it): the range handed over
;     from its offset 0 (the GGUF's header) is copied into fresh memory at the mapping, the rest stays absent (its
;     token rows are read by pread from the range of token_embd handed over);
;   - the preflight (OWN_F_PREFLIGHT) stops at the program's first wait for a line: its resume is done and nothing has
;     been sent to the cards;
;   - hosted (own_load --hosted): the console can be a TCP port of the loader on 127.0.0.1 (--con-port, HCB_CON), and
;     an FK_HOST file (the n-gram table, which after the switch own_disk.asm reads from the SSD) is read through Linux
;     (HCB_PREAD).
; The console seam (cn_poll): the network console (own_net.asm, OWN_F_NET), the hosted console, else the keyboard
; (own_kbd.asm, whose read waits by itself) or none (the end of input at once).
; ============================================================================

%define HC_LINE         4096                    ; the hosted console's line, as NT_LINE
%define EAGAIN          11

; cn_poll() -> eax = 1: read(0) has a line to give at once (or the end of input), 0: not yet. One look at the console;
; a Ctrl-C line, or the console's connection going away while the program is not waiting for a line, sets cn_ctrlc.
; Every register but rax kept.
cn_poll:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     byte [rel cn_used], 1
    test    dword [r15 + PB_FLAGS], OWN_F_NET
    jz      .h
    call    netc_ready
    mov     ebx, eax
    mov     eax, [rel nt_n_intr]
    mov     edx, [rel nt_n_drop]
    jmp     .ev
.h:
    cmp     byte [rel g_hosted], 0
    je      .kbd
    mov     rax, [r15 + PB_HCB]
    cmp     qword [rax + HCB_CON], 0
    je      .kbd
    mov     ebx, 1
    mov     ecx, [rel hc_llen]
    cmp     ecx, [rel hc_lpos]
    ja      .hd
    cmp     byte [rel hc_eof], 0
    jne     .hd
    mov     edi, HCON_POLL
    lea     rsi, [rel hc_line]
    mov     edx, HC_LINE
    call    hc_call
    test    rax, rax
    jg      .hl
    xor     ebx, ebx
    cmp     rax, -1
    jne     .hn
    mov     byte [rel hc_eof], 1
    mov     ebx, 1
    COLOR   C_DIM
    PS      "console: ^D: the end of input"
    NL
    COLOR   C_TEXT
    jmp     .hd
.hn:
    cmp     rax, -2
    jne     .hd
    inc     dword [rel hc_n_intr]
    COLOR   C_DIM
    PS      "console: ^C"
    NL
    COLOR   C_TEXT
    jmp     .hd
.hl:
    mov     [rel hc_llen], eax
    mov     dword [rel hc_lpos], 0
    inc     dword [rel hc_n_lines]
    COLOR   C_HEAD                              ; on the screen as sent, and into the layer's copy of the output
    PS      "con> "
    COLOR   C_TEXT
    lea     rsi, [rel hc_line]
    mov     ecx, [rel hc_llen]
    mov     rdx, [rel cap_len]
.show:
    lodsb
    cmp     rdx, CAP_SIZE
    jae     .sh0
    lea     rdi, [rel cap_buf]
    mov     [rdi + rdx], al
    inc     rdx
.sh0:
    cmp     al, 32
    jae     .sh
    cmp     al, 10
    je      .sh
    mov     al, '?'
.sh:
    call    put_char
    dec     ecx
    jnz     .show
    mov     [rel cap_len], rdx
.hd:
    mov     edi, HCON_DROPS
    call    hc_call
    mov     edx, eax
    mov     eax, [rel hc_n_intr]
    jmp     .ev
.kbd:
    mov     eax, 1                              ; the keyboard's read waits by itself; no console: the end at once
    jmp     .r
.ev:                                            ; eax = Ctrl-C lines so far, edx = drops so far, ebx = ready
    cmp     eax, [rel cn_intr_seen]
    je      .e1
    mov     [rel cn_intr_seen], eax
    cmp     byte [rel cn_waiting], 0
    jne     .e1
    mov     byte [rel cn_ctrlc], 1
    call    cn_nl
    COLOR   C_WARN
    PS      "layer: Ctrl-C from the console (a line holding only ^C): the reply stops after this pass"
    NL
    COLOR   C_TEXT
.e1:
    cmp     edx, [rel cn_drop_seen]
    je      .e2
    mov     [rel cn_drop_seen], edx
    cmp     byte [rel cn_waiting], 0
    jne     .e2
    mov     byte [rel cn_ctrlc], 1
    call    cn_nl
    COLOR   C_WARN
    PS      "layer: the console's connection went away during a reply: taken as Ctrl-C (the reply stops after this "
    PS      "pass; connect again for the prompt)"
    NL
    COLOR   C_TEXT
.e2:
    mov     eax, ebx
.r:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; cn_nl(): a new line first when the line on the screen (hosted: the text's line) has begun (the program's reply)
cn_nl:
    cmp     byte [rel g_hosted], 0
    je      .s
    cmp     dword [rel line_len], 0
    je      .r
    jmp     .n
.s:
    cmp     dword [rel cx_], 0
    je      .r
.n:
    NL
.r:
    ret

; hc_call(edi = HCON_*, rsi, rdx) -> rax: the hosted console (the loader's HCB_CON)
hc_call:
    push    r11
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_CON]
    call    host_call
    pop     r11
    ret

; cn_idle(): a short wait between two looks at the console (hosted: the loader waits up to 2 ms for it)
cn_idle:
    cmp     byte [rel g_hosted], 0
    je      .p
    test    dword [r15 + PB_FLAGS], OWN_F_NET
    jnz     .p
    mov     rax, [r15 + PB_HCB]
    cmp     qword [rax + HCB_CON], 0
    je      .p
    push    rdi
    push    rdx
    mov     edi, HCON_WAIT
    mov     edx, 2
    call    hc_call
    pop     rdx
    pop     rdi
    ret
.p:
    pause
    ret

; cn_hread(rsi = buffer, rdx = bytes) -> rax: the hosted console's next line (at most rdx bytes of it; the rest with the
; next reads), 0 at the end of input; waits for a line
cn_hread:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    xor     eax, eax
    test    r13, r13
    jz      .r
.l:
    mov     ecx, [rel hc_llen]
    sub     ecx, [rel hc_lpos]
    jbe     .none
    cmp     rcx, r13
    jbe     .cp
    mov     rcx, r13
.cp:
    mov     eax, ecx
    mov     edx, [rel hc_lpos]
    lea     rsi, [rel hc_line]
    add     rsi, rdx
    mov     rdi, r12
    rep     movsb
    add     [rel hc_lpos], eax
    jmp     .r
.none:
    cmp     byte [rel hc_eof], 0
    je      .w
    mov     byte [rel hc_eof], 0
    xor     eax, eax
    jmp     .r
.w:
    call    cn_poll
    test    eax, eax
    jnz     .l
    call    temp_watch
    call    cn_idle
    jmp     .l
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; cn_preflight(): the preflight stops at the program's first wait for a line (its resume done, nothing sent to the
; cards); otherwise returns
cn_preflight:
    test    dword [r15 + PB_FLAGS], OWN_F_PREFLIGHT
    jz      .r
    mov     byte [rel preflight_stop], 1
    COLOR   C_OK
    PS      "layer: preflight: the program's resume is done and it waits for its first line: stopped here, nothing sent "
    PS      "to the cards"
    NL
    COLOR   C_TEXT
    xor     edi, edi
    jmp     reply_finish
.r:
    ret

; ============================================================================
; the system calls
; ============================================================================
; sys_poll(rdi = struct pollfd[], esi = count, rdx = the longest wait in TSC ticks, or -1: no limit) -> rax = how many
; have events. fd 0 on the console: POLLIN when cn_poll has a line (or the end of input); other open fds: ready as
; asked; a closed one POLLNVAL. Ctrl-C while waiting is dropped (the chat's prompt waits on).
sys_poll:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rbp
    mov     r12, rdi
    mov     r13d, esi
    mov     r14, rdx
    call    cn_preflight
    cmp     r14, -1
    je      .nd
    call    now
    add     r14, rax
.nd:
    mov     byte [rel cn_waiting], 1
    call    cn_poll
    mov     byte [rel cn_ctrlc], 0
.loop:
    xor     ebp, ebp
    xor     ebx, ebx
.f:
    cmp     ebx, r13d
    jae     .fd
    lea     rdi, [r12 + rbx * 8]
    mov     word [rdi + 6], 0
    mov     eax, [rdi]
    test    eax, eax
    js      .fn
    push    rdi
    mov     edi, eax
    call    fd_ptr
    pop     rdi
    test    rax, rax
    jnz     .open
    mov     word [rdi + 6], 0x20                ; POLLNVAL
    inc     ebp
    jmp     .fn
.open:
    cmp     dword [rax + FD_KIND], FDK_CON
    jne     .rdy
    cmp     dword [rdi], 0
    jne     .rdy
    test    word [rdi + 4], 1                   ; POLLIN asked of stdin
    jz      .fn
    call    cn_poll
    test    eax, eax
    jz      .fn
    mov     word [rdi + 6], 1
    inc     ebp
    jmp     .fn
.rdy:
    movzx   eax, word [rdi + 4]
    and     eax, 5                              ; POLLIN, POLLOUT
    jz      .fn
    mov     [rdi + 6], ax
    inc     ebp
.fn:
    inc     ebx
    jmp     .f
.fd:
    test    ebp, ebp
    jnz     .done
    cmp     r14, -1
    je      .w
    call    now
    cmp     rax, r14
    jae     .done
.w:
    call    temp_watch
    call    cn_idle
    jmp     .loop
.done:
    mov     byte [rel cn_ctrlc], 0
    mov     byte [rel cn_waiting], 0
    mov     eax, ebp
    pop     rbp
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ppoll(rdi = fds, rsi = count, rdx = struct timespec * or NULL, r10 = signal mask) -> sys_poll
sys_ppoll:
    mov     rcx, -1
    test    rdx, rdx
    jz      .go
    push    rdi
    push    rsi
    mov     r8, rdx
    mov     rax, [r8]                           ; seconds, nanoseconds -> TSC ticks
    mul     qword [rel g_tsc_hz]
    mov     r9, rax
    mov     rax, [r8 + 8]
    mul     qword [rel g_tsc_hz]
    mov     ecx, 1000000000
    div     rcx
    lea     rcx, [r9 + rax]
    pop     rsi
    pop     rdi
.go:
    mov     rdx, rcx
    jmp     sys_poll

; poll(rdi = fds, esi = count, edx = milliseconds, -1 no limit) -> sys_poll
sys_poll_ms:
    movsxd  rax, edx
    test    rax, rax
    js      .inf
    push    rdi
    push    rsi
    mul     qword [rel g_tsc_hz]
    mov     ecx, 1000
    div     rcx
    pop     rsi
    pop     rdi
    mov     rdx, rax
    jmp     sys_poll
.inf:
    mov     rdx, -1
    jmp     sys_poll

; rt_sigaction(edi = signal, rsi = new, rdx = old, r10 = size) -> 0 (Ctrl-C comes as rt_sigpending's answer)
sys_sigaction:
    test    rdx, rdx
    jz      .r
    xor     eax, eax
    mov     [rdx], rax
    mov     [rdx + 8], rax
    mov     [rdx + 16], rax
    mov     [rdx + 24], rax
.r:
    cmp     edi, 2
    jne     .z
    mov     byte [rel cn_sig_on], 1
.z:
    xor     eax, eax
    ret

; rt_sigprocmask(edi = how, rsi = set, rdx = old, r10 = size) -> 0
sys_sigprocmask:
    test    rdx, rdx
    jz      .z
    mov     qword [rdx], 0
.z:
    xor     eax, eax
    ret

; rt_sigpending(rdi = set, rsi = size) -> 0: SIGINT pending after one look at the console
sys_sigpending:
    call    cn_poll
    xor     eax, eax
    cmp     byte [rel cn_ctrlc], 0
    je      .s
    mov     eax, 2                              ; SIGINT's bit
.s:
    mov     [rdi], rax
    xor     eax, eax
    ret

; rt_sigtimedwait(rdi = set, rsi = siginfo or NULL, rdx = timeout, r10 = size) -> 2 (SIGINT taken), or -EAGAIN
sys_sigtimedwait:
    test    qword [rdi], 2
    jz      .again
    cmp     byte [rel cn_ctrlc], 0
    je      .again
    mov     byte [rel cn_ctrlc], 0
    inc     dword [rel cn_n_ctrlc]
    test    rsi, rsi
    jz      .t
    push    rdi
    mov     rdi, rsi
    mov     ecx, 128 / 8
    xor     eax, eax
    rep     stosq
    pop     rdi
    mov     dword [rsi], 2                      ; si_signo
.t:
    call    cn_nl
    COLOR   C_DIM
    PS      "layer: Ctrl-C handed to the program"
    NL
    COLOR   C_TEXT
    mov     eax, 2
    ret
.again:
    mov     rax, -EAGAIN
    ret

; getrandom(rdi = buffer, rsi = bytes, edx = flags) -> rsi: RDRAND (CPUID.1:ECX bit 30), else the TSC mixed
sys_getrandom:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    cmp     byte [rel cn_rd_known], 0
    jne     .k
    mov     byte [rel cn_rd_known], 1
    push    rcx
    push    rdx
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    bt      ecx, 30
    setc    byte [rel cn_rd_ok]
    pop     rdx
    pop     rcx
.k:
    xor     ebx, ebx
.l:
    cmp     rbx, r13
    jae     .done
    cmp     byte [rel cn_rd_ok], 0
    je      .tsc
    mov     ecx, 16
.rd:
    rdrand  rax
    jc      .got
    dec     ecx
    jnz     .rd
.tsc:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    xor     rax, [rel cn_mix]
    mov     rcx, 0x9e3779b97f4a7c15
    imul    rax, rcx
    mov     rcx, rax
    shr     rcx, 29
    xor     rax, rcx
    mov     [rel cn_mix], rax
.got:
    mov     ecx, 8
.b:
    cmp     rbx, r13
    jae     .done
    mov     [r12 + rbx], al
    shr     rax, 8
    inc     rbx
    dec     ecx
    jnz     .b
    jmp     .l
.done:
    mov     rax, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; dup(edi = fd) -> rax = a new fd for the same thing, or -errno
sys_dup:
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    mov     rsi, rax
    call    fd_new
    test    eax, eax
    js      .r
    mov     rcx, [rsi]
    mov     [rdx], rcx
    mov     rcx, [rsi + 8]
    mov     [rdx + 8], rcx
    mov     rcx, [rsi + 16]
    mov     [rdx + 16], rcx
    mov     rcx, [rsi + 24]
    mov     [rdx + 24], rcx
.r:
    ret
.ebadf:
    mov     rax, -EBADF
    ret

; dup2(edi = old, esi = new) -> rax = new, or -errno
sys_dup2:
    push    rsi
    call    fd_ptr
    pop     rsi
    test    rax, rax
    jz      .ebadf
    cmp     esi, MAXFD
    jae     .ebadf
    mov     edx, esi
    shl     edx, 5
    lea     rcx, [rel fds]
    add     rdx, rcx
    cmp     rdx, rax
    je      .same
    mov     rcx, [rax]
    mov     [rdx], rcx
    mov     rcx, [rax + 8]
    mov     [rdx + 8], rcx
    mov     rcx, [rax + 16]
    mov     [rdx + 16], rcx
    mov     rcx, [rax + 24]
    mov     [rdx + 24], rcx
.same:
    mov     eax, esi
    ret
.ebadf:
    mov     rax, -EBADF
    ret

; chat_map_head(rbx = an FK_ROWS file's record, r12 = the mapping's address, r13 = its bytes, r14 = its file offset):
; when the mapping starts at the file's start and a range from offset 0 was handed over (a GGUF's header), that range
; is copied into fresh memory there (the rest of the mapping stays absent) -> rax = 0, or -1 (no memory)
chat_map_head:
    xor     eax, eax
    test    r14, r14
    jnz     .r
    cmp     dword [rbx + FR_KIND], FK_ROWS
    jne     .r
    mov     ecx, [rbx + FR_NRANGE]
    mov     rsi, [rbx + FR_DATA]
    add     rsi, [rel blob]
.f:
    test    ecx, ecx
    jz      .r
    cmp     qword [rsi], 0
    je      .got
    add     rsi, RG_SIZE
    dec     ecx
    jmp     .f
.got:
    push    rbp
    mov     rbp, [rsi + 8]                      ; its bytes, no more than the mapping's
    cmp     rbp, r13
    jbe     .n
    mov     rbp, r13
.n:
    push    rsi
    mov     rdi, r12
    lea     rsi, [rbp + 0xfff]
    and     rsi, -0x1000
    call    map_anon
    pop     rsi
    test    rax, rax
    jnz     .fail
    mov     rsi, [rsi + 16]
    add     rsi, [rel blob]
    mov     rdi, r12
    mov     rcx, rbp
    rep     movsb
    inc     dword [rel cn_n_heads]
    COLOR   C_DIM
    PS      "layer: its first "
    PDEC    rbp
    PS      " bytes (the header handed over) copied there"
    NL
    COLOR   C_TEXT
    xor     eax, eax
    pop     rbp
    ret
.fail:
    mov     rax, -1
    pop     rbp
.r:
    ret

; host_pread(rsi = an FK_HOST file's record, rdi = buffer, rdx = bytes, rcx = offset) -> rax (hosted: HCB_PREAD)
host_pread:
    cmp     byte [rel g_hosted], 0
    je      .eio
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_PREAD]
    test    r11, r11
    jz      .eio
    xchg    rdi, rsi                            ; (file, buffer, bytes, offset)
    call    host_call
    ret
.eio:
    mov     rax, -EIO
    ret

; chat_end_screen() -> eax: -1 when no console of this file's was used, else the verdict of the program that read it
; (its exit code 0 and at least one line: PASS); the Ctrl-C count said
chat_end_screen:
    mov     eax, -1
    cmp     byte [rel cn_used], 0
    je      .r
    test    dword [r15 + PB_FLAGS], OWN_F_NET
    jnz     .net
    cmp     byte [rel g_hosted], 0
    je      .r
    mov     rax, [r15 + PB_HCB]
    cmp     qword [rax + HCB_CON], 0
    je      .r
    COLOR   C_HEAD
    PS      "the console (hosted, a TCP port of the loader; LA100): "
    COLOR   C_TEXT
    PDECD   [rel hc_n_lines]
    PS      " lines, Ctrl-C taken "
    PDECD   [rel cn_n_ctrlc]
    PS      " times, the connection went away "
    mov     edi, HCON_DROPS
    call    hc_call
    PDEC    rax
    PS      " times"
    NL
    mov     eax, 1
    cmp     dword [rel exit_code], 0
    jne     .r
    cmp     dword [rel hc_n_lines], 0
    je      .r
    xor     eax, eax
    jmp     .r
.net:
    COLOR   C_HEAD
    PS      "the chat's console (LA100): "
    COLOR   C_TEXT
    PS      "Ctrl-C taken "
    PDECD   [rel cn_n_ctrlc]
    PS      " times"
    NL
    mov     eax, -1                             ; the network's own end screen decides (netc_end_screen)
.r:
    ret

%macro CHAT_BSS 0
alignb 8
cn_mix:             resq 1
cn_intr_seen:       resd 1
cn_drop_seen:       resd 1
cn_n_ctrlc:         resd 1
cn_n_heads:         resd 1
hc_llen:            resd 1
hc_lpos:            resd 1
hc_n_intr:          resd 1
hc_n_lines:         resd 1
cn_used:            resb 1
cn_waiting:         resb 1
cn_ctrlc:           resb 1
cn_sig_on:          resb 1
cn_rd_known:        resb 1
cn_rd_ok:           resb 1
hc_eof:             resb 1
alignb 16
hc_line:            resb HC_LINE + 8
%endmacro
