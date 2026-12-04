; ============================================================================
; own_kbd.asm - the keyboard and the line editor of own.bin after the switch (QUEUES LA93; p106/docs/own_keyboard.md),
; included by own.asm after own_layer.asm (one flat image, every reference RIP-relative).
;
; The program own.bin runs (own_layer.asm) reads its stdin as it would read a terminal: read(0, ...) waits for a line
; typed on the rig's USB keyboard, shown on the framebuffer console as it is typed, and returns it with its newline
; (a read shorter than the line gets its first part and the next reads the rest, as a terminal's line discipline
; does). The first read takes the USB controller over and finds the keyboard (own_xhci.asm); a program that never
; reads its stdin (the reply test) never touches USB. Hosted (under Linux) stdin still reads as empty: the controller
; is Linux's there.
;
; The keyboard's boot reports (8 bytes: modifiers, a reserved byte, six key codes) become keys: a key code new in a
; report is a press (US layout; Shift, Ctrl and Caps Lock; the keypad's digits), the last key pressed repeats after
; 0.5 s, 30 times a second, while it is held. The editor: a prompt "> " when the program's own output left the cursor
; at the start of a line (else the program's prompt is the prompt), the typed text in white with a block cursor,
; Left/Right/Home/End (and Ctrl-B/F/A/E), Backspace and Delete, Up/Down through the last 8 lines, Ctrl-U (the whole
; line), Ctrl-K (to its end), Ctrl-C (the line dropped), Ctrl-D on an empty line (the end of input: read returns 0),
; Tab as four spaces, Enter to hand the line over. Each finished line also goes to COM1.
;
; While read waits for a key, the cards' temperature is still read every quarter second (temp_watch), and every second
; the keyboard is checked: a keyboard that stopped answering or was unplugged makes the controller reset and the
; keyboard looked for again, the line kept.
; ============================================================================

%include "own_xhci.asm"

%define K_LEFT          0x80
%define K_RIGHT         0x81
%define K_UP            0x82
%define K_DOWN          0x83
%define K_HOME          0x84
%define K_END           0x85
%define K_DEL           0x86
%define K_LOST          0x8f                    ; not a key: the keyboard stopped answering
%define LED_MAX         1024                    ; a line's bytes, its newline included
%define LED_HIST        8                       ; lines kept for Up and Down
%define KQ_N            64                      ; keys pressed and not yet taken (a power of 2)
%define C_TYPED         7                       ; what is typed: white

; ============================================================================
; kbd_read(rsi = buffer, rdx = bytes) -> rax: the program's read(0, ...) after the switch (own_layer.asm)
; ============================================================================
kbd_read:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    test    r13, r13
    jz      .zero
    mov     eax, [rel kbd_pend_pos]
    cmp     eax, [rel kbd_pend_len]
    jb      .give
    cmp     byte [rel kbd_gone], 0
    jne     .zero
    cmp     byte [rel kbd_ready], 0
    jne     .edit
    mov     byte [rel kbd_used], 1              ; the first read: the controller and the keyboard
    call    kbd_prompt_save
    call    xh_keyboard
    test    eax, eax
    jnz     .up
    mov     byte [rel kbd_gone], 1
    COLOR   C_BAD
    PS      "keyboard: none can be used, so the program's stdin ends here"
    NL
    COLOR   C_TEXT
    call    kbd_prompt_restore
    jmp     .zero
.up:
    mov     byte [rel kbd_ready], 1
    call    kbd_prompt_restore
.edit:
    call    led_line
    test    eax, eax
    jz      .zero                               ; Ctrl-D on an empty line (or the keyboard gone)
    mov     [rel kbd_pend_len], eax
    mov     dword [rel kbd_pend_pos], 0
    inc     dword [rel kbd_lines]
    add     [rel kbd_bytes], rax
.give:
    mov     ecx, [rel kbd_pend_len]
    sub     ecx, [rel kbd_pend_pos]
    cmp     rcx, r13
    jbe     .n
    mov     rcx, r13
.n:
    mov     eax, [rel kbd_pend_pos]
    lea     rsi, [rel led_buf]
    add     rsi, rax
    mov     rdi, r12
    add     [rel kbd_pend_pos], ecx
    mov     rax, rcx
    rep     movsb
    jmp     .r
.zero:
    xor     eax, eax
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; kbd_prompt_save(): the text the program left on the cursor's line (its prompt) kept, then a new line for the
; controller's lines; kbd_prompt_restore() writes it again after them
kbd_prompt_save:
    push    rax
    push    rcx
    push    rsi
    push    rdi
    mov     dword [rel kp_n], 0
    cmp     byte [rel con_on], 0
    je      .r
    mov     ecx, [rel cx_]
    test    ecx, ecx
    jz      .r
    cmp     ecx, [rel cols]
    jbe     .k
    mov     ecx, [rel cols]
.k:
    cmp     ecx, 255
    jbe     .k2
    mov     ecx, 255
.k2:
    mov     [rel kp_n], ecx
    mov     eax, [rel cy_]
    imul    eax, [rel cols]
    lea     rsi, [rel sh_chr]
    add     rsi, rax
    lea     rdi, [rel kp_chr]
    push    rcx
    rep     movsb
    pop     rcx
    lea     rsi, [rel sh_attr]
    add     rsi, rax
    lea     rdi, [rel kp_attr]
    rep     movsb
    NL
.r:
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rax
    ret

kbd_prompt_restore:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    mov     ecx, [rel kp_n]
    xor     edx, edx
.l:
    cmp     edx, ecx
    jae     .d
    lea     rsi, [rel kp_attr]
    mov     al, [rsi + rdx]
    mov     [rel cur_color], al
    lea     rsi, [rel kp_chr]
    mov     al, [rsi + rdx]
    call    put_char
    inc     edx
    jmp     .l
.d:
    COLOR   C_TEXT
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; ============================================================================
; keys from the keyboard's reports
; ============================================================================
; kbd_report(rsi = a boot report): its new key codes pressed (own_xhci.asm calls it for each report); keeps every
; register
kbd_report:
    push    rax
    push    rcx
    push    rdx
    push    rdi
    mov     ecx, 2
.ph:
    cmp     byte [rsi + rcx], 1                 ; ErrorRollOver: too many keys at once, the report says nothing
    je      .out
    inc     ecx
    cmp     ecx, 8
    jb      .ph
    mov     al, [rsi]
    mov     [rel kbd_mods], al
    mov     ecx, 2
.k:
    movzx   eax, byte [rsi + rcx]
    cmp     eax, 4
    jb      .kn
    lea     rdi, [rel kbd_prev]
    mov     edx, 2
.pv:
    cmp     al, [rdi + rdx]
    je      .kn
    inc     edx
    cmp     edx, 8
    jb      .pv
    call    kbd_press
.kn:
    inc     ecx
    cmp     ecx, 8
    jb      .k
    mov     eax, [rel kr_code]                  ; the repeating key: still held?
    test    eax, eax
    jz      .cp
    mov     ecx, 2
.h:
    cmp     al, [rsi + rcx]
    je      .cp
    inc     ecx
    cmp     ecx, 8
    jb      .h
    mov     dword [rel kr_code], 0
.cp:
    mov     rax, [rsi]
    mov     [rel kbd_prev], rax
.out:
    pop     rdi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; kbd_press(eax = usage): Caps Lock toggled, or the key queued and made the repeating one
kbd_press:
    push    rax
    push    rcx
    cmp     eax, 0x39
    jne     .x
    xor     byte [rel kbd_caps], 1
    jmp     .r
.x:
    mov     ecx, eax
    call    kbd_xlate
    test    eax, eax
    jz      .r
    call    kq_put
    mov     [rel kr_code], ecx
    mov     ecx, 500
    call    xh_deadline
    mov     [rel kr_at], rax
.r:
    pop     rcx
    pop     rax
    ret

; kbd_tick(): the held key repeats
kbd_tick:
    push    rax
    push    rcx
    mov     ecx, [rel kr_code]
    test    ecx, ecx
    jz      .r
    call    now
    cmp     rax, [rel kr_at]
    jb      .r
    call    kbd_xlate
    test    eax, eax
    jz      .n
    call    kq_put
.n:
    mov     ecx, 33
    call    xh_deadline
    mov     [rel kr_at], rax
.r:
    pop     rcx
    pop     rax
    ret

; kbd_xlate(ecx = usage) -> eax = the key (ASCII, a control character or K_*), 0 for none; US layout
kbd_xlate:
    push    rdx
    push    rsi
    movzx   edx, byte [rel kbd_mods]
    cmp     ecx, 4
    jb      .none
    cmp     ecx, 0x1d
    ja      .nl
    lea     eax, [rcx - 4 + 'a']                ; a letter
    test    dl, 0x11
    jz      .lc
    sub     eax, 'a' - 1                        ; Ctrl: 1..26
    jmp     .r
.lc:
    xor     esi, esi
    test    dl, 0x22
    setnz   sil
    xor     sil, [rel kbd_caps]
    test    sil, 1
    jz      .r
    sub     eax, 'a' - 'A'
    jmp     .r
.nl:
    cmp     ecx, 0x38
    ja      .sp
    lea     rsi, [rel kbd_tab_n]                ; digits, Enter, Esc, Backspace, Tab, space, punctuation
    test    dl, 0x22
    jz      .t
    lea     rsi, [rel kbd_tab_s]
.t:
    movzx   eax, byte [rsi + rcx - 0x1e]
    jmp     .r
.sp:
    cmp     ecx, 0x54                           ; the keypad
    jb      .nav
    cmp     ecx, 0x63
    ja      .nus
    lea     rsi, [rel kbd_tab_kp]
    movzx   eax, byte [rsi + rcx - 0x54]
    jmp     .r
.nus:
    cmp     ecx, 0x64                           ; the key beside left Shift on other layouts
    jne     .none
    mov     eax, '\'
    test    dl, 0x22
    jz      .r
    mov     eax, '|'
    jmp     .r
.nav:
    lea     rsi, [rel kbd_tab_nav]
.nv:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .none
    cmp     eax, ecx
    je      .nvk
    add     rsi, 2
    jmp     .nv
.nvk:
    movzx   eax, byte [rsi + 1]
    jmp     .r
.none:
    xor     eax, eax
.r:
    pop     rsi
    pop     rdx
    ret

; kq_put(al): a key queued (dropped when KQ_N are waiting); kq_get() -> eax = the oldest key, or -1
kq_put:
    push    rcx
    push    rdx
    mov     ecx, [rel kq_head]
    lea     edx, [rcx + 1]
    and     edx, KQ_N - 1
    cmp     edx, [rel kq_tail]
    je      .r
    push    rdx
    lea     rdx, [rel kq_buf]
    mov     [rdx + rcx], al
    pop     rdx
    mov     [rel kq_head], edx
.r:
    pop     rdx
    pop     rcx
    ret

kq_get:
    push    rcx
    push    rdx
    mov     ecx, [rel kq_tail]
    mov     eax, -1
    cmp     ecx, [rel kq_head]
    je      .r
    lea     rdx, [rel kq_buf]
    movzx   eax, byte [rdx + rcx]
    inc     ecx
    and     ecx, KQ_N - 1
    mov     [rel kq_tail], ecx
.r:
    pop     rdx
    pop     rcx
    ret

; kbd_getkey() -> eax = the next key (K_LOST: the keyboard stopped answering); waits for it, the controller polled
kbd_getkey:
    push    rcx
    push    rdx
.l:
    call    kq_get
    cmp     eax, -1
    jne     .r
    call    xh_poll
    call    kbd_tick
    call    now
    cmp     rax, [rel kbd_chk]
    jb      .t
    mov     ecx, 1000
    call    xh_deadline
    mov     [rel kbd_chk], rax
    call    xh_kbd_alive
    test    eax, eax
    jnz     .t
    mov     eax, K_LOST
    jmp     .r
.t:
    call    temp_watch
    pause
    jmp     .l
.r:
    pop     rdx
    pop     rcx
    ret

; ============================================================================
; the line editor
; ============================================================================
; led_line() -> eax = the line's bytes in led_buf, its newline included; 0: the end of input
led_line:
    push    rbx
    push    r12
    push    r13
    mov     dword [rel led_len], 0
    mov     dword [rel led_pos], 0
    mov     dword [rel led_browse], 0
.prompt:
    call    led_begin
.key:
    call    kbd_getkey
    cmp     eax, 10
    je      .enter
    cmp     eax, 13
    je      .enter
    cmp     eax, 8
    je      .bs
    cmp     eax, 127
    je      .bs
    cmp     eax, K_DEL
    je      .del
    cmp     eax, 4
    je      .ctrl_d
    cmp     eax, K_LEFT
    je      .left
    cmp     eax, 2
    je      .left
    cmp     eax, K_RIGHT
    je      .right
    cmp     eax, 6
    je      .right
    cmp     eax, K_HOME
    je      .home
    cmp     eax, 1
    je      .home
    cmp     eax, K_END
    je      .end
    cmp     eax, 5
    je      .end
    cmp     eax, K_UP
    je      .up
    cmp     eax, 16
    je      .up
    cmp     eax, K_DOWN
    je      .down
    cmp     eax, 14
    je      .down
    cmp     eax, 21
    je      .kill
    cmp     eax, 11
    je      .killend
    cmp     eax, 3
    je      .cancel
    cmp     eax, 9
    je      .tab
    cmp     eax, K_LOST
    je      .lost
    cmp     eax, 0x20
    jb      .key
    cmp     eax, 0x7e
    ja      .key
    call    led_insert
    jmp     .key
.tab:
    mov     ebx, 4
.tb:
    mov     eax, ' '
    call    led_insert
    dec     ebx
    jnz     .tb
    jmp     .key
.bs:
    mov     ecx, [rel led_pos]
    test    ecx, ecx
    jz      .key
    dec     ecx
    mov     [rel led_pos], ecx
    call    led_cut
    mov     eax, [rel led_pos]
    call    led_redraw
    jmp     .key
.del:
    mov     ecx, [rel led_pos]
    cmp     ecx, [rel led_len]
    jae     .key
    call    led_cut
    mov     eax, [rel led_pos]
    call    led_redraw
    jmp     .key
.ctrl_d:
    cmp     dword [rel led_len], 0
    jne     .del
    lea     rsi, [rel s_led_d]
    call    led_mark
    xor     eax, eax
    jmp     .out
.left:
    cmp     dword [rel led_pos], 0
    je      .key
    call    led_cursor_off
    dec     dword [rel led_pos]
    call    led_cursor_on
    jmp     .key
.right:
    mov     eax, [rel led_pos]
    cmp     eax, [rel led_len]
    jae     .key
    call    led_cursor_off
    inc     dword [rel led_pos]
    call    led_cursor_on
    jmp     .key
.home:
    call    led_cursor_off
    mov     dword [rel led_pos], 0
    call    led_cursor_on
    jmp     .key
.end:
    call    led_cursor_off
    mov     eax, [rel led_len]
    mov     [rel led_pos], eax
    call    led_cursor_on
    jmp     .key
.kill:
    mov     dword [rel led_len], 0
    mov     dword [rel led_pos], 0
    xor     eax, eax
    call    led_redraw
    jmp     .key
.killend:
    mov     eax, [rel led_pos]
    mov     [rel led_len], eax
    call    led_redraw
    jmp     .key
.up:
    mov     eax, [rel led_browse]
    inc     eax
    mov     ecx, [rel led_hcount]
    cmp     ecx, LED_HIST
    jbe     .u1
    mov     ecx, LED_HIST
.u1:
    cmp     eax, ecx
    ja      .key
    mov     [rel led_browse], eax
    call    led_hist_load
    jmp     .key
.down:
    mov     eax, [rel led_browse]
    test    eax, eax
    jz      .key
    dec     eax
    mov     [rel led_browse], eax
    jnz     .dl
    mov     dword [rel led_len], 0
    mov     dword [rel led_pos], 0
    xor     eax, eax
    call    led_redraw
    jmp     .key
.dl:
    call    led_hist_load
    jmp     .key
.cancel:
    lea     rsi, [rel s_led_c]                  ; "^C" after the line, then a fresh one
    call    led_mark
    mov     dword [rel led_len], 0
    mov     dword [rel led_pos], 0
    mov     dword [rel led_browse], 0
    jmp     .prompt
.lost:
    call    led_cursor_off
    call    led_after
    COLOR   C_WARN
    PS      "keyboard: it stopped answering (code "
    PDECD   [rel xh_kbd_fail]
    PS      "): the USB controller is reset and the keyboard looked for again; the line is kept"
    NL
    COLOR   C_TEXT
    call    xh_restart
    test    eax, eax
    jnz     .prompt
    mov     byte [rel kbd_gone], 1
    xor     eax, eax
    jmp     .out
.enter:
    call    led_cursor_off
    call    led_ser_line
    mov     al, 10
    call    ser_char
    call    led_cap_nl
    call    led_after
    call    led_hist_add
    mov     eax, [rel led_len]
    lea     rdx, [rel led_buf]
    mov     byte [rdx + rax], 10
    inc     eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; led_begin(): the prompt (when the cursor is at the start of a line), the line's place on the screen, the line drawn
led_begin:
    push    rax
    cmp     byte [rel con_on], 0
    je      .noscreen
    mov     eax, [rel cx_]
    cmp     eax, [rel cols]
    jb      .c
    mov     dword [rel cx_], 0
    inc     dword [rel cy_]
    call    fixrow
.c:
    cmp     dword [rel cx_], 0
    jne     .noprompt
    COLOR   C_HEAD
    PS      "> "
    COLOR   C_TEXT
.noprompt:
    mov     eax, [rel cx_]
    mov     [rel led_x0], eax
    mov     eax, [rel cy_]
    mov     [rel led_y0], eax
    mov     eax, [rel cols]
    sub     eax, [rel led_x0]
    mov     [rel led_shown], eax                ; the rest of the row cleared by the first drawing
    mov     byte [rel led_cur], 0
    mov     eax, [rel led_len]
    call    led_room
    xor     eax, eax
    call    led_redraw
    pop     rax
    ret
.noscreen:
    PS      "> "
    pop     rax
    ret

; led_insert(eax = a character): put in at the cursor
led_insert:
    push    rax
    push    rcx
    push    rsi
    push    rdi
    mov     ecx, [rel led_len]
    cmp     ecx, LED_MAX - 2
    jae     .r
    push    rax
    lea     eax, [rcx + 1]
    call    led_room
    test    eax, eax
    pop     rax
    jz      .r
    lea     rsi, [rel led_buf]
    mov     ecx, [rel led_len]                  ; [pos, len) one place on, from the end
.mv:
    cmp     ecx, [rel led_pos]
    jbe     .put
    mov     dil, [rsi + rcx - 1]
    mov     [rsi + rcx], dil
    dec     ecx
    jmp     .mv
.put:
    mov     ecx, [rel led_pos]
    mov     [rsi + rcx], al
    inc     dword [rel led_len]
    inc     dword [rel led_pos]
    mov     eax, ecx
    call    led_redraw
.r:
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rax
    ret

; led_cut(): the character at the cursor taken out
led_cut:
    push    rax
    push    rcx
    push    rsi
    lea     rsi, [rel led_buf]
    mov     ecx, [rel led_pos]
.mv:
    lea     eax, [rcx + 1]
    cmp     eax, [rel led_len]
    jae     .d
    mov     al, [rsi + rcx + 1]
    mov     [rsi + rcx], al
    inc     ecx
    jmp     .mv
.d:
    dec     dword [rel led_len]
    pop     rsi
    pop     rcx
    pop     rax
    ret

; led_room(eax = cells from the line's start that must be on the screen) -> eax = 1, or 0 (no room: the line would
; not fit); the screen scrolled up a row at a time as needed
led_room:
    push    rcx
    push    rdx
    push    rbx
    mov     ebx, eax
    cmp     byte [rel con_on], 0
    je      .ok
.l:
    mov     eax, [rel led_x0]
    add     eax, ebx
    xor     edx, edx
    div     dword [rel cols]
    add     eax, [rel led_y0]
    cmp     eax, [rel rows]
    jb      .ok
    cmp     dword [rel led_y0], 0
    je      .no
    mov     ecx, [rel scroll_by]
    mov     dword [rel scroll_by], 1
    call    scroll
    mov     [rel scroll_by], ecx
    dec     dword [rel led_y0]
    mov     byte [rel led_cur], 0               ; the scroll drew every cell from the shadow: no cursor now
    jmp     .l
.ok:
    mov     eax, 1
    jmp     .r
.no:
    xor     eax, eax
.r:
    pop     rbx
    pop     rdx
    pop     rcx
    ret

; led_cell(eax = index) -> ecx = column, edx = row
led_cell:
    push    rax
    add     eax, [rel led_x0]
    xor     edx, edx
    div     dword [rel cols]
    mov     ecx, edx
    mov     edx, eax
    add     edx, [rel led_y0]
    pop     rax
    ret

; led_put(edx = index, al = character): into the shadow and on the screen
led_put:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    cmp     byte [rel con_on], 0
    je      .r
    push    rax
    mov     eax, edx
    call    led_cell
    pop     rax
    cmp     edx, [rel rows]
    jae     .r
    mov     edi, edx
    imul    edi, [rel cols]
    add     edi, ecx
    lea     rsi, [rel sh_chr]
    mov     [rsi + rdi], al
    lea     rsi, [rel sh_attr]
    mov     byte [rsi + rdi], C_TYPED
    call    draw_cell
.r:
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; led_redraw(eax = the first index that changed): the line from there, the cells it no longer covers cleared
led_redraw:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    cmp     byte [rel con_on], 0
    je      .r
    call    led_cursor_off
    mov     edx, eax
    mov     ecx, [rel led_len]
    cmp     ecx, [rel led_shown]
    jae     .e
    mov     ecx, [rel led_shown]
.e:
    lea     rsi, [rel led_buf]
.l:
    cmp     edx, ecx
    jae     .d
    mov     al, ' '
    cmp     edx, [rel led_len]
    jae     .p
    mov     al, [rsi + rdx]
.p:
    call    led_put
    inc     edx
    jmp     .l
.d:
    mov     eax, [rel led_len]
    mov     [rel led_shown], eax
    call    led_cursor_on
.r:
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; led_cursor_on(): the cell at the cursor drawn inverted; led_cursor_off(): drawn again from the shadow
led_cursor_on:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    r8
    push    r10
    push    r11
    push    r12
    push    r13
    cmp     byte [rel con_on], 0
    je      .r
    mov     eax, [rel led_pos]
    call    led_cell
    cmp     edx, [rel rows]
    jae     .r
    mov     [rel led_ccol], ecx
    mov     [rel led_crow], edx
    mov     byte [rel led_cur], 1
    mov     eax, edx
    imul    eax, [rel cols]
    add     eax, ecx
    lea     rsi, [rel sh_chr]
    movzx   r8d, byte [rsi + rax]
    mov     eax, ecx
    imul    eax, [rel cell_w]
    add     eax, [rel org_x]
    mov     r10d, eax
    mov     eax, edx
    imul    eax, [rel cell_h]
    add     eax, [rel org_y]
    mov     r11d, eax
    call    glyph_ptr
    lea     rax, [rel pal_px]
    mov     r12d, [rax]                         ; the glyph in the background's colour
    mov     r13d, [rax + C_TYPED * 4]           ; on the typed text's
    mov     ecx, [rel scale]
    lea     ebx, [rcx + rcx]
    call    blit_glyph
.r:
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r8
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

led_cursor_off:
    push    rcx
    push    rdx
    cmp     byte [rel led_cur], 0
    je      .r
    mov     byte [rel led_cur], 0
    mov     ecx, [rel led_ccol]
    mov     edx, [rel led_crow]
    call    draw_cell
.r:
    pop     rdx
    pop     rcx
    ret

; led_after(): the console's cursor at the start of the row after the line (scrolled as the console scrolls)
led_after:
    push    rax
    push    rdx
    cmp     byte [rel con_on], 0
    je      .r
    mov     eax, [rel led_x0]
    add     eax, [rel led_len]
    xor     edx, edx
    div     dword [rel cols]
    add     eax, [rel led_y0]
    inc     eax
    mov     [rel cy_], eax
    mov     dword [rel cx_], 0
    call    fixrow
.r:
    pop     rdx
    pop     rax
    ret

; led_mark(rsi = two characters): shown after the line ("^C", "^D"); the line and them to COM1; the console's cursor
; after them
led_mark:
    push    rax
    push    rdx
    call    led_cursor_off
    mov     eax, [rel led_len]
    mov     edx, eax
    add     eax, 2
    call    led_room
    mov     al, [rsi]
    call    led_put
    inc     edx
    mov     al, [rsi + 1]
    call    led_put
    call    led_ser_line
    call    ser_str
    mov     al, 10
    call    ser_char
    call    led_cap_nl
    add     dword [rel led_len], 2
    call    led_after
    sub     dword [rel led_len], 2
    pop     rdx
    pop     rax
    ret

; led_cap_nl(): the line and a newline into the layer's copy of the program's output (cap_buf), so the end screen's
; last lines show what was typed between the program's lines
led_cap_nl:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    lea     rsi, [rel led_buf]
    mov     ecx, [rel led_len]
    mov     byte [rsi + rcx], 10
    inc     ecx
    lea     rdi, [rel cap_buf]
.l:
    mov     rdx, [rel cap_len]
    cmp     rdx, CAP_SIZE
    jae     .r
    lodsb
    mov     [rdi + rdx], al
    inc     qword [rel cap_len]
    dec     ecx
    jnz     .l
.r:
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; led_ser_line(): the line to COM1 (the screen has it already)
led_ser_line:
    push    rax
    push    rcx
    push    rsi
    lea     rsi, [rel led_buf]
    mov     ecx, [rel led_len]
.l:
    test    ecx, ecx
    jz      .r
    lodsb
    call    ser_char
    dec     ecx
    jmp     .l
.r:
    pop     rsi
    pop     rcx
    pop     rax
    ret

; led_hist_add(): a finished line kept for Up and Down (the last LED_HIST)
led_hist_add:
    push    rax
    push    rcx
    push    rsi
    push    rdi
    mov     ecx, [rel led_len]
    test    ecx, ecx
    jz      .r
    mov     eax, [rel led_hcount]
    and     eax, LED_HIST - 1
    lea     rdi, [rel led_hlen]
    mov     [rdi + rax * 4], ecx
    imul    eax, eax, LED_MAX
    lea     rdi, [rel led_hist]
    add     rdi, rax
    lea     rsi, [rel led_buf]
    rep     movsb
    inc     dword [rel led_hcount]
.r:
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rax
    ret

; led_hist_load(): the line led_browse lines back in the history as the line being edited, the cursor at its end
led_hist_load:
    push    rax
    push    rcx
    push    rsi
    push    rdi
    mov     eax, [rel led_hcount]
    sub     eax, [rel led_browse]
    and     eax, LED_HIST - 1
    lea     rsi, [rel led_hlen]
    mov     ecx, [rsi + rax * 4]
    push    rax
    mov     eax, ecx
    call    led_room
    test    eax, eax
    pop     rax
    jz      .r
    mov     [rel led_len], ecx
    mov     [rel led_pos], ecx
    imul    eax, eax, LED_MAX
    lea     rsi, [rel led_hist]
    add     rsi, rax
    lea     rdi, [rel led_buf]
    rep     movsb
    xor     eax, eax
    call    led_redraw
.r:
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rax
    ret

; ============================================================================
; kbd_end_screen() -> eax = -1 when the program never read the keyboard; else its line on the end screen and the
; verdict: 0 (PASS) when it exited with 0 after reading at least one typed line, 1 (FAIL) if not
; ============================================================================
kbd_end_screen:
    mov     eax, -1
    cmp     byte [rel kbd_used], 0
    je      .r
    COLOR   C_HEAD
    PS      "keyboard (LA93): "
    COLOR   C_TEXT
    cmp     byte [rel kbd_ready], 0
    je      .nk
    mov     rax, [rel xh_kbd_dev]
    push    rbx
    mov     rbx, rax
    movzx   eax, word [rbx + XD_VIDPID]
    PHEXD   eax, 4
    PS      ":"
    movzx   eax, word [rbx + XD_VIDPID + 2]
    PHEXD   eax, 4
    PS      " on "
    call    xh_where
    pop     rbx
    PS      "; "
    jmp     .n
.nk:
    PS      "no keyboard found; "
.n:
    PDECD   [rel kbd_lines]
    PS      " lines typed ("
    PDEC    [rel kbd_bytes]
    PS      " bytes) and read from stdin; "
    PDECD   [rel xh_kbd_nrep]
    PS      " reports"
    NL
    mov     eax, 1
    cmp     dword [rel exit_code], 0
    jne     .r
    cmp     dword [rel kbd_lines], 0
    je      .r
    xor     eax, eax
.r:
    ret

; ============================================================================
; the US layout
; ============================================================================
kbd_tab_n:      db "1234567890", 10, 27, 8, 9, " -=[]\#;'`,./"            ; usages 0x1e..0x38
kbd_tab_s:      db "!@#$%^&*()", 10, 27, 8, 9, " _+{}|~:", '"', "~<>?"
kbd_tab_kp:     db "/*-+", 10, "1234567890."                              ; 0x54..0x63
s_led_c:        db "^C", 0
s_led_d:        db "^D", 0
kbd_tab_nav:    db 0x4a, K_HOME, 0x4c, K_DEL, 0x4d, K_END, 0x4f, K_RIGHT, 0x50, K_LEFT, 0x51, K_DOWN, 0x52, K_UP, 0

; ============================================================================
; the state (own.asm's .bss)
; ============================================================================
%macro KBD_BSS 0
XH_BSS
alignb 8
kbd_bytes:      resq 1
kr_at:          resq 1
kbd_chk:        resq 1
kr_code:        resd 1
kbd_pend_len:   resd 1
kbd_pend_pos:   resd 1
kbd_lines:      resd 1
kbd_verdict:    resd 1
kq_head:        resd 1
kq_tail:        resd 1
kp_n:           resd 1
led_len:        resd 1
led_pos:        resd 1
led_x0:         resd 1
led_y0:         resd 1
led_shown:      resd 1
led_browse:     resd 1
led_hcount:     resd 1
led_ccol:       resd 1
led_crow:       resd 1
led_hlen:       resd LED_HIST
kbd_prev:       resb 8
kbd_mods:       resb 1
kbd_caps:       resb 1
kbd_ready:      resb 1
kbd_gone:       resb 1
kbd_used:       resb 1
led_cur:        resb 1
kq_buf:         resb KQ_N
kp_chr:         resb 256
kp_attr:        resb 256
led_buf:        resb LED_MAX + 16
led_hist:       resb LED_MAX * LED_HIST
%endmacro
