; ============================================================================
; gp10x_chat_conv.asm - gp10x_chat's conversation (LA97): the chat typed in a terminal, one message after another,
; each turn's prompt the whole conversation rendered with Flash-Next's chat template exactly as Miner Llama's server
; renders the multi-turn request a chat client sends (the replies sent back with their reasoning, as the agent check
; sends them), and the server's decision of which of the tokens already on the cards it keeps.
;
; The prompt of a conversation (Flash-Next's template, the server's inputs: no system message, no tools, thinking on,
; reasoning effort unset, preserve_thinking unset, which keeps every earlier reply's reasoning):
;   <|im_start|>system\n + the xhigh reasoning instructions + <|im_end|>\n
;   per user message:  <|im_start|>user\n + trim(message) + <|im_end|>\n
;   per reply:         <|im_start|>assistant\n<think>\n + trim(reasoning) + \n</think>\n\n + trim(content) + <|im_end|>\n
;   then               <|im_start|>assistant\n<think>\n
; trim is the template's (C isspace at both ends). A reply's reasoning and content are the server's split of its text
; (render_prompt --parse): the reasoning the text before its first </think> or its first <tool_call>, whichever comes
; first (all of it when it has neither), the content the text after the </think>, or from the <tool_call> on; the
; parser's own white-space trimming is inside the template's trim. The template refuses a
; conversation whose user messages are all tool responses ("No user query found in messages."), and the server's JSON
; parser a message that is not UTF-8 (both through chat_render's checks).
;
; The cache decision (Miner Llama v5's server, tools/server/server-context.cpp and server-slot-sched.cpp, with the v5
; preset's LLAMA_SERVER_TEXT_REUSE=1, -np 1, --cache-ram 0 and the reference's --ctx-checkpoints 0):
;   1. text reuse (server_reuse_cached_ids): after the first id where the cached ids and the prompt's differ, the
;      longest stretch over which both spell the same bytes (pieces with special tokens on), cut at the last byte
;      offset where a token ends in both: the prompt's ids up to there replaced by the cached ones;
;   2. n_past = the ids the cache and the prompt share from the start;
;   3. the memory is hybrid (a recurrent state holds only its last position): with n_past > 0 the cache is kept only
;      when its recurrent state's position (the cache's last) is below the first position to evaluate, i.e. the whole
;      cache is a prefix of the prompt with new tokens after it; else (no checkpoint to go back to) n_past = 0 and the
;      whole prompt is processed again from position 0;
;   4. at least one token is evaluated (n_past = the prompt's length moves back by one; unreachable after 3).
; After a reply the cards hold the prompt and every drawn token but the last (the server never feeds the token that
; stopped the reply), which conv_set_cache records.
;
;   conv_init() -> rax = 0, or -1: the system part taken from chat_render (the vocabulary must be open)
;   conv_reset(): the conversation emptied (the cache is the cards' and stays)
;   conv_user(rsi = message, rdx = bytes) -> rax = 0, -1 not UTF-8, -2 over 131,072 bytes, -4 the conversation full
;   conv_assistant(rsi = the reply's text, rdx = bytes) -> rax = 0, or -4: added, split as the server's parser
;   conv_drop(): the last message removed
;   conv_render(rdi = out, rcx = capacity) -> rax = the prompt's bytes, -2 too long, -3 no user query
;   conv_reuse(rdi = cached ids, rsi = count, rdx = the prompt's ids (in place; room for count more), rcx = count)
;       -> rax = n_past (the cached ids kept: the prompt is fed from there), rdx = the prompt's count after text reuse
;   conv_prepare() -> rax = the prompt's ids (in conv_ids, text reuse applied), rdx = n_past; rax < 0: an error
;       (-2 too long, -3 no user query, -5 more tokens than the cache holds)
;   conv_set_cache(rdi = ids, rsi = count): the ids on the cards
;   conv_turn(rsi = a typed line, rdx = bytes) -> rax = 0 a turn (conv_prepare done: rdx = n_past, rcx = ids),
;       1 quit (/quit, /exit), 2 /reset done, 3 an empty line, < 0 refused (said on stderr, the message dropped)
;   conv_turn_done(rdi = the ids on the cards, rsi = count, edx = 1: the reply (conv_reply) kept as the turn's
;       answer, 0: the turn's message dropped)
;   conv_getline(edi = fd) -> rax = the line's bytes (at conv_line, without its newline), -1 the end of the input,
;       -2 Ctrl-C while waiting, -3 a line over 131,072 bytes (skipped)
;   conv_sig_init(): Ctrl-C (SIGINT) caught and held: blocked except while conv_getline waits for input
;   conv_interrupted() -> eax = 1 when a Ctrl-C came since the last call (taken), else 0
;   conv_reply_begin(), conv_show(rsi = a drawn token's text, rdx = bytes), conv_reply_end(): the reply's text kept in
;       conv_reply and written to stdout as it comes; on a terminal the reasoning dimmed and the answer after a blank
;       line (its leading white space skipped), else the text as the server streams it
; No libc.
; ============================================================================
bits 64
default rel

%define CV_ARENA    (2 << 20)                   ; the conversation's texts
%define CV_TURNS    8192
%define CV_RCAP     (1 << 20)                   ; a rendered conversation's bytes at most
%define CV_SEQ      131072                      ; the cache's tokens at most (the cards' cells)
%define CV_TCAP     (2 << 20)                   ; text reuse's piece texts (past them: no reuse)
%define CV_LINE     131072                      ; a typed line's bytes at most (a message's)
%define CV_RBUF     65536
%define CV_REPLY    (1 << 20)                   ; a reply's text
%define T_ROLE      0                           ; a message: 1 user, 2 reply
%define T_AOFF      8                           ; the message, or the reply's text (its reasoning first)
%define T_ALEN      16                          ; the message's bytes, or the reasoning's
%define T_BOFF      24                          ; the reply's content
%define T_BLEN      32
%define T_TOOL      40                          ; 1: a user message that is a tool response alone
%define T_SIZE      48

extern chat_render, chat_tokenize, chat_piece_sp, chat_out, chat_str, chat_u64

global conv_init, conv_reset, conv_user, conv_assistant, conv_drop, conv_render, conv_reuse, conv_prepare
global conv_set_cache, conv_turn, conv_turn_done, conv_getline, conv_sig_init, conv_interrupted
global conv_reply_begin, conv_show, conv_reply_end
global conv_ids, conv_cache, conv_ncache, conv_nturn, conv_reply, conv_rlen, conv_line, conv_tty

section .rodata
k_sysh:     db '<|im_start|>system', 10
k_sysh_len  equ $ - k_sysh
k_user:     db '<|im_start|>user', 10
k_user_len  equ $ - k_user
k_end:      db '<|im_end|>', 10
k_end_len   equ $ - k_end
k_asst:     db '<|im_start|>assistant', 10, '<think>', 10
k_asst_len  equ $ - k_asst
k_mid:      db 10, '</think>', 10, 10
k_mid_len   equ $ - k_mid
k_close:    db '</think>'
k_close_len equ $ - k_close
k_tcall:    db '<tool_call>'
k_tcall_len equ $ - k_tcall
k_x:        db 'x'
c_quit:     db '/quit'
c_exit:     db '/exit'
c_reset:    db '/reset'
e_dim:      db 27, '[2m'
e_off:      db 27, '[0m'
e_nl:       db 10
s_utf8:     db 'gp10x_chat: the message is not UTF-8 (Miner Llama', 39, 's server refuses such a request); not sent', 10, 0
s_long:     db 'gp10x_chat: the message is longer than 131,072 bytes; not sent', 10, 0
s_noquery:  db 'gp10x_chat: the template refuses a conversation whose user messages are all tool responses ("No user query found in messages."); not sent', 10, 0
s_full:     db 'gp10x_chat: the conversation', 39, 's text is full (2 MiB); /reset to start again', 10, 0
s_rlong:    db 'gp10x_chat: the conversation renders to more than 1 MiB of text; /reset to start again', 10, 0
s_seq:      db 'gp10x_chat: the conversation is more tokens than the cache holds (131,072); /reset to start again', 10, 0

section .data
align 8
sa_int:     dq cv_on_int, 0x04000000, cv_restorer, 0   ; SIGINT: handler, SA_RESTORER (no SA_RESTART), mask 0
set_int:    dq 2                                        ; SIGINT's bit
set_none:   dq 0
ts_zero:    dq 0, 0

section .bss
alignb 8
cv_nsys:        resq 1
conv_nturn:     resq 1
cv_used:        resq 1
conv_ncache:    resq 1
conv_rlen:      resq 1
cv_sigint:      resq 1
cv_sig_on:      resq 1
conv_tty:       resq 1
cv_lh:          resq 1                          ; conv_getline: bytes held, the input ended, a long line skipped
cv_leof:        resq 1
cv_lskip:       resq 1
cv_dpos:        resq 1                          ; conv_show: bytes of the reply written, in the answer, it started
cv_dans:        resq 1
cv_dstart:      resq 1
cv_rfull:       resq 1
cv_pend:        resq 1                          ; rt_sigpending's set
cv_termios:     resb 64
cv_sys:         resb 4096
cv_turn:        resb CV_TURNS * T_SIZE
alignb 16
cv_arena:       resb CV_ARENA
alignb 16
cv_rend:        resb CV_RCAP + 64
alignb 16
conv_ids:       resd CV_RCAP + 16 + CV_SEQ
alignb 16
conv_cache:     resd CV_SEQ + 16
alignb 16
cv_tmp:         resd CV_SEQ + 16
alignb 16
cv_tc:          resb CV_TCAP + 65536
alignb 16
cv_tp:          resb CV_TCAP + 65536
alignb 16
cv_ec:          resd CV_SEQ + 16
alignb 16
cv_ep:          resd CV_SEQ + 16
alignb 16
conv_line:      resb CV_LINE + 64
alignb 16
cv_lb:          resb CV_LINE + CV_RBUF + 64
alignb 16
conv_reply:     resb CV_REPLY + 64

section .text

; cv_space(al) -> ZF set when al is C isspace (space, \t \n \v \f \r)
cv_space:
    cmp     al, ' '
    je      .r
    cmp     al, 9
    jb      .no
    cmp     al, 13
    ja      .no
    cmp     al, al
.r: ret
.no:
    push    rax
    or      eax, -1                             ; ZF clear
    pop     rax
    ret

; cv_trim(rsi = bytes, rcx = length) -> rsi, rcx without C isspace at both ends
cv_trim:
.l: test    rcx, rcx
    jz      .d
    mov     al, [rsi]
    call    cv_space
    jne     .r
    inc     rsi
    dec     rcx
    jmp     .l
.r: mov     al, [rsi + rcx - 1]
    call    cv_space
    jne     .d
    dec     rcx
    jnz     .r
.d: ret

; cv_find(rsi = bytes, rcx = length, rdi = needle, rdx = its length) -> rax = the first offset, or -1
cv_find:
    xor     eax, eax
.n: mov     r10, rcx
    sub     r10, rax
    cmp     r10, rdx
    jb      .no
    xor     r11d, r11d
.c: cmp     r11, rdx
    jae     .yes
    lea     r8, [rax + r11]
    mov     r9b, [rsi + r8]
    cmp     r9b, [rdi + r11]
    jne     .next
    inc     r11
    jmp     .c
.next:
    inc     rax
    jmp     .n
.yes:
    ret
.no:
    mov     rax, -1
    ret

conv_init:
    push    rbx
    lea     rsi, [k_x]
    mov     edx, 1
    lea     rdi, [cv_rend]
    mov     ecx, 65536
    call    chat_render
    test    rax, rax
    js      .bad
    lea     rbx, [rax - (k_user_len + 1 + k_end_len + k_asst_len)]
    cmp     rbx, k_sysh_len + k_end_len
    jb      .bad
    cmp     rbx, 4096
    ja      .bad
    lea     rsi, [cv_rend]                      ; "<|im_start|>system\n" ... "<|im_end|>\n", then "<|im_start|>user\n"
    lea     rdi, [k_sysh]
    mov     ecx, k_sysh_len
    repe    cmpsb
    jne     .bad
    lea     rsi, [cv_rend + rbx - k_end_len]
    lea     rdi, [k_end]
    mov     ecx, k_end_len
    repe    cmpsb
    jne     .bad
    lea     rsi, [cv_rend + rbx]
    lea     rdi, [k_user]
    mov     ecx, k_user_len
    repe    cmpsb
    jne     .bad
    lea     rsi, [cv_rend]
    lea     rdi, [cv_sys]
    mov     rcx, rbx
    rep     movsb
    mov     [cv_nsys], rbx
    xor     eax, eax
    pop     rbx
    ret
.bad:
    mov     rax, -1
    pop     rbx
    ret

conv_reset:
    mov     qword [conv_nturn], 0
    mov     qword [cv_used], 0
    ret

; cv_newturn(rdx = the arena bytes it needs) -> rax = the turn's record, rdi = its arena place; or rax = 0: full
cv_newturn:
    mov     rax, [conv_nturn]
    cmp     rax, CV_TURNS
    jae     .full
    mov     rcx, [cv_used]
    lea     r8, [rcx + rdx]
    cmp     r8, CV_ARENA
    ja      .full
    imul    rax, rax, T_SIZE
    lea     r8, [cv_turn]
    add     rax, r8
    lea     rdi, [cv_arena]
    add     rdi, rcx
    ret
.full:
    xor     eax, eax
    ret

conv_user:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    lea     rdi, [cv_rend]                      ; chat_render's checks: UTF-8, the size, a tool response alone
    mov     ecx, CV_RCAP
    call    chat_render
    xor     ebx, ebx
    cmp     rax, -3
    jne     .chk
    mov     ebx, 1
    jmp     .add
.chk:
    test    rax, rax
    js      .ret                                ; -1 not UTF-8, -2 too long
.add:
    mov     rdx, r13
    call    cv_newturn
    test    rax, rax
    jz      .full
    mov     qword [rax + T_ROLE], 1
    mov     rcx, [cv_used]
    mov     [rax + T_AOFF], rcx
    mov     [rax + T_ALEN], r13
    mov     qword [rax + T_BOFF], 0
    mov     qword [rax + T_BLEN], 0
    mov     [rax + T_TOOL], rbx
    mov     rsi, r12
    mov     rcx, r13
    rep     movsb
    add     [cv_used], r13
    inc     qword [conv_nturn]
    xor     eax, eax
    jmp     .ret
.full:
    mov     rax, -4
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

conv_assistant:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdx
    mov     rcx, rdx
    lea     rdi, [k_close]
    mov     edx, k_close_len
    call    cv_find
    mov     rbx, rax                            ; the first </think>, or -1
    mov     rsi, r12
    mov     rcx, r13
    lea     rdi, [k_tcall]
    mov     edx, k_tcall_len
    call    cv_find                             ; the first <tool_call>, or -1
    mov     r14, rbx                            ; the reasoning's end
    mov     r15d, k_close_len                   ; the bytes after it the content skips
    test    rax, rax
    js      .split
    cmp     rbx, rax
    jb      .split                              ; (-1 is above any offset: </think> absent)
    mov     r14, rax                            ; <tool_call> first: the content starts with it
    xor     r15d, r15d
.split:
    mov     rdx, r13
    call    cv_newturn
    test    rax, rax
    jz      .full
    mov     qword [rax + T_ROLE], 2
    mov     rcx, [cv_used]
    mov     [rax + T_AOFF], rcx
    mov     qword [rax + T_TOOL], 0
    test    r14, r14
    js      .all
    mov     [rax + T_ALEN], r14                 ; the reasoning before it, the content after it
    lea     r8, [rcx + r14]
    add     r8, r15
    mov     [rax + T_BOFF], r8
    mov     r8, r13
    sub     r8, r14
    sub     r8, r15
    mov     [rax + T_BLEN], r8
    jmp     .copy
.all:
    mov     [rax + T_ALEN], r13                 ; neither: all reasoning
    mov     qword [rax + T_BOFF], 0
    mov     qword [rax + T_BLEN], 0
.copy:
    mov     rsi, r12
    mov     rcx, r13
    rep     movsb
    add     [cv_used], r13
    inc     qword [conv_nturn]
    xor     eax, eax
    jmp     .ret
.full:
    mov     rax, -4
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

conv_drop:
    mov     rax, [conv_nturn]
    test    rax, rax
    jz      .ret
    dec     rax
    mov     [conv_nturn], rax
    imul    rax, rax, T_SIZE
    lea     rcx, [cv_turn]
    mov     rax, [rcx + rax + T_AOFF]
    mov     [cv_used], rax
.ret:
    ret

; cv_put(rsi = bytes, rcx = length): appended at r12 if it fits before r13, else r14 = 1 (r12..r14: conv_render's)
cv_put:
    lea     rax, [r12 + rcx]
    cmp     rax, r13
    ja      .over
    mov     rdi, r12
    rep     movsb
    mov     r12, rdi
    ret
.over:
    mov     r14d, 1
    ret

conv_render:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     rbp, rdi
    mov     r12, rdi
    lea     r13, [rdi + rcx]
    xor     r14d, r14d
    xor     ebx, ebx                            ; a user query: the template's last_query_index exists
    lea     r15, [cv_turn]
    mov     rcx, [conv_nturn]
.q: test    rcx, rcx
    jz      .q_done
    cmp     qword [r15 + T_ROLE], 1
    jne     .q_next
    cmp     qword [r15 + T_TOOL], 0
    jne     .q_next
    mov     ebx, 1
.q_next:
    add     r15, T_SIZE
    dec     rcx
    jmp     .q
.q_done:
    test    ebx, ebx
    jz      .noquery
    lea     rsi, [cv_sys]
    mov     rcx, [cv_nsys]
    call    cv_put
    lea     r15, [cv_turn]
    xor     ebx, ebx
.t: cmp     rbx, [conv_nturn]
    jae     .gen
    cmp     qword [r15 + T_ROLE], 1
    jne     .asst
    lea     rsi, [k_user]
    mov     ecx, k_user_len
    call    cv_put
    lea     rsi, [cv_arena]
    add     rsi, [r15 + T_AOFF]
    mov     rcx, [r15 + T_ALEN]
    call    cv_trim
    call    cv_put
    jmp     .end
.asst:
    lea     rsi, [k_asst]
    mov     ecx, k_asst_len
    call    cv_put
    lea     rsi, [cv_arena]
    add     rsi, [r15 + T_AOFF]
    mov     rcx, [r15 + T_ALEN]
    call    cv_trim
    call    cv_put
    lea     rsi, [k_mid]
    mov     ecx, k_mid_len
    call    cv_put
    lea     rsi, [cv_arena]
    add     rsi, [r15 + T_BOFF]
    mov     rcx, [r15 + T_BLEN]
    call    cv_trim
    call    cv_put
.end:
    lea     rsi, [k_end]
    mov     ecx, k_end_len
    call    cv_put
    add     r15, T_SIZE
    inc     rbx
    jmp     .t
.gen:
    lea     rsi, [k_asst]
    mov     ecx, k_asst_len
    call    cv_put
    test    r14d, r14d
    jnz     .long
    mov     rax, r12
    sub     rax, rbp
    jmp     .ret
.long:
    mov     rax, -2
    jmp     .ret
.noquery:
    mov     rax, -3
.ret:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cv_text(rdi = ids, rsi = count, rdx = out, rcx = offsets out, r8 = stop once the text reaches this many bytes)
;   -> rax = the text's bytes, rdx = ids taken; the pieces (special tokens on) appended, offsets[i] = the text's
;   length after id i; rax = -1 when the text would pass CV_TCAP
cv_text:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     rbp, r8
    xor     r15d, r15d                          ; ids taken
    xor     eax, eax
    push    rax                                 ; [rsp]: the text's bytes
.l: cmp     r15, r12
    jae     .done
    mov     rax, [rsp]
    cmp     rax, rbp
    jae     .done
    mov     edi, [rbx + r15 * 4]
    call    chat_piece_sp
    mov     rax, [rsp]
    lea     rcx, [rax + rdx]
    cmp     rcx, CV_TCAP
    ja      .over
    lea     rdi, [r13 + rax]
    mov     rcx, rdx
    rep     movsb
    add     rax, rdx
    mov     [rsp], rax
    mov     [r14 + r15 * 4], eax
    inc     r15
    jmp     .l
.done:
    pop     rax
    mov     rdx, r15
    jmp     .ret
.over:
    pop     rax
    mov     rax, -1
.ret:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cv_common(rdi = a, rsi = its count, rdx = b, rcx = its count) -> rax = the ids they share from the start
cv_common:
    xor     eax, eax
.l: cmp     rax, rsi
    jae     .d
    cmp     rax, rcx
    jae     .d
    mov     r8d, [rdi + rax * 4]
    cmp     r8d, [rdx + rax * 4]
    jne     .d
    inc     rax
    jmp     .l
.d: ret

conv_reuse:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 56
    mov     rbx, rdi                            ; the cache
    mov     r12, rsi
    mov     r13, rdx                            ; the prompt
    mov     r14, rcx
    ; 1. text reuse
    call    cv_common
    mov     r15, rax                            ; n: the first id that differs
    cmp     r15, r12
    jae     .rule
    cmp     r15, r14
    jae     .rule
    lea     rdi, [rbx + r15 * 4]                ; the cache's text after n
    mov     rsi, r12
    sub     rsi, r15
    lea     rdx, [cv_tc]
    lea     rcx, [cv_ec]
    mov     r8, -1
    call    cv_text
    test    rax, rax
    js      .rule                               ; (past the port's 2 MiB of text: no reuse)
    mov     [rsp], rax                          ; tc's bytes
    mov     [rsp + 8], rdx                      ; its ids (all of the cache's after n)
    lea     rdi, [r13 + r15 * 4]                ; the prompt's text after n, as far as the cache's reaches
    mov     rsi, r14
    sub     rsi, r15
    lea     rdx, [cv_tp]
    lea     rcx, [cv_ep]
    mov     r8, [rsp]
    call    cv_text
    test    rax, rax
    js      .rule
    mov     [rsp + 16], rax                     ; tp's bytes
    mov     [rsp + 24], rdx                     ; its ids
    xor     eax, eax                            ; n_same: the bytes both spell
    mov     rcx, [rsp]
    cmp     rcx, [rsp + 16]
    jbe     .ns
    mov     rcx, [rsp + 16]
.ns:
    lea     rsi, [cv_tc]
    lea     rdi, [cv_tp]
.nsl:
    cmp     rax, rcx
    jae     .ns_done
    mov     dl, [rsi + rax]
    cmp     dl, [rdi + rax]
    jne     .ns_done
    inc     rax
    jmp     .nsl
.ns_done:
    mov     rbp, rax                            ; n_same
    xor     r8d, r8d                            ; ic
    xor     r9d, r9d                            ; ip
    xor     r10d, r10d                          ; kc
    xor     r11d, r11d                          ; kp
    lea     rsi, [cv_ec]
    lea     rdi, [cv_ep]
.al:
    cmp     r8, [rsp + 8]
    jae     .al_done
    cmp     r9, [rsp + 24]
    jae     .al_done
    mov     eax, [rsi + r8 * 4]                 ; ec[ic]
    mov     edx, [rdi + r9 * 4]                 ; ep[ip]
    mov     ecx, eax
    cmp     ecx, edx
    jbe     .min
    mov     ecx, edx
.min:
    cmp     rcx, rbp
    ja      .al_done
    cmp     eax, edx
    jne     .ne
    inc     r8
    inc     r9
    mov     r10, r8
    mov     r11, r9
    jmp     .al
.ne:
    jb      .ic
    inc     r9
    jmp     .al
.ic:
    inc     r8
    jmp     .al
.al_done:
    test    r10, r10
    jz      .rule
    ; prompt = prompt[:n] + cache[n:n+kc] + prompt[n+kp:]
    mov     [rsp + 32], r10
    mov     [rsp + 40], r11
    lea     rsi, [r13 + r15 * 4]                ; the prompt's tail after n + kp, aside
    lea     rsi, [rsi + r11 * 4]
    lea     rdi, [cv_tmp]
    mov     rcx, r14
    sub     rcx, r15
    sub     rcx, r11
    mov     [rsp + 48], rcx
    rep     movsd
    lea     rsi, [rbx + r15 * 4]                ; the cached ids
    lea     rdi, [r13 + r15 * 4]
    mov     rcx, [rsp + 32]
    rep     movsd
    lea     rsi, [cv_tmp]                       ; then the tail
    mov     rcx, [rsp + 48]
    rep     movsd
    add     r14, [rsp + 32]
    sub     r14, [rsp + 40]
.rule:
    ; 2. the ids shared; 3. the hybrid memory's rule
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    cv_common
    test    rax, rax
    jz      .done
    mov     rcx, rax                            ; pos_eval = n_past - (new tokens ? 0 : 1)
    cmp     rax, r14
    jb      .eval
    dec     rcx
.eval:
    lea     rdx, [r12 - 1]                      ; pos_min: the recurrent state's position, the cache's last
    cmp     rdx, rcx
    jl      .kept
    xor     eax, eax                            ; no checkpoint below it: the whole prompt again
    jmp     .done
.kept:
    cmp     rax, r14                            ; 4. at least one token evaluated
    jne     .done
    dec     rax
.done:
    mov     rdx, r14
    add     rsp, 56
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

conv_prepare:
    push    rbx
    lea     rdi, [cv_rend]
    mov     ecx, CV_RCAP
    call    conv_render
    test    rax, rax
    js      .ret
    lea     rsi, [cv_rend]
    mov     rdx, rax
    lea     rdi, [conv_ids]
    call    chat_tokenize
    cmp     rax, CV_SEQ
    ja      .seq
    lea     rdi, [conv_cache]
    mov     rsi, [conv_ncache]
    lea     rdx, [conv_ids]
    mov     rcx, rax
    call    conv_reuse
    xchg    rax, rdx                            ; rax = the prompt's ids, rdx = n_past
    cmp     rax, CV_SEQ
    jbe     .ret
.seq:
    mov     rax, -5
.ret:
    pop     rbx
    ret

conv_set_cache:
    cmp     rsi, CV_SEQ
    jbe     .ok
    mov     esi, CV_SEQ
.ok:
    mov     [conv_ncache], rsi
    mov     rcx, rsi
    mov     rsi, rdi
    lea     rdi, [conv_cache]
    rep     movsd
    ret

; cv_is(rsi = trimmed line, rcx = length, rdi = command, rdx = its length) -> ZF set when equal
cv_is:
    cmp     rcx, rdx
    jne     .r
    push    rsi
    push    rcx
    repe    cmpsb
    pop     rcx
    pop     rsi
.r: ret

conv_turn:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     rcx, rdx
    call    cv_trim
    test    rcx, rcx
    jz      .empty
    lea     rdi, [c_quit]
    mov     edx, 5
    call    cv_is
    je      .quit
    lea     rdi, [c_exit]
    mov     edx, 5
    call    cv_is
    je      .quit
    lea     rdi, [c_reset]
    mov     edx, 6
    call    cv_is
    je      .reset
    mov     rsi, r12
    mov     rdx, r13
    call    conv_user
    test    rax, rax
    js      .user_bad
    call    conv_prepare
    test    rax, rax
    js      .prep_bad
    mov     rcx, rax                            ; the prompt's ids
    xor     eax, eax                            ; rdx = n_past
    jmp     .ret
.user_bad:                                      ; -1 not UTF-8, -2 over 131,072 bytes, -4 the text full
    mov     rbx, rax
    lea     rsi, [s_utf8]
    cmp     rax, -1
    je      .say
    lea     rsi, [s_long]
    cmp     rax, -2
    je      .say
    lea     rsi, [s_full]
    jmp     .say
.prep_bad:                                      ; -2 the rendering over 1 MiB, -3 no user query, -5 the cache
    mov     rbx, rax
    call    conv_drop
    lea     rsi, [s_rlong]
    cmp     rbx, -2
    je      .say
    lea     rsi, [s_noquery]
    cmp     rbx, -3
    je      .say
    lea     rsi, [s_seq]
.say:
    mov     edi, 2
    call    chat_str
    mov     rax, rbx
    jmp     .ret
.empty:
    mov     eax, 3
    jmp     .ret
.quit:
    mov     eax, 1
    jmp     .ret
.reset:
    call    conv_reset
    mov     eax, 2
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

conv_turn_done:
    push    rbx
    mov     ebx, edx
    call    conv_set_cache
    test    ebx, ebx
    jz      .drop
    lea     rsi, [conv_reply]
    mov     rdx, [conv_rlen]
    call    conv_assistant
    test    rax, rax
    jz      .ret
    mov     edi, 2                              ; (the text arena full: the reply is not in the conversation)
    lea     rsi, [s_full]
    call    chat_str
    jmp     .ret
.drop:
    call    conv_drop
.ret:
    pop     rbx
    ret

; ---- the terminal
conv_getline:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                             ; ppoll's pollfd
    mov     r12d, edi
.scan:
    mov     rcx, [cv_lh]
    lea     rdi, [cv_lb]
    xor     ebx, ebx
.s: cmp     rbx, rcx
    jae     .none
    cmp     byte [rdi + rbx], 10
    je      .found
    inc     rbx
    jmp     .s
.found:                                         ; a line of rbx bytes, then its newline
    cmp     qword [cv_lskip], 0
    jne     .skipped
    cmp     rbx, CV_LINE
    ja      .skipped
    lea     rsi, [cv_lb]
    lea     rdi, [conv_line]
    mov     rcx, rbx
    rep     movsb
    lea     rdx, [rbx + 1]
    call    .consume
    mov     rax, rbx
    jmp     .ret
.skipped:
    mov     qword [cv_lskip], 0
    lea     rdx, [rbx + 1]
    call    .consume
    mov     rax, -3
    jmp     .ret
.none:
    cmp     qword [cv_lskip], 0
    jne     .drop
    cmp     rcx, CV_LINE
    jb      .more
    mov     qword [cv_lskip], 1
.drop:
    mov     qword [cv_lh], 0
.more:
    cmp     qword [cv_leof], 0
    je      .read
    cmp     qword [cv_lskip], 0                 ; the input ended
    jne     .end_long
    mov     rbx, [cv_lh]
    test    rbx, rbx
    jz      .eof
    lea     rsi, [cv_lb]                        ; a last line with no newline
    lea     rdi, [conv_line]
    mov     rcx, rbx
    rep     movsb
    mov     qword [cv_lh], 0
    mov     rax, rbx
    jmp     .ret
.end_long:
    mov     qword [cv_lskip], 0
    mov     rax, -3
    jmp     .ret
.eof:
    mov     rax, -1
    jmp     .ret
.read:
    mov     [rsp], r12d                         ; pollfd: fd, POLLIN
    mov     dword [rsp + 4], 1
    mov     eax, 271                            ; ppoll(fds, 1, NULL, Ctrl-C let through while waiting, 8)
    mov     rdi, rsp
    mov     esi, 1
    xor     edx, edx
    xor     r10d, r10d
    cmp     qword [cv_sig_on], 0
    je      .poll
    lea     r10, [set_none]
.poll:
    mov     r8d, 8
    syscall
    cmp     rax, -4                             ; EINTR
    jne     .rd
    cmp     qword [cv_sigint], 0
    je      .read
    mov     qword [cv_sigint], 0                ; Ctrl-C at the prompt: the line so far dropped
    mov     qword [cv_lh], 0
    mov     qword [cv_lskip], 0
    mov     rax, -2
    jmp     .ret
.rd:
    xor     eax, eax                            ; read(fd, after what is held, the chunk)
    mov     edi, r12d
    lea     rsi, [cv_lb]
    add     rsi, [cv_lh]
    mov     edx, CV_RBUF
    syscall
    cmp     rax, -4
    je      .read
    test    rax, rax
    jg      .got
    mov     qword [cv_leof], 1                  ; the end, or an error: the end
    jmp     .scan
.got:
    add     [cv_lh], rax
    jmp     .scan
.ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.consume:                                       ; the first rdx bytes held taken away
    mov     rcx, [cv_lh]
    sub     rcx, rdx
    mov     [cv_lh], rcx
    lea     rdi, [cv_lb]
    lea     rsi, [cv_lb + rdx]
    rep     movsb
    ret

cv_on_int:
    mov     qword [cv_sigint], 1
    ret
cv_restorer:
    mov     eax, 15                             ; rt_sigreturn
    syscall

conv_sig_init:
    mov     eax, 13                             ; rt_sigaction(SIGINT, the handler, NULL, 8)
    mov     edi, 2
    lea     rsi, [sa_int]
    xor     edx, edx
    mov     r10d, 8
    syscall
    mov     eax, 14                             ; rt_sigprocmask(SIG_BLOCK, SIGINT, NULL, 8)
    xor     edi, edi
    lea     rsi, [set_int]
    xor     edx, edx
    mov     r10d, 8
    syscall
    mov     qword [cv_sig_on], 1
    mov     qword [cv_sigint], 0
    mov     eax, 16                             ; ioctl(1, TCGETS): stdout a terminal?
    mov     edi, 1
    mov     esi, 0x5401
    lea     rdx, [cv_termios]
    syscall
    xor     ecx, ecx
    test    rax, rax
    sete    cl
    mov     [conv_tty], rcx
    ret

conv_interrupted:
    xor     eax, eax
    xchg    rax, [cv_sigint]
    test    rax, rax
    jnz     .yes
    cmp     qword [cv_sig_on], 0
    je      .no
    mov     eax, 127                            ; rt_sigpending(set, 8)
    lea     rdi, [cv_pend]
    mov     esi, 8
    syscall
    test    qword [cv_pend], 2
    jz      .no
    mov     eax, 128                            ; rt_sigtimedwait(SIGINT, NULL, 0 s, 8): taken
    lea     rdi, [set_int]
    xor     esi, esi
    lea     rdx, [ts_zero]
    mov     r10d, 8
    syscall
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---- the reply's text
conv_reply_begin:
    xor     eax, eax
    mov     [conv_rlen], rax
    mov     [cv_dpos], rax
    mov     [cv_dans], rax
    mov     [cv_dstart], rax
    mov     [cv_rfull], rax
    cmp     qword [conv_tty], 0
    je      .ret
    mov     edi, 1
    lea     rsi, [e_dim]
    mov     edx, 4
    call    chat_out
.ret:
    ret

; cv_w(rsi = start offset in the reply, rdx = end offset): written to stdout
cv_w:
    sub     rdx, rsi
    jbe     .ret
    lea     rax, [conv_reply]
    add     rsi, rax
    mov     edi, 1
    jmp     chat_out
.ret:
    ret

conv_show:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     rax, [conv_rlen]                    ; kept for the conversation
    lea     rcx, [rax + rdx]
    cmp     rcx, CV_REPLY
    jbe     .keep
    mov     qword [cv_rfull], 1
    jmp     .shown
.keep:
    lea     rdi, [conv_reply]
    add     rdi, rax
    mov     rcx, rdx
    rep     movsb
    add     [conv_rlen], r13
.shown:
    cmp     qword [conv_tty], 0
    jne     .tty
    mov     edi, 1                              ; not a terminal: the text as the server streams it
    mov     rsi, r12
    mov     rdx, r13
    call    chat_out
    jmp     .ret
.tty:
    cmp     qword [cv_dans], 0
    jne     .answer
    lea     rsi, [conv_reply]                   ; the reasoning: up to its </think>
    add     rsi, [cv_dpos]
    mov     rcx, [conv_rlen]
    sub     rcx, [cv_dpos]
    lea     rdi, [k_close]
    mov     edx, k_close_len
    call    cv_find
    test    rax, rax
    js      .hold
    mov     rbx, rax
    mov     rsi, [cv_dpos]
    lea     rdx, [rsi + rbx]
    call    cv_w
    mov     edi, 1
    lea     rsi, [e_off]
    mov     edx, 4
    call    chat_out
    mov     edi, 1
    lea     rsi, [e_nl]
    mov     edx, 1
    call    chat_out
    mov     rax, [cv_dpos]
    lea     rax, [rax + rbx + k_close_len]
    mov     [cv_dpos], rax
    mov     qword [cv_dans], 1
    jmp     .answer
.hold:                                          ; written but for an end that may begin a </think>
    mov     rbx, [conv_rlen]
    sub     rbx, [cv_dpos]
    cmp     rbx, k_close_len - 1
    jbe     .hk
    mov     ebx, k_close_len - 1
.hk:
    test    rbx, rbx
    jz      .hw
    mov     rsi, [conv_rlen]
    sub     rsi, rbx
    lea     rax, [conv_reply]
    add     rsi, rax
    lea     rdi, [k_close]
    mov     rcx, rbx
    push    rsi
    repe    cmpsb
    pop     rsi
    je      .hw
    dec     rbx
    jmp     .hk
.hw:
    mov     rsi, [cv_dpos]
    mov     rdx, [conv_rlen]
    sub     rdx, rbx
    mov     [cv_dpos], rdx
    call    cv_w
    jmp     .ret
.answer:
    cmp     qword [cv_dstart], 0
    jne     .aw
.as:
    mov     rax, [cv_dpos]
    cmp     rax, [conv_rlen]
    jae     .ret
    lea     rcx, [conv_reply]
    mov     al, [rcx + rax]
    call    cv_space
    jne     .astart
    inc     qword [cv_dpos]
    jmp     .as
.astart:
    mov     qword [cv_dstart], 1
.aw:
    mov     rsi, [cv_dpos]
    mov     rdx, [conv_rlen]
    mov     [cv_dpos], rdx
    call    cv_w
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

conv_reply_end:
    cmp     qword [conv_tty], 0
    je      .nl
    cmp     qword [cv_dans], 0
    jne     .nl
    mov     rsi, [cv_dpos]                      ; the reasoning's held end, then the style back
    mov     rdx, [conv_rlen]
    mov     [cv_dpos], rdx
    call    cv_w
    mov     edi, 1
    lea     rsi, [e_off]
    mov     edx, 4
    call    chat_out
.nl:
    mov     edi, 1
    lea     rsi, [e_nl]
    mov     edx, 1
    jmp     chat_out
