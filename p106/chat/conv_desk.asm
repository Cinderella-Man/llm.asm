; conv_desk.asm - gp10x_chat's conversation alone (LA97): gp10x_chat_conv.asm and the text side with no card code, for
; the checks (p106/tests/chat/check_chat_loop.sh).
;   conv_desk <first GGUF shard, or a copy of its header> <mode> [file]
;     --render <conversation>   the prompt of the conversation (records: u8 'u' or 'a', u32 bytes, the message or the
;                               reply's text), as gp10x_chat --chat renders it; exit 2 with "refused <code>" on stderr
;     --tokens <conversation>   its token ids (decimal), with nothing on the cards
;     --reuse <cases>           per case (u32 n, n cached ids, u32 m, m prompt ids): conv_reuse's u32 n_past, u32 count,
;                               the prompt's ids after text reuse (binary)
;     --pieces-sp               every token's text with special tokens on: u32 n, then per token u8 end of generation,
;                               u32 bytes, the bytes
;     --lines                   stdin read as the chat reads it: per call of conv_getline, i32 its result, then the
;                               line's bytes when it is a line
;     --lines-int               the same with Ctrl-C caught as the chat catches it (conv_sig_init first)
;     --show <replies>          each reply's drawn ids streamed through conv_show as on a terminal (the style on)
;     --dry <replies>           the chat on stdin's lines with each reply's ids from the file (per turn u32 n, n ids:
;                               the drawn tokens, the last the one that stopped the reply): per line "T <ids> <n_past>
;                               <the prompt's ids>" (a turn), "Q" quit, "R" reset, "E" empty, "X <code>" refused, "I"
;                               Ctrl-C, "L" too long; the cards' ids after each turn as the program keeps them
; Build: nasm (-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/) this file,
; 00-engine/kernels/sm61/gp10x_chat_text.asm, 00-engine/kernels/sm61/gp10x_chat_conv.asm and shared/tokenizer.asm;
; ld -static -nostdlib. No libc.
bits 64
default rel

extern chat_vocab_open, chat_piece, chat_piece_sp, chat_is_eog, chat_out, chat_str, chat_u64
extern conv_init, conv_user, conv_assistant, conv_render, conv_reuse, conv_prepare, conv_turn, conv_turn_done
extern conv_getline, conv_ids, conv_reply, conv_rlen, conv_line, conv_ncache
extern conv_sig_init, conv_reply_begin, conv_show, conv_reply_end, conv_tty
extern chat_nvocab
global _start

%define OUT_CAP     (8 << 20)
%define WORK_CAP    (1 << 20)

section .rodata
s_usage:    db "usage: conv_desk <vocab gguf> --render|--tokens <conversation> | --reuse <cases> | --pieces-sp | --lines | --dry <replies>", 10, 0
s_vocab:    db "conv_desk: cannot open the vocabulary", 10, 0
s_init:     db "conv_desk: conv_init failed", 10, 0
s_file:     db "conv_desk: cannot read the file", 10, 0
s_refused:  db "refused ", 0
s_nl:       db 10, 0
s_sp:       db " ", 0
s_T:        db "T ", 0
s_Q:        db "Q", 10, 0
s_R:        db "R", 10, 0
s_E:        db "E", 10, 0
s_X:        db "X ", 0
s_I:        db "I", 10, 0
s_L:        db "L", 10, 0
s_noreply:  db "conv_desk: the replies file ended", 10, 0
m_render:   db "--render", 0
m_tokens:   db "--tokens", 0
m_reuse:    db "--reuse", 0
m_pieces:   db "--pieces-sp", 0
m_lines:    db "--lines", 0
m_lint:     db "--lines-int", 0
m_show:     db "--show", 0
m_dry:      db "--dry", 0

section .bss
alignb 16
out:        resb OUT_CAP
alignb 16
work:       resd WORK_CAP
alignb 16
fed:        resd WORK_CAP
wbuf:       resb 16

section .text
; streq(rdi, rsi) -> ZF set when equal
streq:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .r
    test    al, al
    jz      .r
    inc     rdi
    inc     rsi
    jmp     .l
.r: ret

; slurp(rdi = path) -> rax = its bytes (mapped), rdx = length; dies when unreadable
slurp:
    push    rbx
    sub     rsp, 144
    mov     eax, 2                              ; open(path, O_RDONLY)
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .bad
    mov     rbx, rax
    mov     eax, 5                              ; fstat
    mov     rdi, rbx
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .bad
    mov     rsi, [rsp + 48]                     ; st_size
    test    rsi, rsi
    jz      .empty
    push    rsi
    mov     eax, 9                              ; mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor     edi, edi
    mov     edx, 1
    mov     r10d, 2
    mov     r8, rbx
    xor     r9d, r9d
    syscall
    pop     rdx
    test    rax, rax
    js      .bad
    add     rsp, 144
    pop     rbx
    ret
.empty:
    lea     rax, [out]
    xor     edx, edx
    add     rsp, 144
    pop     rbx
    ret
.bad:
    lea     rsi, [s_file]
    jmp     die

die:                                            ; rsi = message
    mov     edi, 2
    call    chat_str
    mov     edi, 2
    mov     eax, 60
    syscall

putu:                                           ; esi = value: decimal to stdout
    mov     edi, 1
    jmp     chat_u64
puts1:                                          ; rsi = string to stdout
    mov     edi, 1
    jmp     chat_str
putbin:                                         ; esi = u32 to stdout, binary
    mov     [wbuf], esi
    mov     edi, 1
    lea     rsi, [wbuf]
    mov     edx, 4
    jmp     chat_out

; load_conv(rax = bytes, rdx = length): the records into the conversation -> rax = 0, or the refusal
load_conv:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rax
    lea     r12, [rax + rdx]
.r: cmp     rbx, r12
    jae     .ok
    movzx   r13d, byte [rbx]
    mov     edx, [rbx + 1]
    lea     rsi, [rbx + 5]
    lea     rbx, [rsi + rdx]
    cmp     r13d, 'u'
    jne     .a
    call    conv_user
    test    rax, rax
    js      .ret
    jmp     .r
.a: call    conv_assistant
    test    rax, rax
    js      .ret
    jmp     .r
.ok:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

refused:                                        ; rsi = code
    push    rsi
    mov     edi, 2
    lea     rsi, [s_refused]
    call    chat_str
    pop     rsi
    neg     rsi
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_nl]
    call    chat_str
    mov     edi, 2
    mov     eax, 60
    syscall

_start:
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    and     rsp, -16
    cmp     r12, 3
    jb      .usage
    mov     rdi, [r13 + 8]
    call    chat_vocab_open
    test    rax, rax
    jnz     .novocab
    call    conv_init
    test    rax, rax
    jnz     .noinit
    mov     r14, [r13 + 16]                     ; the mode
    mov     rdi, r14
    lea     rsi, [m_pieces]
    call    streq
    je      pieces
    mov     rdi, r14
    lea     rsi, [m_lines]
    call    streq
    je      lines
    mov     rdi, r14
    lea     rsi, [m_lint]
    call    streq
    jne     .not_lint
    call    conv_sig_init
    jmp     lines
.not_lint:
    cmp     r12, 4
    jb      .usage
    mov     rdi, [r13 + 24]
    call    slurp
    mov     r15, rax
    mov     rbx, rdx
    mov     rdi, r14
    lea     rsi, [m_render]
    call    streq
    je      render
    mov     rdi, r14
    lea     rsi, [m_tokens]
    call    streq
    je      tokens
    mov     rdi, r14
    lea     rsi, [m_reuse]
    call    streq
    je      reuse
    mov     rdi, r14
    lea     rsi, [m_dry]
    call    streq
    je      dry
    mov     rdi, r14
    lea     rsi, [m_show]
    call    streq
    je      show
.usage:
    lea     rsi, [s_usage]
    jmp     die
.novocab:
    lea     rsi, [s_vocab]
    jmp     die
.noinit:
    lea     rsi, [s_init]
    jmp     die

render:
    mov     rax, r15
    mov     rdx, rbx
    call    load_conv
    test    rax, rax
    jnz     .no
    lea     rdi, [out]
    mov     ecx, OUT_CAP
    call    conv_render
    test    rax, rax
    js      .no
    mov     rdx, rax
    mov     edi, 1
    lea     rsi, [out]
    call    chat_out
    jmp     exit0
.no:
    mov     rsi, rax
    jmp     refused

tokens:
    mov     rax, r15
    mov     rdx, rbx
    call    load_conv
    test    rax, rax
    jnz     .no
    call    conv_prepare
    test    rax, rax
    js      .no
    mov     r12, rax
    xor     ebx, ebx
.l: cmp     rbx, r12
    jae     .d
    test    rbx, rbx
    jz      .n
    lea     rsi, [s_sp]
    call    puts1
.n: lea     rax, [conv_ids]
    mov     esi, [rax + rbx * 4]
    call    putu
    inc     rbx
    jmp     .l
.d: lea     rsi, [s_nl]
    call    puts1
    jmp     exit0
.no:
    mov     rsi, rax
    jmp     refused

reuse:
    lea     r12, [r15 + rbx]                    ; the end
    mov     rbx, r15
.case:
    cmp     rbx, r12
    jae     exit0
    mov     r13d, [rbx]                         ; n cached ids at rbx + 4
    lea     r14, [rbx + 4]
    lea     rax, [r14 + r13 * 4]
    mov     r15d, [rax]                         ; m prompt ids at rax + 4
    lea     rsi, [rax + 4]
    lea     rbx, [rsi + r15 * 4]                ; the next case
    lea     rdi, [work]                         ; the prompt into room for n more
    mov     rcx, r15
    rep     movsd
    mov     rdi, r14
    mov     rsi, r13
    lea     rdx, [work]
    mov     rcx, r15
    call    conv_reuse
    mov     r14, rdx                            ; the count after text reuse
    mov     esi, eax
    call    putbin
    mov     esi, r14d
    call    putbin
    mov     rdx, r14
    shl     rdx, 2
    mov     edi, 1
    lea     rsi, [work]
    call    chat_out
    jmp     .case

pieces:
    call    chat_nvocab
    mov     r12, rax
    mov     esi, eax
    call    putbin
    xor     ebx, ebx
.t: cmp     rbx, r12
    jae     exit0
    mov     edi, ebx
    call    chat_is_eog
    mov     [wbuf], al
    mov     edi, ebx
    call    chat_piece_sp
    mov     [wbuf + 1], edx
    push    rsi
    push    rdx
    mov     edi, 1
    lea     rsi, [wbuf]
    mov     edx, 5
    call    chat_out
    pop     rdx
    pop     rsi
    mov     edi, 1
    call    chat_out
    inc     rbx
    jmp     .t

lines:
    xor     edi, edi
    call    conv_getline
    mov     rbx, rax
    mov     esi, eax
    call    putbin
    cmp     rbx, -1
    je      exit0
    test    rbx, rbx
    js      lines
    mov     edi, 1
    lea     rsi, [conv_line]
    mov     rdx, rbx
    call    chat_out
    jmp     lines

dry:                                            ; r15 = the replies, rbx = their bytes
    sub     rsp, 32                             ; [rsp]: a reply's ids, [rsp + 8]: their count
    lea     r14, [r15 + rbx]                    ; the replies' end
.line:
    xor     edi, edi
    call    conv_getline
    cmp     rax, -1
    je      exit0
    cmp     rax, -2
    je      .int
    cmp     rax, -3
    je      .long
    lea     rsi, [conv_line]
    mov     rdx, rax
    call    conv_turn
    test    rax, rax
    jz      .turn
    js      .refused
    cmp     rax, 1
    je      .quit
    cmp     rax, 2
    je      .reset
    lea     rsi, [s_E]
    call    puts1
    jmp     .line
.int:
    lea     rsi, [s_I]
    call    puts1
    jmp     .line
.long:
    lea     rsi, [s_L]
    call    puts1
    jmp     .line
.reset:
    lea     rsi, [s_R]
    call    puts1
    jmp     .line
.quit:
    lea     rsi, [s_Q]
    call    puts1
    jmp     exit0
.refused:
    mov     rbx, rax
    lea     rsi, [s_X]
    call    puts1
    mov     rsi, rbx
    neg     rsi
    call    putu
    lea     rsi, [s_nl]
    call    puts1
    jmp     .line
.turn:                                          ; rcx = the prompt's ids, rdx = n_past
    mov     r12, rcx
    mov     r13, rdx
    lea     rsi, [s_T]
    call    puts1
    mov     rsi, r12
    call    putu
    lea     rsi, [s_sp]
    call    puts1
    mov     rsi, r13
    call    putu
    xor     ebx, ebx
.ids:
    cmp     rbx, r12
    jae     .ids_done
    lea     rsi, [s_sp]
    call    puts1
    lea     rax, [conv_ids]
    mov     esi, [rax + rbx * 4]
    call    putu
    inc     rbx
    jmp     .ids
.ids_done:
    lea     rsi, [s_nl]
    call    puts1
    lea     rsi, [conv_ids]                     ; the cards then hold the prompt ...
    lea     rdi, [fed]
    mov     rcx, r12
    rep     movsd
    cmp     r15, r14                            ; ... and the reply's drawn tokens but the last
    jae     .noreply
    mov     ecx, [r15]
    lea     rsi, [r15 + 4]
    lea     r15, [rsi + rcx * 4]
    mov     [rsp], rsi                          ; (the reply's ids)
    mov     [rsp + 8], rcx
    mov     qword [conv_rlen], 0
    xor     ebx, ebx
.rt:
    cmp     rbx, [rsp + 8]
    jae     .rt_done
    mov     rax, [rsp]
    mov     edi, [rax + rbx * 4]
    push    rdi
    push    rdi
    call    chat_is_eog
    pop     rdi
    pop     rdi
    test    eax, eax
    jnz     .rt_done                            ; an end of generation: not written, not fed
    call    chat_piece
    mov     rax, [conv_rlen]
    lea     rdi, [conv_reply]
    add     rdi, rax
    add     [conv_rlen], rdx
    mov     rcx, rdx
    rep     movsb
    inc     rbx
    jmp     .rt
.rt_done:
    mov     rcx, [rsp + 8]                      ; fed: all drawn but the last
    test    rcx, rcx
    jz      .fed
    dec     rcx
.fed:
    mov     rsi, [rsp]
    lea     rdi, [fed]
    lea     rdi, [rdi + r12 * 4]
    mov     rbx, rcx
    rep     movsd
    lea     rdi, [fed]
    lea     rsi, [r12 + rbx]
    mov     edx, 1
    call    conv_turn_done
    jmp     .line
.noreply:
    lea     rsi, [s_noreply]
    jmp     die

show:                                           ; r15 = the replies, rbx = their bytes
    lea     r14, [r15 + rbx]
    mov     qword [conv_tty], 1
.reply:
    cmp     r15, r14
    jae     exit0
    mov     r12d, [r15]
    lea     r13, [r15 + 4]
    lea     r15, [r13 + r12 * 4]
    call    conv_reply_begin
    xor     ebx, ebx
.t: cmp     rbx, r12
    jae     .end
    mov     edi, [r13 + rbx * 4]
    push    rdi
    push    rdi
    call    chat_is_eog
    pop     rdi
    pop     rdi
    test    eax, eax
    jnz     .end
    call    chat_piece
    call    conv_show
    inc     rbx
    jmp     .t
.end:
    call    conv_reply_end
    jmp     .reply

exit0:
    xor     edi, edi
    mov     eax, 60
    syscall
