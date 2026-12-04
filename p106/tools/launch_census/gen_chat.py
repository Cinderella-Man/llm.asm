#!/usr/bin/env python3
"""p106/chat/gp10x_chat.asm from gp10x_reply_test.asm (LA87, with LA80): text in, text out on the nine cards.

  gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
  gp10x_chat --hold <state file> <first GGUF shard> <start state>          (LA94; the start state is not read: LA86)
  gp10x_chat --resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]   (LA94)

The message is rendered with Flash-Next's chat template and tokenized as Miner Llama's server does
(gp10x_chat_text.asm); the prompt is fed 4 tokens a pass as the server's -ub 4 cuts it (its last pass the 1 to 4
tokens left), then the reply 1 token a pass, each pass's token the one card 8 drew in the pass before; each drawn
token's text is written to stdout as it comes; the reply stops at an end-of-generation token, at --max-tokens, or where
the pass lists end. Unlike the reply test:
- every pass's inputs, the prompt's too, are made at run time by the port's input code from the pass's tokens (the
  embeddings and n-gram rows read from shards 1 and 3, positions, cache rows, pool ranges, the pool tables' update, the
  sampler's draws from the request's seed): each record's inputs by kind (lists_kinds.inc, lists_kinds.py);
- the records are the launch-list templates (LA85, gp10x_lists.asm with gp10x_lists_tpl.inc: six kinds a card, 54),
  and the start state and each pass's list come through the seams (p106/chat/gp10x_chat_seams.inc: start_state and
  start_tables, the port's own start, LA86's gp10x_fresh.asm; pass_list, the card's template patched for the pass's
  shape and position by gp10x_lists_card; rec_fetch, a record from its template): no file of Miner Llama's run is read;
  a start state argument before the message is still taken (LA94's resume puts its state file there) and not read;
- nothing is compared with Miner Llama's dumps, no file is written; a list that would read a file of the census
  (a cuBLAS peek, a router check) stops the program (build with --cublas-router);
- LA79's hold and resume on the chat program's own command line (LA94, the block at the end): --hold loads the model
  and the start state with no message, writes the state at .setup_done and holds the cards; --resume re-makes that
  state from the file and the cards, then takes the message (the text side, the plan) and goes on from .setup_done;
  its command buffers in card memory and dma_any stay, as in the reply test;
- status and times on stderr, the reply's text alone on stdout.
The third shard's path is the first's with "-00001-of-" made "-00003-of-". With --inputs <folder> before the
message, no card is touched: every prompt pass's inputs, and the reply's for --reply's ids as if drawn, are made
by the same code and written to the folder (pin_p<pass>_c<card>_<input>.bin as prompt_inputs.py names them,
p<reply pass>_c<card>.bin as gp10x_reply_test's reply_in/, the numbers of at least two digits), for the desk check
(p106/tests/chat/check_chat_inputs.sh, with chat_tails.py for the censuses' other prompts).

Run from the fork's root; rewrites p106/chat/gp10x_chat.asm.

  python3 -I p106/tools/launch_census/gen_chat.py
"""
src = open("p106/tests/load/gp10x_reply_test.asm", encoding="utf-8").read()


def sub(old, new, count=1):
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} of:\n{old}\nfound {n}")
    src = src.replace(old, new)


def cut(start, end, new):
    """replace src from the first `start` up to (not including) the first `end` after it"""
    global src
    i = src.index(start)
    j = src.index(end, i)
    if src.count(start) != 1:
        raise SystemExit(f"expected one of:\n{start}")
    src = src[:i] + new + src[j:]


i0 = src.index("bits 64")
src = """; ============================================================================
; gp10x_chat.asm - text in, text out: a typed message answered by Flash-Next on the nine cards (LA87, with LA80)
;
;   gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
;   gp10x_chat <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]
;   (the desk modes --render, --tokens, --decode, --pieces: gp10x_chat_text.asm)
;
; The message rendered with Flash-Next's chat template and tokenized as Miner Llama's server does
; (gp10x_chat_text.asm); the prompt fed 4 tokens a pass as the server's -ub 4 cuts it (the last pass the 1 to 4 tokens
; left), then the reply 1 token a pass, each pass fed the token card 8 drew in the pass before; each drawn token's text
; written to stdout as it comes; the reply ends at an end-of-generation token, at --max-tokens (counting every drawn
; token, as the server's max_tokens), or where the pass lists end (position 2,047). Every pass's inputs are made at run
; time by the port's input code from the pass's tokens: the embeddings and n-gram rows read from shards 1 and 3 and
; dequantized, positions, cache rows, pool ranges, the pool tables' update, and the sampler's draws from
; std::mt19937(seed) (seed 42 unless given, as census r15). The start state is the port's own (LA86: every buffer
; zeroed, the pool tables as the server's warm-up leaves them) and each pass's list is made for its shape and position
; from the card's template (LA85), through gp10x_chat_seams.inc: no file of Miner Llama's run is read, only the shards.
; Status and times on stderr; exit 0 when the reply ended, 2 when a step failed.
; GENERATED from gp10x_reply_test.asm (p106/tools/launch_census/gen_chat.py); the records are gp10x_lists.asm's
; templates (lt_recs, rig/build_chat.sh), their input kinds lists_kinds.py's (lists_kinds.inc), the shards' row places
; and the warm-up from prompt_inputs.py (prompt_inputs.inc), the pool tables' buffer from start_state.py
; (start_state.inc).
; ============================================================================
""" + src[i0:]

cut('%include "c0.inc"\n', '%include "prompt_inputs.inc"\n', "")
sub('%include "prompt_inputs.inc"\n',
    '%include "prompt_inputs.inc"\n%include "start_state.inc"\n%include "lists_kinds.inc"\n')
sub("%define N_REC       45                          ; five records a card: the prompt's first, a middle and its last pass,\n"
    "                                                ; the reply's first and a later pass\n",
    "%define N_REC       54                          ; six templates a card (record = (kind - 2) * 9 + card): the prompt's\n"
    "                                                ; first, a middle and its last 4-token pass, its last pass of 3 and\n"
    "                                                ; of 2 tokens, any 1-token pass (gp10x_chat_seams.inc)\n")
cut("%macro CARD 3", "split:", "section .rodata\nalign 8\n")
sub("extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform\n",
    "extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform\n"
    "extern chat_cli, chat_piece, chat_is_eog, chat_out, chat_str, chat_u64, chat_hex\n"
    "extern chat_shard1, chat_shard3, chat_state, chat_outdir, chat_seed, chat_max, chat_ids, chat_n_ids\n"
    "extern chat_reply_ids, chat_n_reply\n")
sub("%define PS_CAP_ROWS 32832",
    "%define CHAT_MAX_SEQ 131072                     ; the sequence's tokens at most (the cache's cells)\n"
    "%define CHAT_INPUTS 5                           ; chat_cli's mode: --inputs\n"
    "%define PS_CAP_ROWS 32832")

# strings
cut('s_rtok1:    db "reply token ", 0\n', 's_skip:     db',
    's_cload:    db "gp10x_chat: the model on the nine cards: ", 0\n'
    's_cready:   db "gp10x_chat: the cards hold the start state: ", 0\n'
    's_cms:      db " ms", 10, 0\n'
    's_cplan1:   db "gp10x_chat: prompt ", 0\n'
    's_cplan2:   db " tokens, ", 0\n'
    's_cplan3:   db " passes, the last of ", 0\n'
    's_cplan3b:  db " tokens; seed ", 0\n'
    's_cplan4:   db "; at most ", 0\n'
    's_cplan5:   db " reply tokens", 0\n'
    's_cnolist:  db "gp10x_chat: no pass list for the prompt\'s pass at position ", 0\n'
    "s_cnolist2: db \" (the lists reach position 2,047, so a prompt of at most 2,047 tokens: docs/list_rules.md, LA95)\", 10, 0\n"
    's_clong:    db "gp10x_chat: the prompt is longer than the sequence can hold", 10, 0\n'
    's_cfail:    db "gp10x_chat: failed at step ", 0\n'
    's_con:      db " on card ", 0\n'
    's_ccode:    db ", code ", 0\n'
    's_cinfail:  db "gp10x_chat: the input code failed (a short read of a shard) at pass ", 0\n'
    "s_cpeek:    db \"gp10x_chat: a list reads a file of the census (a cuBLAS peek or a router check); build with --cublas-router\", 10, 0\n"
    's_creply:   db "gp10x_chat: ", 0\n'
    's_creply2:  db " reply tokens:", 0\n'
    's_cstop:    db "gp10x_chat: stopped ", 0\n'
    's_ceog:     db "at the end of generation (token ", 0\n'
    's_ceog2:    db ", not written)", 10, 0\n'
    's_cmax:     db "at the token limit (--max-tokens ", 0\n'
    's_cmax2:    db ")", 10, 0\n'
    "s_cpos:     db \"where the pass lists end: no list for a 1-token pass at position \", 0\n"
    "s_cpos2:    db \" (the lists reach position 2,047: docs/list_rules.md, LA95)\", 10, 0\n"
    's_cfull:    db "with the sequence full", 10, 0\n'
    "s_ctime1:   db \"gp10x_chat: the prompt's passes to the first token \", 0\n"
    "s_ctime2:   db \" ms; the reply's \", 0\n"
    's_ctime3:   db " passes ", 0\n'
    's_ctime4:   db " ms (", 0\n'
    's_ctime5:   db " ms a token)", 10, 0\n'
    's_cin1:     db "gp10x_chat --inputs: ", 0\n'
    's_cin2:     db " prompt passes and ", 0\n'
    "s_cin3:     db \" reply passes, nine cards' inputs written\", 10, 0\n"
    's_csp:      db " ", 0\n'
    's_cnl:      db 10, 0\n')
sub('rin_path:   db "../reply_in/p00_c0.bin", 0         ; in the snapshot folder; digits at 13, 14 and 17\n',
    'in_name:    times 64 db 0                       ; --inputs: a file\'s name (chat_name)\n')

# the state
sub("tseq:       resd N_PROMPT + N_REPLY + 8         ; the tokens: the prompt's, then the reply's as drawn\n",
    "tseq_pre:   resd 2                              ; -1, -1: the first token's missing predecessors\n"
    "tseq:       resd CHAT_MAX_SEQ + 8               ; the tokens: the prompt's, then the reply's as drawn\n"
    "chat_mode:  resq 1\n"
    "n_pass_prompt: resq 1\n"
    "cur_n:      resq 1                              ; the current pass's tokens\n"
    "n_drawn:    resq 1                              ; the reply's tokens drawn\n"
    "stop_why:   resq 1                              ; 1 end of generation, 2 the token limit, 3 no list, 4 full\n"
    "stop_tok:   resq 1\n"
    "stop_pos:   resq 1\n"
    "t_pass0:    resq 1\n"
    "t_first:    resq 1\n"
    "t_ready:    resq 1\n")
sub("emb_f:      resd EMB_BLOCKS * 256\n", "emb_f:      resd EMB_BLOCKS * 256 * 4           ; up to 4 tokens a pass\n")
sub("ple_f:      resd PLE_NROWS * PLE_BLOCKS * 32\n", "ple_f:      resd PLE_NROWS * PLE_BLOCKS * 32 * 4\n")

# the start: the text side first (desk modes end there), the plan; --inputs touches no card
cut("_start:\n    mov     rax, [rsp]\n", "    mov     r15d, 1                             ; 1: the model and the nine cards\n",
    """_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
    and     rsp, -16
    call    chat_cli                            ; the vocabulary; the message rendered and tokenized (desk modes end)
    mov     [chat_mode], rax
    mov     rax, [chat_shard1]
    mov     [argv1], rax
    mov     rax, [chat_state]
    mov     [argv2], rax
    lea     rax, [chat_shard3]
    mov     [argv3], rax
    call    chat_plan                           ; every prompt pass has a list, else it ends here
    cmp     qword [chat_mode], CHAT_INPUTS
    je      chat_inputs_only
""")
sub("""    lea     rdi, [s_load]
    call    sys_write_str
    call    now_ms
    sub     rax, [t0]
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_ms]
    call    sys_write_str
""", """    mov     edi, 2
    lea     rsi, [s_cload]
    call    chat_str
    call    now_ms
    sub     rax, [t0]
    mov     rsi, rax
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cms]
    call    chat_str
""")
# the start state: a seam
sub("""    mov     rdi, [rbx + 8]                      ; the before dump
    mov     rsi, rax
    mov     rdx, [rbx]
    call    file_to_vram
""", """    mov     rdi, [rbx + 8]                      ; (today: the census's "before" dump)
    mov     rsi, rax                            ; the buffer on the card
    mov     rdx, [rbx]                          ; its bytes
    mov     rcx, r12                            ; its region
    call    start_state                         ; SEAM (LA86): the buffer as it stands before the prompt
""")
cut(""".setup_done:
""", """    mov     qword [pass_k], 0
""", """.setup_done:
    mov     r15d, 8                             ; 8: the input code (the shards, the tables, the generator)
    call    chat_setup
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    call    now_ms
    mov     [t_pass0], rax
    mov     edi, 2
    lea     rsi, [s_cready]
    call    chat_str
    mov     rsi, [t_pass0]
    sub     rsi, [t0]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cms]
    call    chat_str
""")
# a pass: its inputs made, then each card with the list pass_list gives
cut(""".pass:
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
""", """.rpin:
""", """.pass:
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
    mov     qword [cmp_pass], 0
    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code
    test    rax, rax
    jz      .pcard
    mov     edi, 2
    lea     rsi, [s_cinfail]
    call    chat_str
    mov     rsi, [pass_k]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cnl]
    call    chat_str
    mov     edi, 2
    jmp     .exit
.pcard:
    mov     r15d, 7                             ; 7: a pass's inputs
    call    chat_shape
    mov     ecx, [cur_k]
    call    pass_list                           ; SEAM (LA85): the list for this pass's shape and position
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     [cur_r], rax
    push    rdx
    push    rdx
    call    load_card
    pop     rdx
    pop     rdx
    mov     [shift_cur], rdx                    ; its moves to the pass's input copy and hop slot (LA76), or 0
    xor     r12d, r12d
""")
cut("""    mov     rax, [rin_len]
    add     rax, rdx
    cmp     rax, 65536
    ja      .fail
    lea     rdi, [rin_buf]
""", """    mov     rdi, [stage]
    mov     rcx, [rbx + 16]
""", "")
cut(""".rpin_done:
    call    rin_name
""", ".ops:\n", ".rpin_done:\n\n")
sub("""    ; a reply pass: each input the record names (its place, its kind) from the input code's buffers, onto the card
    ; through the staging buffer, and into rin_buf for reply_in/
    mov     qword [rin_len], 0
""", """    ; each input the record names (its place, its kind) from the input code's buffers, onto the card through the
    ; staging buffer
""")
sub("""    mov     rcx, [cur_rec + CR_PINNAMES]        ; (the reply's records: kind, constant bytes)
""", """    mov     rcx, [cur_rec + CR_PINNAMES]        ; (its kinds: kind, constant bytes)
""")
# the hop in: no compare with Miner Llama's
sub("""    ; the hop into this card (cards 1 to 8): the bytes the previous card's replay produced, compared with what Miner
    ; Llama's run delivered (in this card's "before" dump), then written over them, so this card computes from the port's
    ; own data
""", """    ; the hop into this card (cards 1 to 8): the bytes the previous card produced, written where the list's hop
    ; receive left them
""")
cut("""    cmp     qword [pass_k], 0
    jne     .hop_write
    mov     rdi, [stage]
""", ".hop_write:\n", "")
# no census file read in a pass
sub(""".peek:
    mov     edi, [rbx + OP_DREG]
""", """.peek:
    mov     edi, 2
    lea     rsi, [s_cpeek]
    call    chat_str
    mov     edi, 2
    jmp     .exit
    mov     edi, [rbx + OP_DREG]
""")
sub(""".router_out:
    ; the router check's product (QUEUES LA56) into router_<line>.bin in the snapshot folder
""", """.router_out:
    mov     edi, 2
    lea     rsi, [s_cpeek]
    call    chat_str
    mov     edi, 2
    jmp     .exit
""")
# card 8's draw after the prompt's last pass and every reply pass
cut(""".card_results:
""", """.card_next:
""", """.card_results:
    cmp     qword [cur_k], N_CARDS - 1
    jne     .card_next
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, [n_pass_prompt]
    jb      .card_next                          ; the prompt's last pass and every reply pass: card 8's draw
    mov     rbx, [cur_rec + CR_RESULTS]         ; its first result to the host: the token drawn, 4 bytes
    mov     r14, -4
    cmp     qword [rbx + 16], 4
    jne     .fail
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rsi, rax
    mov     rdi, [stage]
    mov     edx, 4
    call    dma_any
    call    chat_token                          ; appended, its text written, the stop decided
""")
cut("""    cmp     qword [cmp_pass], 0
    jne     .pass_next
    lea     rdi, [s_passn]
""", ".usage:\n", """.pass_next:
    inc     qword [pass_k]
    call    chat_next                           ; another pass? (the stop, the list for it)
    test    rax, rax
    jnz     .pass
.all_done:
    call    chat_summary
    xor     edi, edi
    jmp     .exit
""")
cut(""".fail:
    lea     rdi, [s_step]
""", ".exit:\n", """.fail:
    mov     edi, 2
    lea     rsi, [s_cfail]
    call    chat_str
    mov     esi, r15d
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_con]
    call    chat_str
    mov     rsi, [cur_k]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ccode]
    call    chat_str
    mov     rsi, r14
    mov     edi, 2
    call    chat_hex
    mov     edi, 2
    lea     rsi, [s_cnl]
    call    chat_str
    mov     edi, 2
""")

# the helpers: the reply test's replaced by the chat program's
HELPERS = r"""; chat_plan(): the prompt in passes as the server's -ub 4 cuts it (4 tokens each, the last the 1 to 4 left), each
; with a list on every card (pass_list, a walk from the warm-up's end); the sequence set up; told on stderr. When the
; prompt cannot run, says why and exits 2.
chat_plan:
    push    rbx
    push    r12
    push    r13
    mov     rax, [chat_n_ids]
    cmp     rax, CHAT_MAX_SEQ - 8
    ja      .long
    add     rax, 3
    shr     rax, 2
    mov     [n_pass_prompt], rax
    mov     dword [tseq_pre], -1                ; the sequence: the prompt's tokens, two missing predecessors before
    mov     dword [tseq_pre + 4], -1
    lea     rsi, [chat_ids]
    lea     rdi, [tseq]
    mov     rcx, [chat_n_ids]
    rep     movsd
    mov     rax, [chat_n_ids]
    mov     [n_seq], rax
    mov     qword [pass_k], 0
.p:
    mov     rax, [pass_k]
    cmp     rax, [n_pass_prompt]
    jae     .ok
    xor     r13d, r13d                          ; card
.pc:
    call    chat_shape
    mov     r12d, esi                           ; (the pass's first position, for the message)
    mov     ecx, r13d
    call    pass_list
    test    rax, rax
    js      .nolist
    inc     r13d
    cmp     r13d, N_CARDS
    jb      .pc
    inc     qword [pass_k]
    jmp     .p
.ok:
    mov     qword [pass_k], 0
    mov     edi, 2
    lea     rsi, [s_cplan1]
    call    chat_str
    mov     rsi, [chat_n_ids]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cplan2]
    call    chat_str
    mov     rsi, [n_pass_prompt]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cplan3]
    call    chat_str
    mov     rsi, [n_pass_prompt]
    dec     rsi
    shl     rsi, 2
    neg     rsi
    add     rsi, [chat_n_ids]                   ; the last pass's tokens
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cplan3b]
    call    chat_str
    mov     rsi, [chat_seed]
    mov     edi, 2
    call    chat_u64
    cmp     qword [chat_max], 0
    je      .ok_nl
    mov     edi, 2
    lea     rsi, [s_cplan4]
    call    chat_str
    mov     rsi, [chat_max]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cplan5]
    call    chat_str
.ok_nl:
    mov     edi, 2
    lea     rsi, [s_cnl]
    call    chat_str
    pop     r13
    pop     r12
    pop     rbx
    ret
.long:
    mov     edi, 2
    lea     rsi, [s_clong]
    call    chat_str
    jmp     .die
.nolist:
    mov     edi, 2
    lea     rsi, [s_cnolist]
    call    chat_str
    mov     esi, r12d
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cnolist2]
    call    chat_str
.die:
    mov     edi, 2
    mov     eax, 60
    syscall

; chat_setup() -> rax = 0, or < 0: the shards opened; gp10x_pass_small's host copy of the pool tables as it stands
; before the prompt (start_tables); the sampler's generator seeded with the request's seed
chat_setup:
    mov     eax, 2                              ; open(shard 1, O_RDONLY)
    mov     rdi, [argv1]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .ret
    mov     [fd1], rax
    mov     eax, 2                              ; open(shard 3, O_RDONLY)
    mov     rdi, [argv3]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .ret
    mov     [fd3], rax
    lea     rax, [ps]
    mov     qword [rax], PS_CAP_ROWS
    mov     qword [rax + 8], 0
    lea     rcx, [ps_cells]
    mov     [rax + 16], rcx
    lea     rcx, [ps_idxs]
    mov     [rax + 24], rcx
    lea     rcx, [ps_chg]
    mov     [rax + 32], rcx
    lea     rax, [po]
    lea     rcx, [pos_b]
    mov     [rax], rcx
    lea     rcx, [row_b]
    mov     [rax + 8], rcx
    lea     rcx, [rng_b]
    mov     [rax + 16], rcx
    lea     rcx, [kp_b]
    mov     [rax + 24], rcx
    call    start_tables                        ; SEAM (LA86)
    lea     rdi, [mt]
    mov     esi, [chat_seed]
    call    gp10x_mt_seed
    xor     eax, eax
.ret:
    ret

; chat_shape() -> edi = the pass's tokens, esi = its first position, edx = pass_list's flags: pass pass_k is the
; prompt's p-th (at 4p, 4 tokens or, for its last pass, the 1 to 4 left; flag 1 for its last) or a reply pass (the
; last token drawn at the next position; flag 2 for the reply's first)
chat_shape:
    mov     rax, [pass_k]
    cmp     rax, [n_pass_prompt]
    jae     .reply
    lea     esi, [rax * 4]
    mov     edi, 4
    xor     edx, edx
    inc     rax
    cmp     rax, [n_pass_prompt]
    jne     .ret
    mov     edi, [chat_n_ids]                   ; the prompt's last pass: the tokens left
    sub     edi, esi
    mov     edx, 1
    ret
.reply:
    mov     rsi, [n_seq]
    dec     esi
    mov     edi, 1
    xor     edx, edx
    cmp     rax, [n_pass_prompt]
    jne     .ret
    mov     edx, 2
.ret:
    ret

; chat_pass_inputs() -> rax = 0, or -1 (a short read): pass pass_k's inputs for its tokens: their embeddings (rows of
; token_embd read from shard 1, dequantized), their n-gram rows (16 a token from it and its two predecessors, rows of
; per_layer_token_embd read from shard 3, dequantized), the positions, cache rows, pool ranges and pool tables' update
; (gp10x_pass_small), and the sampler's draw when the pass samples (the prompt's last pass, every reply pass)
chat_pass_inputs:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    chat_shape
    mov     r12d, esi                           ; the first position
    mov     r13d, edi                           ; the tokens
    mov     [cur_n], r13
    xor     r14d, r14d                          ; 1: the pass samples
    test    edx, 1
    jnz     .samples
    cmp     r13d, 1
    jne     .go
.samples:
    mov     r14d, 1
.go:
    xor     ebx, ebx                            ; the pass's token t
.tok:
    cmp     rbx, r13
    jae     .small
    lea     rax, [tseq]
    lea     rcx, [r12 + rbx]
    mov     r15d, [rax + rcx * 4]               ; the token
    mov     eax, 17                             ; pread64(shard 1, its row of token_embd)
    mov     rdi, [fd1]
    lea     rsi, [emb_raw]
    mov     edx, EMB_ROW
    mov     r10d, r15d
    imul    r10, r10, EMB_ROW
    mov     rcx, EMB_OFF
    add     r10, rcx
    syscall
    cmp     rax, EMB_ROW
    jne     .bad
    imul    rdi, rbx, EMB_BLOCKS * 256 * 4
    lea     rax, [emb_f]
    add     rdi, rax
    lea     rsi, [emb_raw]
    mov     edx, EMB_BLOCKS
    call    gp10x_q3k_rows
    mov     edi, r15d                           ; its n-gram rows: the ids from it and its two predecessors
    lea     rax, [tseq]
    lea     rcx, [r12 + rbx]
    lea     rsi, [rax + rcx * 4 - 4 * (PLE_NGRAM_N - 1)]
    lea     rdx, [ple_rec]
    lea     rcx, [ple_ids]
    call    gp10x_ple_rows
    xor     r15d, r15d
.row:
    cmp     r15d, PLE_NROWS
    jae     .rows_done
    mov     eax, 17                             ; pread64(shard 3, the row of per_layer_token_embd)
    mov     rdi, [fd3]
    imul    rsi, r15, PLE_ROW
    lea     rcx, [ple_raw]
    add     rsi, rcx
    mov     edx, PLE_ROW
    lea     rcx, [ple_ids]
    mov     r10d, [rcx + r15 * 4]
    imul    r10, r10, PLE_ROW
    mov     rcx, PLE_OFF
    add     r10, rcx
    syscall
    cmp     rax, PLE_ROW
    jne     .bad
    inc     r15d
    jmp     .row
.rows_done:
    imul    rdi, rbx, PLE_NROWS * PLE_BLOCKS * 32 * 4
    lea     rax, [ple_f]
    add     rdi, rax
    lea     rsi, [ple_raw]
    mov     edx, PLE_NROWS * PLE_BLOCKS
    call    gp10x_iq4nl_rows
    inc     rbx
    jmp     .tok
.small:
    lea     rdi, [ps]                           ; positions, cache rows, pool ranges, the pool tables' update
    mov     esi, r12d
    mov     edx, r13d
    lea     rcx, [po]
    call    gp10x_pass_small
    mov     [kp_n], rax
    test    r14d, r14d
    jz      .ok
    lea     rdi, [mt]                           ; the sampler's draw
    call    gp10x_uniform
    movss   [draw_f], xmm0
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; reply_src(eax = kind, rsi = constant bytes, rdx = the upload's bytes) -> rsi = the input, rdx = its bytes (0: no
; such kind), for the current pass's cur_n tokens
reply_src:
    cmp     eax, K_CONST
    je      .ret
    cmp     eax, 0
    jne     .ngram
    lea     rsi, [emb_f]
    imul    rdx, [cur_n], EMB_BLOCKS * 256 * 4
    ret
.ngram:
    cmp     eax, 1
    jne     .positions
    lea     rsi, [ple_f]
    imul    rdx, [cur_n], PLE_NROWS * PLE_BLOCKS * 32 * 4
    ret
.positions:
    cmp     eax, 2
    jne     .rows
    lea     rsi, [pos_b]
    imul    rdx, [cur_n], 16
    ret
.rows:
    cmp     eax, 3
    jne     .ranges
    lea     rsi, [row_b]
    imul    rdx, [cur_n], 8
    ret
.ranges:
    cmp     eax, 4
    jne     .kpool
    lea     rsi, [rng_b]
    imul    rdx, [cur_n], 8
    ret
.kpool:
    cmp     eax, 5
    jne     .draw
    lea     rsi, [kp_b]
    mov     rdx, [kp_n]
    shl     rdx, 2
    ret
.draw:
    cmp     eax, 6
    jne     .none
    lea     rsi, [draw_f]
    mov     edx, 4
    ret
.none:
    xor     edx, edx
.ret:
    ret

; chat_draw(eax = token): a drawn token appended to the sequence and counted -> rax = 0, or -1 (the sequence full)
chat_draw:
    mov     rcx, [n_seq]
    cmp     rcx, CHAT_MAX_SEQ
    jae     .full
    lea     rdx, [tseq]
    mov     [rdx + rcx * 4], eax
    inc     qword [n_seq]
    inc     qword [n_drawn]
    xor     eax, eax
    ret
.full:
    mov     rax, -1
    ret

; chat_token(): the token card 8 drew (the staging buffer's first word): appended; its text to stdout as it comes
; (none for an end-of-generation token, which ends the reply); the token limit
chat_token:
    push    rbx
    mov     rax, [stage]
    mov     ebx, [rax]
    mov     eax, ebx
    call    chat_draw
    test    rax, rax
    jz      .drawn
    mov     qword [stop_why], 4
    jmp     .ret
.drawn:
    cmp     qword [n_drawn], 1
    jne     .eog
    call    now_ms
    mov     [t_first], rax
.eog:
    mov     edi, ebx
    call    chat_is_eog
    test    eax, eax
    jz      .text
    mov     qword [stop_why], 1
    mov     [stop_tok], rbx
    jmp     .ret
.text:
    mov     edi, ebx
    call    chat_piece
    mov     edi, 1
    call    chat_out
    mov     rax, [chat_max]
    test    rax, rax
    jz      .ret
    cmp     [n_drawn], rax
    jb      .ret
    mov     qword [stop_why], 2
.ret:
    pop     rbx
    ret

; chat_next() -> rax = 1 when pass pass_k runs: the prompt's next pass, or a reply pass for the last token drawn when
; nothing stopped the reply and pass_list has its list on every card
chat_next:
    push    rbx
    xor     eax, eax
    cmp     qword [stop_why], 0
    jne     .ret
    mov     rax, [pass_k]
    cmp     rax, [n_pass_prompt]
    jb      .yes
    xor     ebx, ebx
.card:
    call    chat_shape
    mov     ecx, ebx
    call    pass_list
    test    rax, rax
    js      .nolist
    inc     ebx
    cmp     ebx, N_CARDS
    jb      .card
.yes:
    mov     eax, 1
    jmp     .ret
.nolist:
    mov     qword [stop_why], 3
    call    chat_shape
    mov     [stop_pos], rsi
    xor     eax, eax
.ret:
    pop     rbx
    ret

; chat_summary(): the reply's end on stdout; on stderr its ids, why it stopped, the times
chat_summary:
    push    rbx
    mov     edi, 1
    lea     rsi, [s_cnl]
    call    chat_str
    mov     edi, 2
    lea     rsi, [s_creply]
    call    chat_str
    mov     rsi, [n_drawn]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_creply2]
    call    chat_str
    mov     rbx, [chat_n_ids]
.ids:
    cmp     rbx, [n_seq]
    jae     .ids_done
    mov     edi, 2
    lea     rsi, [s_csp]
    call    chat_str
    lea     rax, [tseq]
    mov     esi, [rax + rbx * 4]
    mov     edi, 2
    call    chat_u64
    inc     rbx
    jmp     .ids
.ids_done:
    mov     edi, 2
    lea     rsi, [s_cnl]
    call    chat_str
    mov     edi, 2
    lea     rsi, [s_cstop]
    call    chat_str
    mov     rax, [stop_why]
    cmp     rax, 1
    jne     .s2
    mov     edi, 2
    lea     rsi, [s_ceog]
    call    chat_str
    mov     rsi, [stop_tok]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ceog2]
    call    chat_str
    jmp     .times
.s2:
    cmp     rax, 2
    jne     .s3
    mov     edi, 2
    lea     rsi, [s_cmax]
    call    chat_str
    mov     rsi, [chat_max]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cmax2]
    call    chat_str
    jmp     .times
.s3:
    cmp     rax, 3
    jne     .s4
    mov     edi, 2
    lea     rsi, [s_cpos]
    call    chat_str
    mov     rsi, [stop_pos]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cpos2]
    call    chat_str
    jmp     .times
.s4:
    mov     edi, 2
    lea     rsi, [s_cfull]
    call    chat_str
.times:
    call    now_ms
    mov     rbx, rax                            ; the end
    mov     edi, 2
    lea     rsi, [s_ctime1]
    call    chat_str
    mov     rsi, [t_first]
    sub     rsi, [t_pass0]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ctime2]
    call    chat_str
    mov     rsi, [n_drawn]
    dec     rsi
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ctime3]
    call    chat_str
    mov     rsi, rbx
    sub     rsi, [t_first]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ctime4]
    call    chat_str
    mov     rax, rbx
    sub     rax, [t_first]
    mov     rcx, [n_drawn]
    dec     rcx
    jz      .t0
    xor     edx, edx
    div     rcx
.t0:
    mov     rsi, rax
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ctime5]
    call    chat_str
    pop     rbx
    ret

; chat_dec2(rdi = out, rsi = value) -> rdi = after the digits: the value in decimal, at least two digits (Python's
; :02d, as prompt_inputs.py and reply_check.py name the files)
chat_dec2:
    push    rbx
    mov     rax, rsi
    xor     ecx, ecx
    mov     ebx, 10
.d:
    xor     edx, edx
    div     rbx
    add     edx, '0'
    push    rdx
    inc     ecx
    test    rax, rax
    jnz     .d
    cmp     ecx, 2
    jae     .w
    push    '0'
    inc     ecx
.w:
    pop     rax
    mov     [rdi], al
    inc     rdi
    dec     ecx
    jnz     .w
    pop     rbx
    ret

; chat_inputs_only(): --inputs: no card touched; every prompt pass's inputs and then, for --reply's ids as if drawn,
; every reply pass's, made by the same code as the run, each card's in the order its list uploads them, written to
; the out folder: pin_p<pass>_c<card>_<input>.bin for the prompt (prompt_inputs.py's names), p<reply pass, from
; 1>_c<card>.bin for the reply (gp10x_reply_test's reply_in/). Exit 0, or 2.
chat_inputs_only:
    mov     rax, [chat_outdir]
    mov     [argv2], rax                        ; write_out's folder
    call    chat_setup
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     qword [pass_k], 0
.pass:
    mov     rax, [pass_k]                       ; the prompt's passes, then one for each --reply id but the last
    mov     rcx, [chat_n_reply]
    dec     rcx
    jns     .np
    xor     ecx, ecx
.np:
    add     rcx, [n_pass_prompt]
    cmp     rax, rcx
    jae     .done
    call    chat_pass_inputs
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    xor     r13d, r13d                          ; card
.card:
    call    chat_shape
    mov     ecx, r13d
    call    pass_list
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     [cur_r], rax
    call    rec_fetch                           ; the record, from its template (no card touched)
    lea     rbx, [cur_rec]
    mov     qword [rin_len], 0
    xor     r12d, r12d                          ; input
.in:
    cmp     r12, [rbx + CR_NIN]
    jae     .card_done
    imul    rax, r12, 24
    mov     rcx, [rbx + CR_PIN]
    mov     r15, [rcx + rax + 16]               ; the upload's bytes
    mov     rcx, [rbx + CR_PINNAMES]
    mov     rax, r12
    shl     rax, 4
    mov     rsi, [rcx + rax + 8]
    mov     rax, [rcx + rax]
    mov     rdx, r15
    call    reply_src
    mov     r14, -3
    cmp     rdx, r15
    jne     .fail
    mov     rax, [pass_k]
    cmp     rax, [n_pass_prompt]
    jae     .reply_in
    push    rsi                                 ; a prompt pass: its own file, pin_p<pass>_c<card>_<input>.bin
    mov     rsi, rax
    lea     rdi, [in_name]
    mov     dword [rdi], 'pin_'
    mov     byte [rdi + 4], 'p'
    add     rdi, 5
    call    chat_dec2
    mov     word [rdi], '_c'
    lea     eax, [r13 + '0']
    mov     [rdi + 2], al
    mov     byte [rdi + 3], '_'
    lea     eax, [r12 + '0']
    mov     [rdi + 4], al
    mov     dword [rdi + 5], '.bin'
    mov     byte [rdi + 9], 0
    pop     rsi
    lea     rdi, [in_name]
    mov     rdx, r15
    call    write_out
    mov     r14, rax
    test    rax, rax
    js      .fail
    jmp     .in_next
.reply_in:
    lea     rdi, [rin_buf]
    add     rdi, [rin_len]
    add     [rin_len], r15
    mov     rcx, r15
    rep     movsb
.in_next:
    inc     r12d
    jmp     .in
.card_done:
    mov     rax, [pass_k]
    sub     rax, [n_pass_prompt]
    jb      .card_next
    lea     rsi, [rax + 1]                      ; a reply pass: the card's inputs in one file, p<pass>_c<card>.bin
    lea     rdi, [in_name]
    mov     byte [rdi], 'p'
    inc     rdi
    call    chat_dec2
    mov     word [rdi], '_c'
    lea     eax, [r13 + '0']
    mov     [rdi + 2], al
    mov     dword [rdi + 3], '.bin'
    mov     byte [rdi + 7], 0
    lea     rdi, [in_name]
    lea     rsi, [rin_buf]
    mov     rdx, [rin_len]
    call    write_out
    mov     r14, rax
    test    rax, rax
    js      .fail
.card_next:
    inc     r13d
    cmp     r13d, N_CARDS
    jb      .card
    mov     rax, [pass_k]                       ; a pass that samples: --reply's next id, as if drawn
    inc     rax
    sub     rax, [n_pass_prompt]
    jb      .pass_next
    cmp     rax, [chat_n_reply]
    jae     .pass_next
    lea     rcx, [chat_reply_ids]
    mov     eax, [rcx + rax * 4]
    call    chat_draw
.pass_next:
    inc     qword [pass_k]
    jmp     .pass
.done:
    mov     edi, 2
    lea     rsi, [s_cin1]
    call    chat_str
    mov     rsi, [n_pass_prompt]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cin2]
    call    chat_str
    mov     rsi, [pass_k]
    sub     rsi, [n_pass_prompt]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cin3]
    call    chat_str
    xor     edi, edi
    mov     eax, 60
    syscall
.fail:
    mov     edi, 2
    lea     rsi, [s_cfail]
    call    chat_str
    mov     rsi, [pass_k]
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_ccode]
    call    chat_str
    mov     rsi, r14
    mov     edi, 2
    call    chat_hex
    mov     edi, 2
    lea     rsi, [s_cnl]
    call    chat_str
    mov     edi, 2
    mov     eax, 60
    syscall

"""
sub("""    mov     rax, [cur_r]
    imul    rsi, rax, CR_SIZE
    lea     rcx, [cards]
    add     rsi, rcx
    lea     rdi, [cur_rec]
    mov     ecx, CR_SIZE / 8
    rep     movsq
""", """    call    rec_fetch                           ; SEAM (LA85): the record from its template (gp10x_chat_seams.inc)
""")
cut("; reply_setup() -> rax = 0, or < 0", "; save_card(): the current record's state into the per-record arrays (cur_r)\n", HELPERS)
src = src.rstrip("\n") + "\n\nsection .text\n%include \"gp10x_chat_seams.inc\"\n"
for gone in ("reply_setup", "reply_inputs", "reply_token", "reply_summary", "rin_name", "s_rtok1", "shift_tabs + "):
    if gone + ":" in src or ("call    " + gone) in src:
        raise SystemExit(f"{gone} left in the program")

# LA94: LA79's hold and resume on the chat program's command line (the chat after the switch). The holder takes no
# message: it loads the model and the start state, writes the state at .setup_done and holds the cards. The resumed
# process re-makes the state first (gp10x_resume overwrites .data/.bss, the text side's included), then runs the text
# side on its own arguments (the message is chosen after the switch), the plan, and goes on from .setup_done. The text
# side's state is the holder's untouched one (the holder never runs chat_cli), so chat_cli finds it as in a new
# process; the host's copy of the pool tables too (chat_setup runs after .setup_done).
sub(';   (the desk modes --render, --tokens, --decode, --pieces: gp10x_chat_text.asm)\n',
    ';   gp10x_chat --hold <state file> <first GGUF shard> <start state>\n'
    ';   gp10x_chat --resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]\n'
    ';   gp10x_chat --resume <state file> <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]\n'
    ';   (the desk modes --render, --tokens, --decode, --pieces: gp10x_chat_text.asm)\n'
    ';\n'
    '; LA94 (LA79\'s hold and resume, gp10x_resume.asm): --hold loads the model and the start state (no message), writes\n'
    '; the state at .setup_done to the state file and holds the cards until stopped; --resume (while the holder holds, or\n'
    '; after the switch) re-makes that state from the file and the cards (its report on stderr), then renders, tokenizes\n'
    '; and plans the message given here and goes on from .setup_done, every copy by the CPU (dma_any). A message refused\n'
    '; after the resume touches no card (resume again). --inputs after a resume touches no card either (the desk check).\n')
sub('s_cnl:      db 10, 0\n',
    's_cnl:      db 10, 0\n'
    "s_chold:    db \"gp10x_chat: --hold: the model and the start state, then the state written and the cards held until stopped (the message is given to --resume)\", 10, 0\n"
    "s_cres:     db \"gp10x_chat: resumed from the held state and the cards, this run's message planned: \", 0\n"
    's_chrhelp:  db "usage: gp10x_chat --hold <state file> <first GGUF shard> <start state>", 10\n'
    "            db '       gp10x_chat --resume <state file> <first GGUF shard> \"<message>\" [--seed N] [--max-tokens N]', 10, 0\n")
sub("""_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
    and     rsp, -16
    call    chat_cli                            ; the vocabulary; the message rendered and tokenized (desk modes end)
    mov     [chat_mode], rax
    mov     rax, [chat_shard1]
""", """_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
    cmp     rdi, 2                              ; LA94: --hold <state file> ..., --resume <state file> ...
    jb      .chat_args
    mov     rcx, [rsi + 8]
    mov     rdx, '--resume'
    cmp     [rcx], rdx
    jne     .not_resume
    cmp     byte [rcx + 8], 0
    je      .resume
.not_resume:
    cmp     dword [rcx], '--ho'
    jne     .chat_args
    cmp     word [rcx + 4], 'ld'
    jne     .chat_args
    cmp     byte [rcx + 6], 0
    je      .hold
.chat_args:
    and     rsp, -16
    call    chat_cli                            ; the vocabulary; the message rendered and tokenized (desk modes end)
    mov     [chat_mode], rax
.args:                                          ; (LA94: a resumed run comes back here with this run's message)
    mov     rax, [chat_shard1]
""")
sub("""    call    chat_plan                           ; every prompt pass has a list, else it ends here
    cmp     qword [chat_mode], CHAT_INPUTS
    je      chat_inputs_only
    mov     r15d, 1                             ; 1: the model and the nine cards
""", """    call    chat_plan                           ; every prompt pass has a list, else it ends here
    cmp     qword [chat_mode], CHAT_INPUTS
    je      chat_inputs_only
    cmp     dword [g_resumed], 0                ; LA94: a resumed run goes on from the holder's setup
    jne     .resumed
.setup:
    mov     r15d, 1                             ; 1: the model and the nine cards
""")
sub(""".setup_done:
    mov     r15d, 8                             ; 8: the input code (the shards, the tables, the generator)
""", """.setup_done:
    cmp     qword [hold_path], 0                ; LA94 (LA79's hold): the state written, then the cards held until stopped
    je      .no_hold
    mov     r15d, 9                             ; 9: the hold's state file
    mov     rdi, [hold_path]
    call    gp10x_hold_save
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    call    gp10x_hold_wait
.no_hold:
    mov     r15d, 8                             ; 8: the input code (the shards, the tables, the generator)
""")
sub(""".usage:
    mov     edi, 2
    jmp     .exit
.fail:
""", """.hold:                                          ; LA94: --hold <state file> <first GGUF shard> <start state>
    cmp     rdi, 5
    jne     .hr_usage
    mov     rax, [rsi + 16]
    mov     [hold_path], rax
    mov     rax, [rsi + 24]
    mov     [argv1], rax
    mov     rax, [rsi + 32]
    mov     [argv2], rax                        ; (the third shard is named by the resumed run's text side)
    lea     rax, [chat_shard3]
    mov     [argv3], rax
    and     rsp, -16
    mov     edi, 2
    lea     rsi, [s_chold]
    call    chat_str
    jmp     .setup
.resume:                                        ; LA94: --resume <state file> <first GGUF shard> <the chat's arguments>
    cmp     rdi, 5
    jb      .hr_usage
    mov     rbx, rdi                            ; argc and argv, kept through gp10x_resume
    mov     rbp, rsi
    and     rsp, -16
    call    now_ms
    mov     r12, rax                            ; this run's start
    mov     eax, 32                             ; the resume's report on stderr: stdout is the reply's text alone
    mov     edi, 1                              ; (dup(1); dup2(2, 1); ... dup2(saved, 1); close(saved))
    syscall
    mov     r13, rax
    mov     eax, 33
    mov     edi, 2
    mov     esi, 1
    syscall
    mov     rdi, [rbp + 16]                     ; the holder's state
    lea     rsi, [rbp + 24]                     ; the first shard: the holder's mapping of it is taken from this path
    mov     edx, 1
    call    gp10x_resume
    mov     r14, rax
    mov     eax, 33
    mov     edi, r13d
    mov     esi, 1
    syscall
    mov     eax, 3
    mov     edi, r13d
    syscall
    test    r14, r14
    jnz     .resume_fail
    mov     [t0], r12                           ; .data/.bss are the holder's now: this run's start, no hold
    mov     qword [hold_path], 0
    mov     ecx, 4                              ; the text side on this run's arguments: <first shard> <state file>
.rscan:                                         ; <message, options> (the held state where the start state stands),
    cmp     rcx, rbx                            ; or with --inputs <first shard> <options> (no card touched)
    jae     .rrun
    mov     rax, [rbp + rcx * 8]
    cmp     word [rax], '--'
    jne     .rscan_n
    cmp     byte [rax + 2], 0
    je      .rrun                               ; "--": the rest is the message
    mov     rdx, '--inputs'
    cmp     [rax], rdx
    jne     .rscan_n
    cmp     byte [rax + 8], 0
    je      .rinputs
.rscan_n:
    inc     ecx
    jmp     .rscan
.rrun:
    mov     rax, [rbp + 16]                     ; argv[2] and argv[3] swapped: argv + 1 is then the chat's usual
    mov     rcx, [rbp + 24]                     ; command line with the state file for the start state
    mov     [rbp + 16], rcx
    mov     [rbp + 24], rax
    lea     rdi, [rbx - 1]
    lea     rsi, [rbp + 8]
    jmp     .rtext
.rinputs:
    lea     rdi, [rbx - 2]                      ; argv + 2: the first shard, then the options
    lea     rsi, [rbp + 16]
.rtext:
    call    chat_cli
    mov     [chat_mode], rax
    jmp     .args
.resumed:                                       ; (after the plan)
    mov     edi, 2
    lea     rsi, [s_cres]
    call    chat_str
    call    now_ms
    sub     rax, [t0]
    mov     rsi, rax
    mov     edi, 2
    call    chat_u64
    mov     edi, 2
    lea     rsi, [s_cms]
    call    chat_str
    jmp     .setup_done
.resume_fail:                                   ; (gp10x_resume said where)
    mov     edi, 2
    jmp     .exit
.hr_usage:
    and     rsp, -16
    mov     edi, 2
    lea     rsi, [s_chrhelp]
    call    chat_str
    mov     edi, 2
    jmp     .exit
.usage:
    mov     edi, 2
    jmp     .exit
.fail:
""")
# LA97: the chat loop (gp10x_chat --chat; p106/chat/gp10x_chat_loop.inc, gp10x_chat_conv.asm): the model loaded (or the
# cards resumed) once, then a message read from the terminal each turn, the conversation rendered, the server's cache
# decision, the prompt fed from the first position the cards do not keep, the reply streamed; then the next line
sub("""_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
""", """_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
    cmp     rdi, 2                              ; LA97: --chat <first GGUF shard> [<start state>] [options]
    jb      .not_chat
    push    rdi
    push    rsi
    mov     rdi, [rsi + 8]
    lea     rsi, [o_lchat]
    call    loop_eq
    pop     rsi
    pop     rdi
    jne     .not_chat
    and     rsp, -16
    call    loop_cli
    jmp     .args
.not_chat:
""")
sub("""    call    chat_plan                           ; every prompt pass has a list, else it ends here
""", """    call    loop_plan_first                     ; every prompt pass has a list, else it ends here (a chat plans
                                                ; each turn)
""")
sub("""    lea     rsi, [s_cms]
    call    chat_str
    mov     qword [pass_k], 0
.pass:
""", """    lea     rsi, [s_cms]
    call    chat_str
    mov     qword [pass_k], 0
    cmp     qword [loop_on], 0                  ; LA97: a chat's first turn
    je      .pass
    call    loop_turn
    test    rax, rax
    jz      .loop_end
.pass:
""")
sub(""".pass_next:
    inc     qword [pass_k]
    call    chat_next                           ; another pass?""", """.pass_next:
    call    loop_pass_done                      ; LA97: the cards' tokens; a Ctrl-C ends the reply here
    inc     qword [pass_k]
    call    chat_next                           ; another pass?""")
sub(""".all_done:
    call    chat_summary
    xor     edi, edi
    jmp     .exit
""", """.all_done:
    cmp     qword [loop_on], 0
    je      .one_done
    call    loop_reply_end                      ; LA97: the turn kept, then the next line
    call    loop_turn
    test    rax, rax
    jnz     .pass
.loop_end:
    xor     edi, edi
    jmp     .exit
.one_done:
    call    chat_summary
    xor     edi, edi
    jmp     .exit
""")
sub("""    mov     rdx, '--inputs'
    cmp     [rax], rdx
    jne     .rscan_n
""", """    cmp     dword [rax], '--ch'                 ; LA97: --chat after the resume
    jne     .rnot_chat
    cmp     dword [rax + 3], 'hat'
    je      .rchat
.rnot_chat:
    mov     rdx, '--inputs'
    cmp     [rax], rdx
    jne     .rscan_n
""")
sub(""".rinputs:
""", """.rchat:
    lea     rdi, [rbx - 2]                      ; argv + 2: (the state file,) the first shard, the options
    lea     rsi, [rbp + 16]
    call    loop_cli
    jmp     .args
.rinputs:
""")
sub("""    call    chat_piece
    mov     edi, 1
    call    chat_out
""", """    call    chat_piece
    call    loop_text                           ; LA97: a chat keeps and shows it
""")
sub("""    lea     esi, [rax * 4]
    mov     edi, 4
""", """    lea     esi, [rax * 4]
    add     esi, [loop_s0]                      ; LA97: the turn's first position fed (0 for one message)
    mov     edi, 4
""")
src = src.rstrip("\n") + "\n%include \"gp10x_chat_loop.inc\"\n"
# the single message's plan walks ahead of the run from the same place (the seams' pass_walk_begin/pass_walk_end)
sub("""    mov     [n_seq], rax
    mov     qword [pass_k], 0
.p:
""", """    mov     [n_seq], rax
    call    pass_walk_begin                     ; LA97: the walk kept: the run walks the same passes again
    mov     qword [pass_k], 0
.p:
""")
sub(""".ok:
    mov     qword [pass_k], 0
    mov     edi, 2
    lea     rsi, [s_cplan1]
""", """.ok:
    call    pass_walk_end
    mov     qword [pass_k], 0
    mov     edi, 2
    lea     rsi, [s_cplan1]
""")

open("p106/chat/gp10x_chat.asm", "w", encoding="utf-8").write(src)
print("p106/chat/gp10x_chat.asm written")
