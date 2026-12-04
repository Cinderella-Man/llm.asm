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


# LA99: the timeline (assembled only with -DTIMELINE; without it the program is unchanged): a TSC stamp (8 bytes), an
# event code (4) and an argument (4) at each step of a pass on each card, kept in a ring in .bss, no printing during
# the run; after the reply the ring goes to timeline.bin in the current folder with the TSC and CLOCK_MONOTONIC read at
# the first pass and at the end, so the stamps convert to time (p106/tools/speed/timeline.py reads it). Events:
#   1 pass start (pass)       2 its inputs made          3 card start (card)      4 its list loaded
#   5 an input written (i)    6 the hop in written       7 launch start (op)      8 its QMD written (op)
#   9 its launch pushed (op)  10 flush: submit (seq)     11 flush: the wait done  12 an operation other than a launch
#   (kind)                    13 a segment of launches submitted (op)  19 an operation done (op)
#   14 the card's last flush done
#   15 the hop out read       16 the token read          17 card end (card)       18 pass end
sub('%include "lists_kinds.inc"\n',
    '%include "lists_kinds.inc"\n'
    """
; LA99: TL code, argument (a 32-bit register, immediate or memory operand): one timeline stamp (-DTIMELINE only;
; keeps every register and the flags)
%define TL_CAP 1048576
%macro TL 2
%ifdef TIMELINE
    pushfq
    push    rax
    push    rcx
    push    rdx
    push    rbx
    mov     ecx, %2
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rdx, [tl_n]
    cmp     rdx, TL_CAP
    jae     %%full
    inc     qword [tl_n]
    shl     rdx, 4
    lea     rbx, [tl_buf]
    mov     [rbx + rdx], rax
    mov     dword [rbx + rdx + 8], %1
    mov     [rbx + rdx + 12], ecx
%%full:
    pop     rbx
    pop     rdx
    pop     rcx
    pop     rax
    popfq
%endif
%endmacro
""")
sub("""    mov     [t_pass0], rax
""", """    mov     [t_pass0], rax
%ifdef TIMELINE
    lea     rdi, [tl_hdr + 8]                   ; the first pass's TSC and clock
    call    tl_clock
%endif
""")
sub(""".pass:
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
""", """.pass:
    TL      1, [pass_k]
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
""")
sub("    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code\n",
    "    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code\n"
    "    TL      2, [pass_k]\n")
sub(".pcard:\n", ".pcard:\n    TL      3, [cur_k]\n")
sub("    mov     [shift_cur], rdx                    ; its moves to the pass's input copy and hop slot (LA76), or 0\n",
    "    mov     [shift_cur], rdx                    ; its moves to the pass's input copy and hop slot (LA76), or 0\n"
    "    TL      4, [cur_k]\n")
sub("""    call    dma_any
    inc     r12d
    jmp     .rpin_e
""", """    call    dma_any
    TL      5, r12d
    inc     r12d
    jmp     .rpin_e
""")
sub(".hop_in_done:\n", ".hop_in_done:\n    TL      6, [hop_have]\n")
sub(".launch:\n", ".launch:\n    TL      7, r12d\n")
sub("    call    gp10x_module_qmd\n", "    call    gp10x_module_qmd\n    TL      8, r12d\n")
sub("""    call    gp10x_push_launch
    mov     [pbcur], rax
""", """    call    gp10x_push_launch
    mov     [pbcur], rax
%ifdef EXPERIMENTS
.x_nopush:
    mov     rax, [pbcur]
%endif
    TL      9, r12d
""")
sub("    inc     qword [nother]\n", "    inc     qword [nother]\n    TL      12, [rbx + OP_KIND]\n")
sub(".op_next:\n", ".op_next:\n    TL      19, r12d\n")
sub(""".ops_done:
    call    flush
    mov     r14, rax
""", """.ops_done:
    call    flush
    TL      14, [cur_k]
    mov     r14, rax
""")
sub("    call    dma_any                        ; the hop's bytes as the port computed them\n",
    "    call    dma_any                        ; the hop's bytes as the port computed them\n"
    "    TL      15, [cur_rec + CR_HOUT_BYTES]\n")
sub("    call    chat_token                          ; appended, its text written, the stop decided\n",
    "    call    chat_token                          ; appended, its text written, the stop decided\n"
    "    TL      16, [n_drawn]\n")
sub(""".card_next:
    call    save_card
""", """.card_next:
    TL      17, [cur_k]
    call    save_card
""")
sub(""".pass_next:
    call    loop_pass_done""", """.pass_next:
    TL      18, [pass_k]
    call    loop_pass_done""")
sub("""    add     rdi, [pbsubo]                       ; LA99: from the first byte not yet submitted
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
""", """    add     rdi, [pbsubo]                       ; LA99: from the first byte not yet submitted
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    TL      10, [seq]
    call    gpu_submit_compute
""")
sub("    call    gpu_submit_compute                  ; (a segment: no release, no wait)\n",
    "    TL      13, r12d\n    call    gpu_submit_compute                  ; (a segment: no release, no wait)\n")
sub("    call    gpu_wait_u64\n", "    call    gpu_wait_u64\n    TL      11, [seq]\n")
sub(""".all_done:
    cmp     qword [loop_on], 0
""", """.all_done:
%ifdef TIMELINE
    call    tl_write
%endif
    cmp     qword [loop_on], 0
""")
sub("now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds\n",
    """%ifdef TIMELINE
; tl_clock(rdi = 16 bytes): the TSC, then CLOCK_MONOTONIC in ns
tl_clock:
    push    rdi
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    pop     rdi
    mov     [rdi], rax
    push    rdi
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [tl_ts]
    syscall
    pop     rdi
    mov     rax, [tl_ts]
    imul    rax, rax, 1000000000
    add     rax, [tl_ts + 8]
    mov     [rdi + 8], rax
    ret

; tl_write(): timeline.bin in the current folder: "TL99", the count, the first pass's TSC and ns, the end's, then the
; stamps (16 bytes each)
tl_write:
    lea     rdi, [tl_hdr + 24]
    call    tl_clock
    mov     dword [tl_hdr], 'TL99'
    mov     eax, [tl_n]
    mov     [tl_hdr + 4], eax
    mov     eax, 2                              ; open("timeline.bin", O_WRONLY | O_CREAT | O_TRUNC, 0644)
    lea     rdi, [tl_name]
    mov     esi, 0x241
    mov     edx, 0o644
    syscall
    test    rax, rax
    js      .ret
    mov     [tl_fd], rax
    mov     rdi, rax
    mov     eax, 1
    lea     rsi, [tl_hdr]
    mov     edx, 40
    syscall
    lea     rsi, [tl_buf]
    mov     rdx, [tl_n]
    shl     rdx, 4
.w:
    test    rdx, rdx
    jz      .close
    push    rsi
    push    rdx
    mov     rdi, [tl_fd]
    mov     eax, 1
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .close
    add     rsi, rax
    sub     rdx, rax
    jmp     .w
.close:
    mov     rdi, [tl_fd]
    mov     eax, 3
    syscall
.ret:
    ret
tl_name:    db "timeline.bin", 0
%endif

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
""")
sub("dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's\n",
    """dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's
%ifdef TIMELINE
tl_n:       resq 1                              ; LA99: the timeline's stamps so far
tl_fd:      resq 1
tl_ts:      resq 2
tl_hdr:     resq 5                              ; "TL99", count; the first pass's TSC, ns; the end's TSC, ns
tl_buf:     resb 16 * TL_CAP
%endif
""")
# LA99: the keep-alive. Nine cards take turns, so each is idle ~8/9 of a pass, and the driver then runs it at its base
# clock (1,354 MHz on rig 2 in every pass, against 1,898-1,911 MHz when busy; Miner Llama's preset holds the boost with
# GGML_CUDA_KEEPALIVE=decode). After its part of a pass each card gets one block of one thread
# (p106/kernels_src/keepalive.ptx, imported as p106/chat/keepalive.mod.asm) that polls a word in host memory and ends
# when the host writes it, which it does as the card's next part begins (while that part's inputs are copied, so the
# first launch's wait for idle does not wait for it), or after 2 s by itself. Under NVIDIA's driver only (a resumed run
# has no driver to allocate with); a card whose setup fails runs without it.
sub("extern gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, g_resumed\n",
    "extern gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, g_resumed\nextern llmod_keepalive\n")
sub("    TL      4, [cur_k]\n", "    TL      4, [cur_k]\n    call    ka_stop                             ; LA99: this card's keep-alive block ends\n")
sub(""".card_next:
    TL      17, [cur_k]
    call    save_card
""", """.card_next:
    TL      17, [cur_k]
    call    ka_start                            ; LA99: the card's keep-alive block until its next part
    call    save_card
""")
sub(""".all_done:
%ifdef TIMELINE
    call    tl_write
%endif
""", """.all_done:
    call    ka_stop_all
%ifdef TIMELINE
    call    tl_write
%endif
""")
sub("now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds\n", """%define KA_POLL     20000                       ; LA99: the keep-alive block's SM cycles between two reads of its word
%define KA_LIMIT    2000000000                  ; and the ns after which it ends by itself

; ka_start(): LA99: the current card's (cur_k) keep-alive block, after its part of a pass: the first time, its module,
; launch slot and word are made (ka_setup); then gen + 1 goes into the block's parameters and its launch is submitted
; from the record's push buffer at PB_BYTES - 0x200 (past what a pass's launches use), with no wait
ka_start:
    cmp     dword [g_resumed], 0
    jne     .ret
    push    rbx
    push    r12
    mov     r12, [cur_k]
    lea     rax, [ka_slot]
    mov     rbx, [rax + r12 * 8]
    cmp     rbx, -1
    je      .out
    test    rbx, rbx
    jnz     .go
    call    ka_setup
    cmp     rbx, -1
    je      .out
.go:
    lea     rax, [ka_gen]
    inc     dword [rax + r12 * 4]
    mov     ecx, [rax + r12 * 4]
    mov     [rbx + 0x100 + 0x140 + 8], ecx      ; gen
    mov     rdi, [pb]
    add     rdi, PB_BYTES - 0x200
    push    rdi
    push    rdi
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
    mov     rsi, rbx
    call    gp10x_push_launch
    pop     rdi
    pop     rdi
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
.out:
    pop     r12
    pop     rbx
.ret:
    ret

; ka_setup(r12 = card, selected) -> rbx = its keep-alive slot in card memory, or -1 (kept in ka_slot)
ka_setup:
    imul    rsi, r12, MR_SIZE
    lea     rax, [ka_mr]
    add     rsi, rax
    lea     rdi, [llmod_keepalive]
    call    gp10x_module_load
    test    rax, rax
    jnz     .off
    imul    rdi, r12, MR_SIZE
    lea     rax, [ka_mr]
    add     rdi, rax
    lea     rsi, [ka_name]
    call    gp10x_module_find
    test    eax, eax
    js      .off
    lea     rcx, [ka_kix]
    mov     [rcx + r12 * 4], eax
    mov     edi, 0x1000                         ; the word, in host memory the card reads
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .off
    mov     qword [rax], 0
    lea     rcx, [ka_word]
    mov     [rcx + r12 * 8], rax
    mov     edi, 0x1000                         ; the launch slot, in card memory
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .off
    mov     rbx, rax
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     eax, 1
    mov     [rsi + LP_GRID_X], eax
    mov     [rsi + LP_GRID_Y], eax
    mov     [rsi + LP_GRID_Z], eax
    mov     [rsi + LP_BLOCK_X], eax
    mov     [rsi + LP_BLOCK_Y], eax
    mov     [rsi + LP_BLOCK_Z], eax
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [rbx + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    imul    rdi, r12, MR_SIZE
    lea     rax, [ka_mr]
    add     rdi, rax
    lea     rcx, [ka_kix]
    mov     esi, [rcx + r12 * 4]
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    mov     [lp + LP_CB0_SIZE], eax
    lea     rdi, [slot_h]
    imul    rsi, r12, MR_SIZE
    lea     rax, [ka_mr]
    add     rsi, rax
    lea     rcx, [ka_kix]
    mov     edx, [rcx + r12 * 4]
    lea     rcx, [lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .off
    lea     rdi, [slot_h + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    mov     dword [slot_h + 0x100 + 0x10c], 4   ; (ptxas's 64-bit timer reads retry up to this count; CUDA fills it)
    lea     rcx, [ka_word]
    mov     rax, [rcx + r12 * 8]
    mov     [slot_h + 0x240], rax               ; word
    mov     dword [slot_h + 0x248], 0           ; gen (each launch's own)
    mov     dword [slot_h + 0x24c], KA_POLL     ; poll_cycles
    mov     qword [slot_h + 0x250], KA_LIMIT    ; limit_ns
    mov     rdi, rbx
    lea     rsi, [slot_h]
    mov     ecx, 0x258
    rep     movsb
    lea     rcx, [ka_slot]
    mov     [rcx + r12 * 8], rbx
    ret
.off:
    mov     rbx, -1
    lea     rcx, [ka_slot]
    mov     [rcx + r12 * 8], rbx
    ret
ka_name:    db "llmasm_keepalive", 0

; ka_stop(): the current card's keep-alive block told to end (its word set to its gen); clobbers rax, rcx, rdx
ka_stop:
    mov     rcx, [cur_k]
ka_stop_card:                                   ; (rcx = the card)
    cmp     dword [g_resumed], 0                ; (a resumed run starts no block)
    jne     .ret
    lea     rax, [ka_slot]
    mov     rdx, [rax + rcx * 8]
    test    rdx, rdx
    jz      .ret
    cmp     rdx, -1
    je      .ret
    lea     rax, [ka_gen]
    mov     edx, [rax + rcx * 4]
    lea     rax, [ka_word]
    mov     rax, [rax + rcx * 8]
    mov     [rax], edx
    sfence
.ret:
    ret

; ka_stop_all(): every card's keep-alive block told to end
ka_stop_all:
    xor     ecx, ecx
.c:
    push    rcx
    call    ka_stop_card
    pop     rcx
    inc     ecx
    cmp     ecx, N_CARDS
    jb      .c
    ret

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
""")
sub("dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's\n",
    """dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's
ka_mr:      resb MR_SIZE * N_CARDS              ; LA99: the keep-alive module on each card
ka_kix:     resd N_CARDS
ka_gen:     resd N_CARDS
ka_slot:    resq N_CARDS                        ; its launch slot (0: not made yet, -1: none on that card)
ka_word:    resq N_CARDS                        ; its word in host memory
""")

# LA99: the prompt's rows read ahead. A prompt pass waited 23-28 ms for its four tokens' 68 rows from the shards
# (token_embd in shard 1, per_layer_token_embd in shard 3; on rig 2 a USB stick) while the cards were idle, and the
# cards then ran ~90 ms while the CPU only waited. The prompt's tokens are known from the start, so right after a
# prompt pass's inputs are made the next pass's rows are asked of the kernel (posix_fadvise WILLNEED, which starts their
# reads and returns); that pass's own reads then find them in the page cache. The reply's tokens are not known ahead,
# but a pass's 17 rows a token are asked for all at once before they are read, so the kernel has them queued.
sub("    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code\n"
    "    TL      2, [pass_k]\n",
    "    call    chat_rows_now                       ; LA99: this pass's rows asked for all at once\n"
    "    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code\n"
    "    TL      2, [pass_k]\n"
    "    call    chat_prefetch                       ; LA99: the next prompt pass's rows asked for\n")
sub("now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds\n", """; chat_prefetch(): during a prompt pass, the next prompt pass's rows asked of the kernel; keeps rax (its result)
chat_prefetch:
    push    rax
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, [n_pass_prompt]
    jae     .ret
    lea     esi, [rax * 4]                      ; the next pass's first position
    mov     edi, 4
    call    rows_ahead
.ret:
    pop     rax
    ret

; chat_rows_now(): this pass's rows asked of the kernel all at once, before chat_pass_inputs reads them one by one
; (17 requests queued at once instead of one after another)
chat_rows_now:
    call    chat_shape
    jmp     rows_ahead

; rows_ahead(esi = the first position, edi = tokens): those tokens' rows asked of the kernel (fadvise64 WILLNEED, which
; starts their reads and returns): each one's row of token_embd and its 16 n-gram rows, as chat_pass_inputs reads them;
; positions at or past n_seq are left out
rows_ahead:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, esi
    mov     r14d, edi
    xor     ebx, ebx
.tok:
    cmp     ebx, r14d
    jae     .ret
    lea     rax, [r12 + rbx]
    cmp     rax, [n_seq]
    jae     .ret
    lea     rax, [tseq]
    lea     rcx, [r12 + rbx]
    mov     r15d, [rax + rcx * 4]               ; the token
    mov     eax, 221                            ; fadvise64(shard 1, its row of token_embd, WILLNEED)
    mov     rdi, [fd1]
    mov     esi, r15d
    imul    rsi, rsi, EMB_ROW
    mov     rcx, EMB_OFF
    add     rsi, rcx
    mov     edx, EMB_ROW
    mov     r10d, 3
    syscall
    mov     edi, r15d                           ; its n-gram rows' ids
    lea     rax, [tseq]
    lea     rcx, [r12 + rbx]
    lea     rsi, [rax + rcx * 4 - 4 * (PLE_NGRAM_N - 1)]
    lea     rdx, [ple_rec]
    lea     rcx, [pf_ids]
    call    gp10x_ple_rows
    xor     r13d, r13d
.row:
    cmp     r13d, PLE_NROWS
    jae     .next
    mov     eax, 221                            ; fadvise64(shard 3, the row of per_layer_token_embd, WILLNEED)
    mov     rdi, [fd3]
    lea     rcx, [pf_ids]
    mov     esi, [rcx + r13 * 4]
    imul    rsi, rsi, PLE_ROW
    mov     rcx, PLE_OFF
    add     rsi, rcx
    mov     edx, PLE_ROW
    mov     r10d, 3
    syscall
    inc     r13d
    jmp     .row
.next:
    inc     ebx
    jmp     .tok
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
""")
sub("ka_word:    resq N_CARDS                        ; its word in host memory\n",
    "ka_word:    resq N_CARDS                        ; its word in host memory\n"
    "pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for\n")

# LA99: every list's launch slots written once before the first pass. A list's first pass wrote every slot whole
# (~1.9 MB on nine cards at the link's ~190 MB/s: ~10 ms, five times in r15's run, in the prompt's first, second and
# last pass and the reply's first two); now the run's setup does it, as a CUDA program's warm-up and graph captures do,
# and a pass writes only what its own pointers change. The pass loop's operations are walked for every record with
# warm_only set: each launch's slot built and written, nothing pushed, no copy made.
sub("""    jnz     .fail
    call    now_ms
    mov     [t_pass0], rax
""", """    jnz     .fail
    xor     ebx, ebx                            ; LA99: every card's keep-alive block started now, so the cards are at
.ka_all:                                        ; their boost clock when the prompt's first pass comes (as Miner
    mov     [cur_r], rbx                        ; Llama's request and idle modes do; the clock takes a few hundred ms
    call    load_card                           ; to come up)
    call    ka_start
    inc     ebx
    cmp     ebx, N_CARDS
    jb      .ka_all
    mov     r15d, 5                             ; LA99: every record's launch slots written (warm_only)
    mov     qword [warm_r], 0
.warm_rec:
    mov     rax, [warm_r]
    cmp     rax, N_REC
    jae     .warm_done
    mov     [cur_r], rax
    call    load_card
    mov     qword [shift_cur], 0
    mov     dword [warm_only], 1
    xor     r12d, r12d
    jmp     .op
.warm_next:
    mov     dword [warm_only], 0
    call    save_card
    inc     qword [warm_r]
    jmp     .warm_rec
.warm_done:
    call    now_ms
    mov     [t_pass0], rax
""")
sub("    call    flush                               ; the launches before it are done\n",
    "    cmp     dword [warm_only], 0                ; LA99: the warm-up makes no copy\n"
    "    jne     .op_next\n"
    "    call    flush                               ; the launches before it are done\n")
sub("    call    slot_write                          ; LA99: to the card, the bytes that changed\n",
    "    call    slot_write                          ; LA99: to the card, the bytes that changed\n"
    "    cmp     dword [warm_only], 0                ; LA99: the warm-up pushes nothing\n"
    "    jne     .op_next\n")
sub(".ops_done:\n", ".ops_done:\n    cmp     dword [warm_only], 0\n    jne     .warm_next\n")
sub("pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for\n",
    "pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for\n"
    "warm_r:     resq 1                              ; LA99: the warm-up's record\n"
    "warm_only:  resd 2                              ; LA99: 1 while the warm-up walks a record\n")

# LA99: a card's inputs and its hop in as one batch on the copy engine. Each of a card's 7 to 9 inputs and its hop in
# was its own copy, waited for (about 10 us each beyond its bytes); now each is staged at its own place in the staging
# buffer (from CB_OFF) and queued (cb_add), and the batch goes to the card's copy engine as one push buffer with one
# semaphore release, waited for once before the card's first launch (cb_go). A resumed run (copies by the CPU) copies
# each at once, as before.
sub("""    mov     rdi, [stage]
    mov     rcx, [rbx + 16]
    rep     movsb
    sfence
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rdi, rax
    mov     rsi, [stage]
    mov     rdx, [rbx + 16]
    call    dma_any
    TL      5, r12d
""", """    mov     rdi, [stage]                        ; LA99: staged at its own place, queued (cb_add)
    add     rdi, CB_OFF
    add     rdi, [cb_off]
    mov     rcx, [rbx + 16]
    rep     movsb
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rdi, rax
    mov     rsi, [stage]
    add     rsi, CB_OFF
    add     rsi, [cb_off]
    mov     rdx, [rbx + 16]
    call    cb_add
    TL      5, r12d
""")
sub(""".hop_write:
    mov     rdi, [stage]                        ; the port's bytes, over Miner Llama's
    lea     rsi, [hopbuf]
    mov     rcx, [hop_have]
    rep     movsb
    sfence
    mov     rdi, r13
    mov     rsi, [stage]
    mov     rdx, [hop_have]
    call    dma_any
    jmp     .hop_in_done
""", """.hop_write:
    mov     rdi, [stage]                        ; the port's bytes, over Miner Llama's (LA99: queued with the inputs)
    add     rdi, CB_OFF
    add     rdi, [cb_off]
    lea     rsi, [hopbuf]
    mov     rcx, [hop_have]
    rep     movsb
    mov     rdi, r13
    mov     rsi, [stage]
    add     rsi, CB_OFF
    add     rsi, [cb_off]
    mov     rdx, [hop_have]
    call    cb_add
    jmp     .hop_in_done
""")
sub(""".hop_in_done:
    TL      6, [hop_have]
""", """.hop_in_done:
    call    cb_go                               ; LA99: the card's inputs and hop in, one batch, waited for
    TL      6, [hop_have]
""")
sub("%define SEG_BYTES   24                          ; LA99: the push buffer submitted after every launch (its 24 bytes)\n",
    "%define SEG_BYTES   24                          ; LA99: the push buffer submitted after every launch (its 24 bytes)\n"
    "%define CB_OFF      0x100000                    ; LA99: where a card's batch is staged in its staging buffer\n"
    "%define CB_MAX      32                          ; and how many copies a batch holds\n")
sub("now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds\n", """; cb_add(rdi = destination on the card, rsi = source in the staging buffer, rdx = bytes): queued for cb_go (cb_off moves
; past it, to a 256-byte step); in a resumed run, or with the queue full, copied at once (dma_any)
cb_add:
    cmp     dword [g_resumed], 0
    jne     .now
    mov     rax, [cb_n]
    cmp     rax, CB_MAX
    jae     .now
    imul    rax, rax, 24
    lea     rcx, [cb_tab]
    add     rax, rcx
    mov     [rax], rdi
    mov     [rax + 8], rsi
    mov     [rax + 16], rdx
    inc     qword [cb_n]
    lea     rax, [rdx + 0xff]
    and     rax, -0x100
    add     [cb_off], rax
    ret
.now:
    sfence
    jmp     dma_any

; cb_go(): the queued copies on the selected card's copy engine, one push buffer (the one gpu_dma_copy uses) with one
; semaphore release after them, waited for; the queue emptied
cb_go:
    cmp     qword [cb_n], 0
    je      .empty
    sfence
    push    rbx
    push    r12
    push    r13
    mov     rax, [g_gpu_cur]
    mov     rbx, [rax + GPU_INIT_PB_VA]         ; the push buffer at +0, the semaphore at +0x8000
    mov     rdi, rbx
    xor     r12d, r12d
    lea     r13, [cb_tab]
.c:
    cmp     r12, [cb_n]
    jae     .rel
    mov     rsi, [r13]
    mov     rdx, [r13 + 8]
    mov     ecx, [r13 + 16]
    call    gp10x_push_copy
    mov     rdi, rax
    add     r13, 24
    inc     r12
    jmp     .c
.rel:
    mov     rax, [g_gpu_cur]
    inc     qword [rax + GPU_SEM_SEQ]
    mov     r12, [rax + GPU_SEM_SEQ]
    lea     rsi, [rbx + 0x8000]
    mov     edx, r12d
    call    gp10x_push_sem_release
    sub     rax, rbx
    shr     rax, 2
    mov     rsi, rax
    mov     rdi, rbx
    call    gpu_submit_copy
    lea     rdi, [rbx + 0x8000]
    mov     rsi, r12
    call    gpu_wait_u64
    pop     r13
    pop     r12
    pop     rbx
.empty:
    mov     qword [cb_n], 0
    mov     qword [cb_off], 0
    ret

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
""")
sub("extern llmod_keepalive\n", "extern llmod_keepalive, gp10x_push_copy\n")
sub("pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for\n",
    "pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for\n"
    "cb_n:       resq 1                              ; LA99: the copies queued for cb_go\n"
    "cb_off:     resq 1                              ; and where the next is staged (from CB_OFF)\n"
    "cb_tab:     resq 3 * CB_MAX                     ; destination, source, bytes\n")

# LA99: experiments (assembled only with -DEXPERIMENTS, for measuring; never in a release build): the environment
# variable LA99X holds one character per reply pass (the first reply pass first; past its end, '0'), each naming what
# that pass's launches leave out, so one run's timeline compares them all:
#   0 nothing (as built)   1 no wait for idle between launches (not correct: the upper bound of overlapping them)
#   2 no texture-data cache invalidation (2026-12-04: with the shader-data one off too, a pass hung: some kernel polls)
#   c no shader-data cache invalidation                   3 no release semaphore after each launch
#   4 3, and no FE system membar before the release      5 CTA-completion membar L1_MEMBAR instead of L1_SYSMEMBAR
#   6 CTA-completion membar L1_NONE                        7 no segments (the push buffer only at a flush)
#   8 a segment after every launch                        9 4 + 5            a 1 + 9            b 4 + 6
#   q chained launches: each launch followed by another names it as its dependent grid (QMD 2.1's
#     DEPENDENT_QMD_SCHEDULE_ENABLE, _TYPE grid, _POINTER), so the card starts it when the first ends; only a chain's
#     first launch is pushed, and the push buffer goes to the card only at a flush (the chain is whole by then)
#   r q and p
#   p a profile: each launch's release semaphore written in four words (its payload and the card's ns timestamp when
#     the kernel ends) to host memory, put in the timeline after the card's part (events 20: the card's ns, op;
#     21: the kernel's index in the record, op)
# A flush that waits more than 3 s writes the timeline and exits with 5 (so an experiment that hangs a card is seen).
sub("_start:\n    mov     rdi, [rsp]\n", """_start:
%ifdef EXPERIMENTS
    mov     rax, [rsp]                          ; LA99X from the environment
    lea     rsi, [rsp + rax * 8 + 16]
.x_env:
    mov     rdi, [rsi]
    test    rdi, rdi
    jz      .x_env_done
    add     rsi, 8
    cmp     dword [rdi], 'LA99'
    jne     .x_env
    cmp     word [rdi + 4], 'X='
    jne     .x_env
    add     rdi, 6
    mov     [exp_str], rdi
.x_env_done:
%endif
    mov     rdi, [rsp]
""")
sub(""".pass:
    TL      1, [pass_k]
""", """.pass:
    TL      1, [pass_k]
%ifdef EXPERIMENTS
    call    exp_pick
%endif
""")
sub("""    mov     rdi, [pbcur]
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
""", """    mov     rdi, [pbcur]
%ifdef EXPERIMENTS
    test    dword [exp_flags], 2048             ; chained: a launch after a launch is started by the card itself
    jz      .x_head
    test    r12, r12
    jz      .x_head
    cmp     dword [rbx - 64 + OP_KIND], 0
    je      .x_nopush
.x_head:
    test    dword [exp_flags], 1
    jnz     .x_nowfi
%endif
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
%ifdef EXPERIMENTS
.x_nowfi:
%endif
""")
sub("    call    slot_write                          ; LA99: to the card, the bytes that changed\n",
    "%ifdef EXPERIMENTS\n    call    exp_qmd\n%endif\n"
    "    call    slot_write                          ; LA99: to the card, the bytes that changed\n")
sub("""    cmp     rdx, SEG_BYTES
    jb      .seg_done
""", """%ifdef EXPERIMENTS
    test    dword [exp_flags], 32
    jnz     .seg_done
    test    dword [exp_flags], 64
    jnz     .x_seg_now
%endif
    cmp     rdx, SEG_BYTES
    jb      .seg_done
%ifdef EXPERIMENTS
.x_seg_now:
%endif
""")
sub("now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds\n", """%ifdef EXPERIMENTS
; exp_pick(): exp_flags for pass pass_k from LA99X (the prompt's passes: 0)
exp_pick:
    mov     dword [exp_flags], 0
    mov     rax, [pass_k]
    sub     rax, [n_pass_prompt]
    jb      .ret
    mov     rsi, [exp_str]
    test    rsi, rsi
    jz      .ret
.f:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    test    rax, rax
    jz      .got
    inc     rsi
    dec     rax
    jmp     .f
.got:
    lea     edx, [rcx - '0']
    cmp     edx, 9
    jbe     .tab
    lea     edx, [rcx - 'a' + 10]
    cmp     edx, 35
    ja      .ret
.tab:
    lea     rsi, [exp_tab]
    mov     eax, [rsi + rdx * 4]
    mov     [exp_flags], eax
.ret:
    ret
exp_tab:    dd 0, 1, 2, 4, 4 | 8, 16, 128, 32, 64, 4 | 8 | 16, 1 | 4 | 8 | 16, 4 | 8 | 128, 256
            dd 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0                 ; d .. o
            dd 512                                                ; p
            dd 2048 | 32                                          ; q
            dd 2048 | 32 | 512                                    ; r: q with the profile
            dd 0, 0, 0, 0, 0, 0, 0, 0                             ; s .. z

; exp_qmd(): slot_h's QMD as exp_flags says (field positions from qmd_v02_01.inc: dword, shift, width)
exp_qmd:
    mov     eax, [exp_flags]
    lea     rdi, [slot_h]
    test    eax, 2
    jz      .a
    and     dword [rdi + 5 * 4], ~(1 << 28)     ; INVALIDATE_TEXTURE_DATA_CACHE 5,28
.a:
    test    eax, 256
    jz      .a2
    and     dword [rdi + 5 * 4], ~(1 << 29)     ; INVALIDATE_SHADER_DATA_CACHE 5,29
.a2:
    test    eax, 4
    jz      .b
    and     dword [rdi + 4 * 4], ~(1 << 10)     ; SEMAPHORE_RELEASE_ENABLE0 4,10
.b:
    test    eax, 8
    jz      .c
    and     dword [rdi + 11 * 4], ~(1 << 14)    ; RELEASE_MEMBAR_TYPE 11,14: FE_NONE
.c:
    test    eax, 16
    jz      .d
    or      dword [rdi + 11 * 4], 3 << 16       ; CWD_MEMBAR_TYPE 11,16,2: L1_MEMBAR (3)
.d:
    test    eax, 128
    jz      .e
    and     dword [rdi + 11 * 4], ~(3 << 16)    ; CWD_MEMBAR_TYPE: L1_NONE (0)
.e:
    test    eax, 2048
    jz      .e2
    lea     rcx, [r12 + 1]
    cmp     rcx, [cur_rec + CR_NOPS]
    jae     .e2
    cmp     dword [rbx + 64 + OP_KIND], 0       ; the next operation a launch: it is this one's dependent grid
    jne     .e2
    or      dword [rdi + 4 * 4], (1 << 13) | (1 << 14)  ; DEPENDENT_QMD_SCHEDULE_ENABLE 4,13; _TYPE 4,14: GRID (1)
    shl     rcx, 12
    add     rcx, [cmd]                          ; its slot (QMD at +0)
    shr     rcx, 8
    mov     [rdi + 15 * 4], ecx                 ; DEPENDENT_QMD_POINTER 15: address >> 8
    mov     eax, [exp_flags]
.e2:
    test    eax, 512
    jz      .ret
    mov     rcx, [cur_k]
    lea     rdx, [prof_va]
    mov     rdx, [rdx + rcx * 8]
    test    rdx, rdx
    jnz     .have
    push    rdi
    push    rcx
    mov     edi, 16 * 4096                      ; this card's profile: 16 bytes an operation, in host memory
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    pop     rcx
    pop     rdi
    test    rax, rax
    jz      .ret
    mov     rdx, rax
    lea     rax, [prof_va]
    mov     [rax + rcx * 8], rdx
.have:
    cmp     r12, 4096
    jae     .ret
    mov     rax, r12
    shl     rax, 4
    add     rdx, rax                            ; the operation's 16 bytes
    mov     dword [rdx], 0
    mov     [rdi + 23 * 4], edx                 ; RELEASE0_ADDRESS_LOWER 23
    shr     rdx, 32
    and     edx, 0xff
    mov     [rdi + 24 * 4], edx                 ; RELEASE0_ADDRESS_UPPER 24,0,8; STRUCTURE_SIZE 24,31 = FOUR_WORDS (0)
    lea     eax, [r12 + 1]
    mov     [rdi + 25 * 4], eax                 ; RELEASE0_PAYLOAD 25: the operation + 1
    or      dword [rdi + 4 * 4], 1 << 10        ; SEMAPHORE_RELEASE_ENABLE0 4,10
.ret:
    ret

; exp_prof_out(): after a profiled card's part, each launch's GPU end time and kernel into the timeline (20, 21)
exp_prof_out:
    test    dword [exp_flags], 512
    jz      .ret
%ifdef TIMELINE
    push    rbx
    push    r12
    mov     rcx, [cur_k]
    lea     rdx, [prof_va]
    mov     rbx, [rdx + rcx * 8]
    test    rbx, rbx
    jz      .out
    xor     r12d, r12d
.op:
    cmp     r12, [cur_rec + CR_NOPS]
    jae     .out
    cmp     r12, 4096
    jae     .out
    mov     rax, r12
    shl     rax, 4
    lea     eax, [r12 + 1]
    mov     rcx, r12
    shl     rcx, 4
    cmp     [rbx + rcx], eax
    jne     .next
    mov     rdx, [tl_n]
    add     rdx, 2
    cmp     rdx, TL_CAP
    ja      .out
    mov     rdx, [tl_n]
    shl     rdx, 4
    lea     rax, [tl_buf]
    add     rdx, rax
    mov     rax, [rbx + rcx + 8]                ; the card's ns when the kernel ended
    mov     [rdx], rax
    mov     dword [rdx + 8], 20
    mov     [rdx + 12], r12d
    mov     rax, r12
    shl     rax, 6
    add     rax, [cur_rec + CR_OPS]
    mov     eax, [rax + OP_KIDX]
    mov     [rdx + 16], rax
    mov     dword [rdx + 24], 21
    mov     [rdx + 28], r12d
    add     qword [tl_n], 2
    mov     dword [rbx + rcx], 0
.next:
    inc     r12d
    jmp     .op
.out:
    pop     r12
    pop     rbx
%endif
.ret:
    ret

; exp_wait(rdi = semaphore, rsi = value): gpu_wait_u64 that gives up after 3 s: the timeline written, exit 5
exp_wait:
    push    rbx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rbx, rax
.l:
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .ok
    pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, rbx
    mov     rcx, 5400000000
    cmp     rax, rcx
    jb      .l
%ifdef TIMELINE
    call    tl_write
%endif
    mov     edi, 5
    mov     eax, 231
    syscall
.ok:
    pop     rbx
    ret
%endif

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
""")
sub("    call    gpu_wait_u64\n    TL      11, [seq]\n",
    "%ifdef EXPERIMENTS\n    call    exp_wait\n%else\n    call    gpu_wait_u64\n%endif\n    TL      11, [seq]\n")
sub("""    call    ka_start                            ; LA99: the card's keep-alive block until its next part
""", """%ifdef EXPERIMENTS
    call    exp_prof_out
%endif
    call    ka_start                            ; LA99: the card's keep-alive block until its next part
""")
sub("""%ifdef TIMELINE
tl_n:       resq 1                              ; LA99: the timeline's stamps so far
""", """%ifdef EXPERIMENTS
exp_str:    resq 1                              ; LA99X, or 0
exp_flags:  resd 2
prof_va:    resq N_CARDS                        ; LA99X p: each card's profile buffer
%endif
%ifdef TIMELINE
tl_n:       resq 1                              ; LA99: the timeline's stamps so far
""")

# LA81: a resumed run's copies on the cards' copy engines again, and its keep-alive blocks. gp10x_resume gives each card
# a copy area in card memory (the holder allocates it in gp10x_hold_save; the resume makes it the card's GPU_INIT_PB_VA:
# the push buffer and semaphore every copy here uses, and bounce buffers), and dma_any copies on the copy engine through
# it (g_copy_cpu = 1 only when a card has none). So after a resume: a card's inputs and hop in are staged in its copy
# area (dma_stage) and go as one batch as before (cb_go); 2-D copies go on the copy engine (ce_copy2d); the keep-alive
# block is made by the holder for every card before the state is written (its word in card memory now, so a resumed
# process reaches it) and started and stopped as in a run under the driver (LA108).
sub("extern llmod_keepalive, gp10x_push_copy\n", "extern llmod_keepalive, gp10x_push_copy\nextern g_copy_cpu, dma_stage\n")
sub("    cmp     dword [g_resumed], 0                ; LA99: on the copy engine, unless the copies are the CPU's\n",
    "    cmp     dword [g_copy_cpu], 0               ; LA99: on the copy engine, unless the copies are the CPU's (LA81)\n")
sub("""; cb_add(rdi = destination on the card, rsi = source in the staging buffer, rdx = bytes): queued for cb_go (cb_off moves
; past it, to a 256-byte step); in a resumed run, or with the queue full, copied at once (dma_any)
cb_add:
    cmp     dword [g_resumed], 0
    jne     .now
    mov     rax, [cb_n]
    cmp     rax, CB_MAX
    jae     .now
    imul    rax, rax, 24
""", """; cb_add(rdi = destination on the card, rsi = source in the staging buffer, rdx = bytes): queued for cb_go (cb_off moves
; past it, to a 256-byte step); in a resumed run first staged at the same offset in the card's copy area (LA81:
; dma_stage, card memory its copy engine reads) and queued from there; with the queue full, or no copy area, copied at
; once (dma_any)
cb_add:
    mov     rax, [cb_n]
    cmp     rax, CB_MAX
    jae     .now
    cmp     dword [g_resumed], 0
    je      .q
    push    rcx
    mov     rcx, [cb_off]
    call    dma_stage
    pop     rcx
    test    rax, rax
    jz      .now
    mov     rsi, rax
    mov     rax, [cb_n]
.q:
    imul    rax, rax, 24
""")
sub("""ka_start:
    cmp     dword [g_resumed], 0
    jne     .ret
    push    rbx
    push    r12
    mov     r12, [cur_k]
    lea     rax, [ka_slot]
    mov     rbx, [rax + r12 * 8]
    cmp     rbx, -1
    je      .out
    test    rbx, rbx
    jnz     .go
    call    ka_setup
""", """ka_start:
    push    rbx
    push    r12
    mov     r12, [cur_k]
    lea     rax, [ka_slot]
    mov     rbx, [rax + r12 * 8]
    cmp     rbx, -1
    je      .out
    test    rbx, rbx
    jnz     .go
    cmp     dword [g_resumed], 0                ; LA81: a resumed run starts the blocks the holder made, and makes none
    jne     .out
    call    ka_setup
""")
sub("""    je      .out
.go:
    lea     rax, [ka_gen]
    inc     dword [rax + r12 * 4]
""", """    je      .out
.go:
    lea     rax, [ka_gen]
    cmp     dword [rax + r12 * 4], 0            ; LA81: this process's first block on the card: the word back to 0 (a
    jne     .gen                                ; resumed process starts again at gen 0, while the word in card memory
    lea     rcx, [ka_word]                      ; keeps what an earlier process wrote)
    mov     rcx, [rcx + r12 * 8]
    mov     dword [rcx], 0
.gen:
    inc     dword [rax + r12 * 4]
""")
sub("""    mov     edi, 0x1000                         ; the word, in host memory the card reads
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
""", """    mov     edi, 0x1000                         ; the word, in card memory (LA81: a resumed process reaches it too)
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC
""")
sub("""ka_stop_card:                                   ; (rcx = the card)
    cmp     dword [g_resumed], 0                ; (a resumed run starts no block)
    jne     .ret
    lea     rax, [ka_slot]
""", """ka_stop_card:                                   ; (rcx = the card)
    lea     rax, [ka_slot]
""")
sub("""    je      .no_hold
    mov     r15d, 9                             ; 9: the hold's state file
""", """    je      .no_hold
    mov     qword [cur_r], 0                    ; LA81: each card's keep-alive block made (its module, launch slot and
.ka_hold:                                       ; word in card memory) before the state is written: a resumed run
    call    load_card                           ; starts it as a run under the driver does
    mov     r12, [cur_k]
    call    ka_setup
    mov     rax, [cur_r]
    inc     rax
    mov     [cur_r], rax
    cmp     rax, N_CARDS
    jb      .ka_hold
    mov     r15d, 9                             ; 9: the hold's state file
""")
open("p106/chat/gp10x_chat.asm", "w", encoding="utf-8").write(src)
print("p106/chat/gp10x_chat.asm written")
