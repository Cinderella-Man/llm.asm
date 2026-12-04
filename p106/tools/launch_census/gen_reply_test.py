#!/usr/bin/env python3
"""gp10x_reply_test.asm from gp10x_prompt_test.asm (LA58, the reply): the prompt on the nine cards as the prompt test
runs it, then the reply's 1-token passes in a loop, each pass's token (card 8's draw) fed back as the next pass's
input, until the request's reply length; the tokens printed beside Miner Llama's.

Each card has five records (rig/build_reply.sh: prefixes c, m, l as the prompt test; r<k> the list of the census's
window 4, the reply's first 1-token pass; s<k> window 5's, its third, which every later reply pass runs: the reply's
passes run the same launches, census r13, but for which of the server's rotating input copies they read).

The prompt's inputs are files (prompt_inputs.py), as in the prompt test. The reply's cannot be: its tokens are the
port's own draws. So before each reply pass the test makes them itself, with the port's input code:
- the token's embedding: its row of token_embd (Q3_K, shard 1) read from the file and dequantized (gp10x_q3k_rows);
- its n-gram rows: the 16 row ids from it and its two predecessors (gp10x_ple_rows), each row of per_layer_token_embd
  (IQ4_NL, shard 3) read from the file, dequantized (gp10x_iq4nl_rows);
- the positions, cache rows, pool ranges and the pool tables' update (gp10x_pass_small, its host copy of the tables
  brought there by the warm-up's and the prompt's passes at the start);
- the sampler's draw: the next of the request's std::mt19937 (gp10x_uniform; the prompt's last pass took the first);
- the constants (zeros) as the census uploaded them.
Each goes where the record's own pass uploaded it (prompt_inputs.py --reply: its place and kind), and each card's
inputs of each reply pass are also written to <snapshot folder>/../reply_in/p<pass>_c<card>.bin, for the desk check
against Miner Llama's uploads (reply_check.py).

Compared with Miner Llama's "after" dumps: the prompt's first, second and last pass, the reply's first and third (a
dump that is absent is skipped, and counted).

The hold and the resume (LA79, gp10x_resume.asm): the launch slots and command buffers are in card memory, so nothing
on the cards reads the computer's memory after the setup; with --hold the test writes its state at .setup_done (the
model loaded, the modules, every record's buffers filled) to the state file and holds the cards until stopped; the same
binary with --resume, while the holder holds (or after the switch), re-makes its state from the file and the cards and
goes on from .setup_done, every copy by the CPU (dma_any), no buffer compared.

  gp10x_reply_test <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v] [--hold <state file>]
  gp10x_reply_test --resume <state file> <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v]

Run from the fork's root; rewrites p106/tests/load/gp10x_reply_test.asm. With --fresh it writes
p106/tests/load/gp10x_reply_fresh_test.asm instead: the same test from the port's own start state (LA86, gen_fresh.py).

  python3 -I p106/tools/launch_census/gen_reply_test.py [--fresh]
"""
import os
import sys

N_REC = 45
PX = ["c", "m", "l", "r", "s"]
src = open("p106/tests/load/gp10x_prompt_test.asm", encoding="utf-8").read()


def sub(old, new, count=1):
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} of:\n{old}\nfound {n}")
    src = src.replace(old, new)


i0 = src.index("bits 64")
src = """; ============================================================================
; gp10x_reply_test.asm - a whole reply of Flash-Next on the nine cards (LA58): the prompt fed 4 tokens a pass from Miner
; Llama's state before it, as gp10x_prompt_test.asm runs it, then the reply's 1-token passes, each fed the token card 8
; drew in the pass before, until the request's reply length. Five launch lists a card, from the five snapshot windows
; of one census run: the prompt's first, second and last pass, the reply's first and third 1-token pass (the list every
; later reply pass runs).
; - The prompt's inputs: files from prompt_inputs.py, as in the prompt test.
; - The reply's inputs, made by the port's own input code at run time from the tokens it draws: the token's embedding
;   and n-gram rows (read from the GGUF's shards 1 and 3, dequantized), the positions, cache rows, pool ranges and
;   pool tables' update, the sampler's draw; each card's also written to <snapshot>/../reply_in/p<pass>_c<card>.bin.
; - After the prompt's first, second and last pass and the reply's first and third every buffer is compared with
;   Miner Llama's after that pass; after the prompt's last pass and every reply pass card 8's results are printed and
;   its first (the token drawn) is fed back.
;
;   gp10x_reply_test <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v]
;
; Prints the compared passes' buffers, card 8's results, each reply token beside Miner Llama's, the whole reply both
; ways and how many tokens agree from the start; then the prompt test's verdict on the compared buffers (exit 0 when
; all are Miner Llama's, 1 when some differ, as they do with the port's own router); exit 2 when a step fails.
; GENERATED from gp10x_prompt_test.asm (p106/tools/launch_census/gen_reply_test.py); the lists come from
; rig/build_reply.sh, the inputs and the reply's input table from prompt_inputs.py --reply (prompt_inputs.inc).
; ============================================================================
""" + src[i0:]

sub('%include "prompt_inputs.inc"\n', "".join(f'%include "{p}{k}.inc"\n' for p in PX[3:] for k in range(9)) +
    '%include "prompt_inputs.inc"\n')
sub("extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base\n",
    "extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base\n"
    "extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform\n")
sub("%define N_REC       27                          ; three records a card: the first, a middle and the last pass\n",
    f"%define N_REC       {N_REC}                          ; five records a card: the prompt's first, a middle and "
    "its last pass,\n                                                ; the reply's first and a later pass\n"
    "%define PS_CAP_ROWS 32832                       ; the pool tables' rows, kpool_pad(32,768) (gp10x_inputs.asm)\n"
    "%define K_CONST     7                           ; a reply input's kinds (prompt_inputs.py): 0 the embedding, 1 the\n"
    "                                                ; n-gram rows, 2 positions, 3 cache rows, 4 pool ranges, 5 the pool\n"
    "                                                ; tables' update, 6 the sampler's draw, 7 constant bytes\n")
sub("".join(f"    CARD l{k}, L{k}, {k}\n" for k in range(9)),
    "".join(f"    CARD l{k}, L{k}, {k}\n" for k in range(9)) +
    "".join(f"    CARD {p}{k}, {p.upper()}{k}, {k}\n" for p in PX[3:] for k in range(9)))

# strings
sub('s_pass_bad2: db " hops differ from Miner Llama\'s", 10, 0\n',
    's_pass_bad2: db " hops differ from Miner Llama\'s", 10, 0\n'
    's_rtok1:    db "reply token ", 0\n'
    's_rtok2:    db ": the port ", 0\n'
    's_rtok3:    db ", Miner Llama ", 0\n'
    's_rsame:    db ", the same", 10, 0\n'
    's_rdiff:    db ", DIFFERENT", 10, 0\n'
    "s_rport:    db \"reply, the port's tokens:  \", 0\n"
    "s_rml:      db \"reply, Miner Llama's:      \", 0\n"
    's_ragree1:  db "reply: the first ", 0\n'
    's_ragree2:  db " tokens as Miner Llama\'s", 10, 0\n'
    's_rfail:    db "the reply\'s input code failed at reply pass ", 0\n'
    "section .data\n"
    'rin_path:   db "../reply_in/p00_c0.bin", 0         ; in the snapshot folder; digits at 13, 14 and 17\n'
    "section .rodata\n")

# the reply's state
sub("hopbuf:     resb HOPBUF\n",
    "hopbuf:     resb HOPBUF\n"
    "argv3:      resq 1\n"
    "fd1:        resq 1                              ; shard 1 (token_embd), shard 3 (per_layer_token_embd)\n"
    "fd3:        resq 1\n"
    "tseq:       resd N_PROMPT + N_REPLY + 8         ; the tokens: the prompt's, then the reply's as drawn\n"
    "n_seq:      resq 1\n"
    "res_i:      resq 1                              ; card 8's results: which one\n"
    "ps:         resq 5                              ; gp10x_pass_small's state (PS) and out record (PO)\n"
    "po:         resq 4\n"
    "ps_cells:   resd PS_CAP_ROWS\n"
    "ps_idxs:    resd PS_CAP_ROWS * 4\n"
    "ps_chg:     resd PS_CAP_ROWS\n"
    "pos_b:      resd 64\n"
    "row_b:      resq 16\n"
    "rng_b:      resd 32\n"
    "kp_b:       resd 65536\n"
    "kp_n:       resq 1\n"
    "mt:         resb 2560                           ; the sampler's std::mt19937 (gp10x_rng.asm: 2,504 bytes)\n"
    "draw_f:     resd 4\n"
    "emb_raw:    resb EMB_ROW + 64\n"
    "ple_ids:    resd 64\n"
    "alignb 16\n"
    "emb_f:      resd EMB_BLOCKS * 256\n"
    "ple_raw:    resb PLE_NROWS * PLE_ROW + 64\n"
    "alignb 16\n"
    "ple_f:      resd PLE_NROWS * PLE_BLOCKS * 32\n"
    "shift_cur:  resq 1                              ; LA76: this pass and card's copy and slot ranges, or 0\n"
    "rin_len:    resq 1\n"
    "rin_buf:    resb 65536                          ; a card's reply inputs, as uploaded, for reply_in/\n")

# arguments: the third shard
sub("""    mov     rax, [rsp]
    cmp     rax, 3
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    cmp     rax, 4
    jb      .quiet
    mov     rcx, [rsp + 32]
""", """    mov     rax, [rsp]
    cmp     rax, 4
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    mov     rcx, [rsp + 32]
    mov     [argv3], rcx
    cmp     rax, 5
    jb      .quiet
    mov     rcx, [rsp + 40]
""")

# the reply's input code set up after the records
sub(""".setup_done:
    mov     qword [pass_k], 0
""", """.setup_done:
    mov     r15d, 8                             ; 8: the reply's input code (the shards, the tables, the generator)
    call    reply_setup
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     qword [pass_k], 0
""")

# the compared passes: the census's five windows
sub("""    mov     rax, [pass_k]                       ; compared: the first, the second and the last pass
    xor     ecx, ecx
    cmp     rax, 1
    jbe     .pass_cmp
    inc     rax
    cmp     rax, N_PASS
    jne     .pass_nocmp
""", """    mov     rax, [pass_k]                       ; compared: the prompt's first, second and last pass, the reply's
    xor     ecx, ecx                            ; first and third (the census's five windows)
    cmp     rax, 1
    jbe     .pass_cmp
    cmp     rax, N_PASS - 1
    je      .pass_cmp
    cmp     rax, N_PASS
    je      .pass_cmp
    cmp     rax, N_PASS + 2
    jne     .pass_nocmp
""")
# a reply pass: its inputs made first
sub(""".pass_nocmp:
    mov     [cmp_pass], rcx
.pcard:
""", """.pass_nocmp:
    mov     [cmp_pass], rcx
    cmp     qword [pass_k], N_PASS
    jb      .pcard
    call    reply_inputs                        ; the reply: the last token drawn, its inputs made
    test    rax, rax
    jz      .pcard
    lea     rdi, [s_rfail]
    call    sys_write_str
    mov     rdi, [pass_k]
    sub     rdi, N_PASS - 1
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 2
    jmp     .exit
.pcard:
""")
sub("""    xor     eax, eax                            ; the record: the first pass's, the middle passes', the last pass's
    cmp     qword [pass_k], 0
    je      .pcard_w
    mov     eax, 1
    mov     rcx, [pass_k]
    inc     rcx
    cmp     rcx, N_PASS
    jne     .pcard_w
    mov     eax, 2
.pcard_w:
""", """    xor     eax, eax                            ; the record: the prompt's first pass's, its middle passes', its
    mov     rcx, [pass_k]                       ; last pass's; the reply's first pass's, its later passes'
    test    rcx, rcx
    jz      .pcard_w
    mov     eax, 1
    cmp     rcx, N_PASS - 1
    jb      .pcard_w
    mov     eax, 2
    je      .pcard_w
    mov     eax, 3
    cmp     rcx, N_PASS
    je      .pcard_w
    mov     eax, 4
.pcard_w:
""")
# the reply's inputs onto the card
sub("""    call    load_card
    xor     r12d, r12d
.pin:
""", """    call    load_card
    mov     qword [shift_cur], 0                ; LA76: a prompt pass's input copies and hop slot, as the census had them
    mov     rax, [pass_k]
    cmp     rax, N_PASS
    jae     .shift_set
    imul    rax, rax, N_CARDS
    add     rax, [cur_k]
    lea     rcx, [shift_tabs]
    mov     rax, [rcx + rax * 8]
    mov     [shift_cur], rax
.shift_set:
    xor     r12d, r12d
    cmp     qword [pass_k], N_PASS
    jae     .rpin
.pin:
""")
# LA76: every address the list names (inputs, launch pointers, copies, fills, the hop in) through reg_addr, moved from
# the list's input copy or hop slot to this pass's
sub("""reg_addr:
    cmp     edi, -1
    je      .w
    cmp     edi, -2
    je      .s
    mov     rax, [cur_regva]
    mov     rax, [rax + rdi * 8]
    add     rax, rsi
    ret
""", """reg_addr:
    cmp     edi, -1
    je      .w
    cmp     edi, -2
    je      .s
    push    rcx
    push    rdx
    mov     rcx, [shift_cur]                    ; LA76: an address in the list's input copy or hop slot moved to this
    test    rcx, rcx                            ; pass's (shift_tabs: count, then region, from, to, shift)
    jz      .noshift
    mov     rdx, [rcx]
    add     rcx, 8
.shift:
    test    rdx, rdx
    jz      .noshift
    movsxd  rax, edi
    cmp     rax, [rcx]
    jne     .shift_next
    cmp     rsi, [rcx + 8]
    jl      .shift_next
    cmp     rsi, [rcx + 16]
    jge     .shift_next
    add     rsi, [rcx + 24]
    jmp     .noshift
.shift_next:
    add     rcx, 32
    dec     rdx
    jmp     .shift
.noshift:
    pop     rdx
    pop     rcx
    mov     rax, [cur_regva]
    mov     rax, [rax + rdi * 8]
    add     rax, rsi
    ret
""")
sub("""    inc     r12d
    jmp     .pin

.ops:
""", """    inc     r12d
    jmp     .pin

.rpin:
    ; a reply pass: each input the record names (its place, its kind) from the input code's buffers, onto the card
    ; through the staging buffer, and into rin_buf for reply_in/
    mov     qword [rin_len], 0
.rpin_e:
    cmp     r12, [cur_rec + CR_NIN]
    jae     .rpin_done
    imul    rax, r12, 24
    mov     rbx, [cur_rec + CR_PIN]
    add     rbx, rax                            ; region, delta, bytes
    mov     rcx, [cur_rec + CR_PINNAMES]        ; (the reply's records: kind, constant bytes)
    mov     rax, r12
    shl     rax, 4
    mov     rsi, [rcx + rax + 8]
    mov     rax, [rcx + rax]
    mov     rdx, [rbx + 16]
    call    reply_src
    mov     r14, r12
    cmp     rdx, [rbx + 16]
    jne     .fail                               ; the input code made another size than Miner Llama uploaded
    mov     rax, [rin_len]
    add     rax, rdx
    cmp     rax, 65536
    ja      .fail
    lea     rdi, [rin_buf]
    add     rdi, [rin_len]
    mov     [rin_len], rax
    mov     rcx, rdx
    push    rsi
    rep     movsb
    pop     rsi
    mov     rdi, [stage]
    mov     rcx, [rbx + 16]
    rep     movsb
    sfence
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rdi, rax
    mov     rsi, [stage]
    mov     rdx, [rbx + 16]
    call    gpu_dma_copy
    inc     r12d
    jmp     .rpin_e
.rpin_done:
    call    rin_name
    lea     rdi, [rin_path]
    lea     rsi, [rin_buf]
    mov     rdx, [rin_len]
    call    write_out
    mov     r14, rax
    test    rax, rax
    js      .fail

.ops:
""")

# card 8's results after the prompt's last pass and every reply pass; the first, the token drawn, fed back
sub(""".card_results:
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, N_PASS
    jne     .card_next
    mov     rbx, [cur_rec + CR_RESULTS]         ; the card's results to the host: region, delta, bytes
""", """.card_results:
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, N_PASS
    jb      .card_next                          ; the prompt's last pass and every reply pass
    mov     qword [res_i], 0
    mov     rbx, [cur_rec + CR_RESULTS]         ; the card's results to the host: region, delta, bytes
""")
sub(""".res_end:
    lea     rdi, [s_nl]
    call    sys_write_str
    add     rbx, 24
    jmp     .res
""", """.res_end:
    lea     rdi, [s_nl]
    call    sys_write_str
    cmp     qword [res_i], 0                    ; card 8's first result, 4 bytes (still in the staging buffer):
    jne     .res_tok_done                       ; the token drawn
    cmp     qword [rbx + 16], 4
    jne     .res_tok_done
    cmp     qword [cur_k], N_CARDS - 1
    jne     .res_tok_done
    call    reply_token
.res_tok_done:
    inc     qword [res_i]
    add     rbx, 24
    jmp     .res
""")
# the passes: the prompt's, then the reply's
sub(""".pass_next:
    inc     qword [pass_k]
    cmp     qword [pass_k], N_PASS
    jb      .pass
.all_done:
""", """.pass_next:
    inc     qword [pass_k]
    cmp     qword [pass_k], N_PASS + N_REPLY
    jb      .pass
.all_done:
    call    reply_summary
""")

# the helpers
sub("; save_card(): the current record's state into the per-record arrays (cur_r)\n", """; reply_setup() -> rax = 0, or < 0: the shards opened; gp10x_pass_small's host copy of the pool tables brought to
; the reply (the server's warm-up passes, then the prompt's); the prompt's tokens as the sequence; the sampler's
; generator seeded and its first draw (the prompt's last pass's, a file) taken
reply_setup:
    push    rbx
    push    r12
    push    r13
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
    xor     r12d, r12d
.warm:
    cmp     r12d, N_WARM
    jae     .prompt
    lea     rbx, [warm_passes]
    lea     rdi, [ps]
    mov     esi, [rbx + r12 * 8]
    mov     edx, [rbx + r12 * 8 + 4]
    lea     rcx, [po]
    call    gp10x_pass_small
    inc     r12d
    jmp     .warm
.prompt:
    xor     r12d, r12d
.pp:
    cmp     r12d, N_PASS
    jae     .seq
    lea     rdi, [ps]
    lea     esi, [r12 * 4]
    mov     edx, 4
    lea     rcx, [po]
    call    gp10x_pass_small
    inc     r12d
    jmp     .pp
.seq:
    lea     rsi, [seq_prompt]
    lea     rdi, [tseq]
    mov     ecx, N_PROMPT
    rep     movsd
    mov     qword [n_seq], N_PROMPT
    lea     rdi, [mt]
    mov     esi, RP_SEED
    call    gp10x_mt_seed
    lea     rdi, [mt]
    call    gp10x_uniform
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; reply_inputs() -> rax = 0, or -1 (a short read): the inputs of the next reply pass, for the last token drawn at the
; next position: its embedding, its n-gram rows, the positions, cache rows, pool ranges and pool tables' update, the
; sampler's draw
reply_inputs:
    push    rbx
    push    r12
    push    r13
    mov     r12, [n_seq]
    dec     r12                                 ; the token's position (one sequence: its index)
    lea     rax, [tseq]
    mov     r13d, [rax + r12 * 4]               ; the token
    mov     eax, 17                             ; pread64(shard 1, its row of token_embd)
    mov     rdi, [fd1]
    lea     rsi, [emb_raw]
    mov     edx, EMB_ROW
    imul    r10, r13, EMB_ROW
    mov     rcx, EMB_OFF
    add     r10, rcx
    syscall
    cmp     rax, EMB_ROW
    jne     .bad
    lea     rdi, [emb_f]
    lea     rsi, [emb_raw]
    mov     edx, EMB_BLOCKS
    call    gp10x_q3k_rows
    mov     edi, r13d                           ; its n-gram rows: the ids from it and its two predecessors
    lea     rax, [tseq]
    lea     rsi, [rax + r12 * 4 - 4 * (PLE_NGRAM_N - 1)]
    lea     rdx, [ple_rec]
    lea     rcx, [ple_ids]
    call    gp10x_ple_rows
    xor     ebx, ebx
.row:
    cmp     ebx, PLE_NROWS
    jae     .rows_done
    mov     eax, 17                             ; pread64(shard 3, the row of per_layer_token_embd)
    mov     rdi, [fd3]
    imul    rsi, rbx, PLE_ROW
    lea     rcx, [ple_raw]
    add     rsi, rcx
    mov     edx, PLE_ROW
    lea     rcx, [ple_ids]
    mov     r10d, [rcx + rbx * 4]
    imul    r10, r10, PLE_ROW
    mov     rcx, PLE_OFF
    add     r10, rcx
    syscall
    cmp     rax, PLE_ROW
    jne     .bad
    inc     ebx
    jmp     .row
.rows_done:
    lea     rdi, [ple_f]
    lea     rsi, [ple_raw]
    mov     edx, PLE_NROWS * PLE_BLOCKS
    call    gp10x_iq4nl_rows
    lea     rdi, [ps]                           ; positions, cache rows, pool ranges, the pool tables' update
    mov     esi, r12d
    mov     edx, 1
    lea     rcx, [po]
    call    gp10x_pass_small
    mov     [kp_n], rax
    lea     rdi, [mt]                           ; the sampler's draw
    call    gp10x_uniform
    movss   [draw_f], xmm0
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; reply_src(eax = kind, rsi = constant bytes, rdx = the upload's bytes) -> rsi = the input, rdx = its bytes (0: no
; such kind)
reply_src:
    cmp     eax, K_CONST
    je      .ret
    cmp     eax, 0
    jne     .ngram
    lea     rsi, [emb_f]
    mov     edx, EMB_BLOCKS * 256 * 4
    ret
.ngram:
    cmp     eax, 1
    jne     .positions
    lea     rsi, [ple_f]
    mov     edx, PLE_NROWS * PLE_BLOCKS * 32 * 4
    ret
.positions:
    cmp     eax, 2
    jne     .rows
    lea     rsi, [pos_b]
    mov     edx, 16
    ret
.rows:
    cmp     eax, 3
    jne     .ranges
    lea     rsi, [row_b]
    mov     edx, 8
    ret
.ranges:
    cmp     eax, 4
    jne     .kpool
    lea     rsi, [rng_b]
    mov     edx, 8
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

; rin_name(): rin_path for the current reply pass and card (../reply_in/p<pass, from 1>_c<card>.bin)
rin_name:
    mov     rax, [pass_k]
    sub     rax, N_PASS - 1
    xor     edx, edx
    mov     ecx, 10
    div     rcx
    add     al, '0'
    mov     [rin_path + 13], al
    add     dl, '0'
    mov     [rin_path + 14], dl
    mov     rax, [cur_k]
    add     al, '0'
    mov     [rin_path + 17], al
    ret

; reply_token(): the token card 8 drew (the staging buffer's first word) appended to the sequence, printed beside
; Miner Llama's at the same place
reply_token:
    push    rbx
    push    r12
    push    r13
    mov     rax, [stage]
    mov     eax, [rax]
    mov     rcx, [n_seq]
    cmp     rcx, N_PROMPT + N_REPLY + 1
    jae     .ret
    lea     rdx, [tseq]
    mov     [rdx + rcx * 4], eax
    inc     qword [n_seq]
    mov     ebx, eax
    lea     rdi, [s_rtok1]
    call    sys_write_str
    mov     rdi, [n_seq]
    sub     rdi, N_PROMPT
    call    sys_print_u64
    lea     rdi, [s_rtok2]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [s_rtok3]
    call    sys_write_str
    mov     rax, [n_seq]
    sub     rax, N_PROMPT + 1
    lea     rdx, [ml_reply]
    mov     r12d, [rdx + rax * 4]
    mov     edi, r12d
    call    sys_print_u64
    lea     rax, [s_rsame]
    lea     rcx, [s_rdiff]
    cmp     r12d, ebx
    cmovne  rax, rcx
    mov     rdi, rax
    call    sys_write_str
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; reply_summary(): the port's reply and Miner Llama's, and how many tokens agree from the start
reply_summary:
    push    rbx
    push    r12
    push    r13
    lea     rdi, [s_rport]
    call    sys_write_str
    mov     r12d, N_PROMPT
.port:
    cmp     r12, [n_seq]
    jae     .port_done
    lea     rax, [tseq]
    mov     edi, [rax + r12 * 4]
    call    sys_print_u64
    lea     rdi, [s_sp]
    call    sys_write_str
    inc     r12d
    jmp     .port
.port_done:
    lea     rdi, [s_nl]
    call    sys_write_str
    lea     rdi, [s_rml]
    call    sys_write_str
    xor     r12d, r12d
.ml:
    cmp     r12d, N_REPLY + 1
    jae     .ml_done
    lea     rax, [ml_reply]
    mov     edi, [rax + r12 * 4]
    call    sys_print_u64
    lea     rdi, [s_sp]
    call    sys_write_str
    inc     r12d
    jmp     .ml
.ml_done:
    lea     rdi, [s_nl]
    call    sys_write_str
    xor     r13d, r13d                          ; the tokens that agree from the start
.agree:
    lea     rax, [r13 + N_PROMPT]
    cmp     rax, [n_seq]
    jae     .agree_done
    cmp     r13d, N_REPLY + 1
    jae     .agree_done
    lea     rcx, [tseq]
    mov     eax, [rcx + rax * 4]
    lea     rcx, [ml_reply]
    cmp     eax, [rcx + r13 * 4]
    jne     .agree_done
    inc     r13d
    jmp     .agree
.agree_done:
    lea     rdi, [s_ragree1]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [s_ragree2]
    call    sys_write_str
    pop     r13
    pop     r12
    pop     rbx
    ret

; save_card(): the current record's state into the per-record arrays (cur_r)
""")

# LA79: the hold and the resume
sub(";   gp10x_reply_test <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v]\n",
    ";   gp10x_reply_test <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v] [--hold <state file>]\n"
    ";   gp10x_reply_test --resume <state file> <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v]\n"
    ";\n"
    "; LA79 (gp10x_resume.asm): the launch slots and command buffers in card memory; --hold writes the state at\n"
    "; .setup_done to the state file and holds the cards until stopped; --resume (while the holder holds, or after the\n"
    "; switch) re-makes that state from the file and the cards and goes on from .setup_done, its copies by the CPU\n"
    "; (dma_any), no buffer compared (a dump that is absent is skipped in any run).\n")
sub("extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform\n",
    "extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform\n"
    "extern gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, g_resumed\n")
# the launch slots and the command buffer in card memory (CPU-mapped through BAR1, write-combined)
sub("    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA\n",
    "    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC   ; LA79: in card memory\n", 2)
sub("rin_buf:    resb 65536                          ; a card's reply inputs, as uploaded, for reply_in/\n",
    "rin_buf:    resb 65536                          ; a card's reply inputs, as uploaded, for reply_in/\n"
    "hold_path:  resq 1                              ; LA79: --hold's state file, or 0\n"
    "nskip:      resq 1                              ; buffers not compared (no dump, or a resumed run)\n"
    "cskip:      resq 1                              ; the same, on the current card in this pass\n"
    "ragree:     resq 1                              ; reply tokens as Miner Llama's from the start\n")
sub('s_rfail:    db "the reply\'s input code failed at reply pass ", 0\n',
    's_rfail:    db "the reply\'s input code failed at reply pass ", 0\n'
    's_skip:     db " not compared (no dump, or a resumed run)", 10, 0\n'
    's_cskip:    db " buffers not compared", 10, 0\n'
    's_pass_skip: db " buffer compares skipped (no dumps, or a resumed run): the check is the reply", 10, 0\n')
# the arguments: --resume first; else the three paths, then -v and --hold <state file>
sub("""_start:
    mov     rax, [rsp]
    cmp     rax, 4
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    mov     rcx, [rsp + 32]
    mov     [argv3], rcx
    cmp     rax, 5
    jb      .quiet
    mov     rcx, [rsp + 40]
    cmp     word [rcx], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
""", """_start:
    mov     rax, [rsp]
    cmp     rax, 2
    jb      .usage
    mov     rcx, [rsp + 16]                     ; LA79: --resume <state file> <shard 1> <snapshot folder> <shard 3>
    mov     rdx, '--resume'
    cmp     [rcx], rdx
    jne     .no_resume
    cmp     byte [rcx + 8], 0
    jne     .no_resume
    cmp     rax, 6
    jb      .usage
    mov     rdi, [rsp + 24]                     ; the holder's state
    lea     rsi, [rsp + 32]                     ; this run's paths: a file the holder mapped is taken from here
    lea     rdx, [rax - 3]                      ; when its file name matches
    call    gp10x_resume
    test    rax, rax
    jnz     .resume_fail
    mov     rcx, [rsp + 32]                     ; the holder's state now; this run's arguments into it
    mov     [argv1], rcx
    mov     rcx, [rsp + 40]
    mov     [argv2], rcx
    mov     rcx, [rsp + 48]
    mov     [argv3], rcx
    mov     qword [hold_path], 0
    mov     dword [g_gpu_verbose], 0
    cmp     qword [rsp], 7
    jb      .resumed
    mov     rcx, [rsp + 56]
    cmp     word [rcx], '-v'
    jne     .resumed
    mov     dword [g_gpu_verbose], 1
.resumed:
    and     rsp, -16
    jmp     .setup_done
.resume_fail:
    mov     edi, 2
    jmp     .exit
.no_resume:
    cmp     rax, 4
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    mov     rcx, [rsp + 32]
    mov     [argv3], rcx
    mov     ebx, 4                              ; the options: -v, --hold <state file> (LA79)
.opt:
    cmp     rbx, [rsp]
    jae     .quiet
    mov     rcx, [rsp + 8 + rbx * 8]
    cmp     word [rcx], '-v'
    jne     .opt_hold
    mov     dword [g_gpu_verbose], 1
    inc     ebx
    jmp     .opt
.opt_hold:
    cmp     dword [rcx], '--ho'
    jne     .usage
    cmp     word [rcx + 4], 'ld'
    jne     .usage
    cmp     byte [rcx + 6], 0
    jne     .usage
    lea     rax, [rbx + 1]
    cmp     rax, [rsp]
    jae     .usage
    mov     rcx, [rsp + 16 + rbx * 8]
    mov     [hold_path], rcx
    add     ebx, 2
    jmp     .opt
.quiet:
""")
# the hold at .setup_done
sub(""".setup_done:
    mov     r15d, 8 """, """.setup_done:
    cmp     qword [hold_path], 0                ; LA79: the hold: the state written, then the cards held until stopped
    je      .no_hold
    mov     r15d, 9                             ; 9: the hold's state file
    mov     rdi, [hold_path]
    call    gp10x_hold_save
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    call    gp10x_hold_wait
.no_hold:
    mov     r15d, 8 """)
# every copy through dma_any: gpu_dma_copy before a resume, the CPU after it
n = src.count("    call    gpu_dma_copy")
src = src.replace("    call    gpu_dma_copy", "    call    dma_any")     # (with or without a comment after it)
print(f"{n} copies through dma_any")
# the compares: none in a resumed run; an absent dump skipped
sub("""    mov     rdi, [rbx + 16]                     ; the after dump
    mov     rcx, [cur_regva]
    mov     rsi, [rcx + r12 * 8]
    mov     rdx, [rbx]
    call    compare_file
    test    rax, rax
    js      .cmp_fail
    jnz     .cmp_diff
""", """    cmp     dword [g_resumed], 0                ; LA79: no compares in a resumed run (20 GB through the window)
    jne     .cmp_skip
    mov     rdi, [rbx + 16]                     ; the after dump
    mov     rcx, [cur_regva]
    mov     rsi, [rcx + r12 * 8]
    mov     rdx, [rbx]
    call    compare_file
    test    rax, rax
    jns     .cmp_got
    cmp     rax, -2                             ; no such dump (a copy of the census's starting state only)
    je      .cmp_skip
    jmp     .cmp_fail
.cmp_got:
    jnz     .cmp_diff
""")
sub(""".cmp_fail:
    mov     r14, rax
    jmp     .fail
""", """.cmp_skip:
    inc     qword [nskip]
    inc     qword [cskip]
    lea     rdi, [s_skip]
    call    sys_write_str
    jmp     .cmp_next
.cmp_fail:
    mov     r14, rax
    jmp     .fail
""")
sub("""    mov     r15d, 6                             ; 6: every buffer against its "after" dump
    xor     r12d, r12d
""", """    mov     r15d, 6                             ; 6: every buffer against its "after" dump
    mov     qword [cskip], 0
    xor     r12d, r12d
""")
sub("""    cmp     qword [ndiff], 0
    jne     .card_some
    lea     rdi, [s_allsame]
""", """    cmp     qword [ndiff], 0
    jne     .card_some
    cmp     qword [cskip], 0                    ; LA79: buffers not compared
    je      .card_same
    mov     rdi, [cskip]
    call    sys_print_u64
    lea     rdi, [s_cskip]
    call    sys_write_str
    jmp     .card_hop
.card_same:
    lea     rdi, [s_allsame]
""")
sub(""".agree_done:
    lea     rdi, [s_ragree1]
""", """.agree_done:
    mov     [ragree], r13
    lea     rdi, [s_ragree1]
""")
sub("""    cmp     qword [nhopdiff], 0
    jne     .pass_bad
    lea     rdi, [s_pass_ok]
""", """    cmp     qword [nhopdiff], 0
    jne     .pass_bad
    cmp     qword [nskip], 0                    ; LA79: compares skipped: the reply decides (exit 0: all its tokens)
    jne     .pass_skipped
    lea     rdi, [s_pass_ok]
""")
sub(""".pass_bad:
    mov     rdi, [ndiff_all]
""", """.pass_skipped:
    mov     rdi, [nskip]
    call    sys_print_u64
    lea     rdi, [s_pass_skip]
    call    sys_write_str
    xor     edi, edi
    cmp     qword [ragree], N_REPLY + 1
    je      .exit
    mov     edi, 1
    jmp     .exit
.pass_bad:
    mov     rdi, [ndiff_all]
""")

out = "p106/tests/load/gp10x_reply_test.asm"
if "--fresh" in sys.argv[1:]:                  # LA86: from the port's own start state
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_fresh import fresh
    src = fresh(src)
    out = "p106/tests/load/gp10x_reply_fresh_test.asm"
open(out, "w", encoding="utf-8").write(src)
print(f"{out} written")
