#!/usr/bin/env python3
"""The reply test from the port's own start state (QUEUES LA86, docs/start_state.md): gen_reply_test.py --fresh hands
its gp10x_reply_test.asm source to fresh() and writes the result as gp10x_reply_fresh_test.asm.

- No dump of Miner Llama's run is read for the cards' state: where the reply test fills each buffer of a card's first
  record with its window-1 "before" dump (file_to_vram), the fresh test calls gp10x_fresh_fill: the buffer zeroed, and
  the card's pool tables buffer (start_state.inc's fr_tabs) given the rows the server's warm-up leaves, made once by
  gp10x_fresh_tables from the warm-up's passes (fr_warm).
- The compares are the reply test's (every buffer against Miner Llama's "after" dumps), with one rule more: a
  differing word where the port's word is zero (its start value) and Miner Llama's is still what its window-1
  "before" dump held is a warm-up leftover that neither run touched (start_state.py map names them), counted apart
  and not as a difference; the "before" dumps are read for that rule only, never for the state. The pool tables'
  buffer has no such rule (the port makes it whole).

  python3 -I p106/tools/launch_census/gen_reply_test.py --fresh
"""


def fresh(src):
    def sub(old, new, count=1):
        nonlocal src
        n = src.count(old)
        if n != count:
            raise SystemExit(f"gen_fresh: expected {count} of:\n{old}\nfound {n}")
        src = src.replace(old, new)

    sub("; gp10x_reply_test.asm - a whole reply of Flash-Next on the nine cards (LA58): the prompt fed 4 tokens a pass "
        "from Miner\n; Llama's state before it,",
        "; gp10x_reply_fresh_test.asm - the reply test from the port's own start state (LA86): every buffer zeroed, the "
        "pool\n; tables as the server's warm-up leaves them (gp10x_fresh.asm), no dump of Miner Llama's run read for the "
        "state;\n; leftovers of Miner Llama's warm-up that neither run touches are counted apart in the compares.\n"
        "; From gp10x_reply_test.asm, a whole reply of Flash-Next on the nine cards (LA58): the prompt fed 4 tokens a "
        "pass from\n; that state,")
    sub("; GENERATED from gp10x_prompt_test.asm (p106/tools/launch_census/gen_reply_test.py);",
        "; GENERATED from gp10x_prompt_test.asm (p106/tools/launch_census/gen_reply_test.py --fresh);")
    sub('%include "prompt_inputs.inc"\n', '%include "prompt_inputs.inc"\n%include "start_state.inc"\n')
    sub("extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base\n",
        "extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base\nextern gp10x_fresh_tables, gp10x_fresh_fill\n")
    # strings
    sub('s_rfail:    db "the reply\'s input code failed at reply pass ", 0\n',
        's_rfail:    db "the reply\'s input code failed at reply pass ", 0\n'
        "s_fresh1:   db \"start state: the port's own (LA86): every buffer zeroed, the pool tables' \", 0\n"
        "s_fresh2:   db \" rows of the warm-up; no dump read for it\", 10, 0\n"
        's_left1:    db " (and ", 0\n'
        "s_left2:    db \" words of Miner Llama's warm-up leftovers, untouched by both runs)\", 0\n"
        "s_left3:    db \"warm-up leftovers in all compares (Miner Llama's bytes untouched by both runs, the port's \""
        ", \"zero): \", 0\n"
        's_left4:    db " words", 10, 0\n')
    # state
    sub("argv3:      resq 1\n",
        "argv3:      resq 1\n"
        "fr:         resq 4                              ; gp10x_fresh_fill's record (LA86)\n"
        "fr_ps:      resq 5                              ; the warm-up's pool tables (gp10x_fresh_tables)\n"
        "fr_po:      resq 4\n"
        "fr_cells:   resd PS_CAP_ROWS\n"
        "fr_idxs:    resd PS_CAP_ROWS * 4\n"
        "fr_chg:     resd PS_CAP_ROWS\n"
        "fr_pos:     resd 64\n"
        "fr_rows:    resq 16\n"
        "fr_rng:     resd 32\n"
        "fr_kp:      resd 65536\n"
        "fr_bfiles:  resq N_CARDS * MAXREG                ; per card and buffer: its window-1 dump (the compares' rule)\n"
        "cmp_bname:  resq 1                              ; the compared buffer's window-1 dump, or 0\n"
        "cmp_bfd:    resq 1\n"
        "cmp_bloaded: resq 1                             ; 0, 1: fr_bbuf holds this chunk's, 2: unreadable\n"
        "cmp_left:   resq 1                              ; this compare's leftover words\n"
        "fr_left_all: resq 1\n"
        "fr_bbuf:    resb CHUNK\n")
    # the tables once, before the cards' buffers
    sub("    mov     qword [cur_k], 0\n    mov     qword [cur_r], 0\n    mov     qword [hop_have], 0\n.card:\n",
        "    call    fresh_setup                         ; LA86: the warm-up's pool tables, once for every card\n"
        "    mov     qword [cur_k], 0\n    mov     qword [cur_r], 0\n    mov     qword [hop_have], 0\n.card:\n")
    # each buffer: the port's start, not the dump
    sub("    mov     rdi, [rbx + 8]                      ; the before dump\n"
        "    mov     rsi, rax\n"
        "    mov     rdx, [rbx]\n"
        "    call    file_to_vram\n",
        "    mov     rdi, rax                            ; LA86: the port's own start state (no dump read)\n"
        "    mov     rsi, [rbx]\n"
        "    mov     rdx, rbx\n"
        "    mov     rcx, r12\n"
        "    call    fresh_fill\n")
    # the compares: the window-1 dump's name for the leftover rule, the leftovers reported
    sub("    mov     rdx, [rbx]\n    call    compare_file\n    test    rax, rax\n    jns     .cmp_got\n",
        "    mov     rdx, [rbx]\n"
        "    mov     rax, [cur_rec + CR_SHARE]           ; LA86: the card's first record's buffer, its window-1 dump\n"
        "    test    rax, rax\n"
        "    jns     .fr_own\n"
        "    mov     rax, [cur_r]\n"
        ".fr_own:\n"
        "    imul    rax, rax, MAXREG\n"
        "    add     rax, r12\n"
        "    lea     rcx, [fr_bfiles]\n"
        "    mov     rax, [rcx + rax * 8]\n"
        "    mov     [cmp_bname], rax\n"
        "    call    compare_file\n"
        "    call    fr_report\n"
        "    test    rax, rax\n    jns     .cmp_got\n")
    sub("    mov     qword [ndw], 0\n",
        "    mov     qword [ndw], 0\n    mov     qword [cmp_bfd], -1\n    mov     qword [cmp_left], 0\n")
    sub(".sz:\n    mov     rdi, [stage]                        ; the card's bytes\n",
        ".sz:\n    mov     qword [cmp_bloaded], 0\n    mov     rdi, [stage]                        ; the card's bytes\n")
    sub("    mov     eax, [rsi + rcx]\n    cmp     eax, [rdi + rcx]\n    je      .wn\n    inc     r15\n",
        "    mov     eax, [rsi + rcx]\n    cmp     eax, [rdi + rcx]\n    je      .wn\n"
        "    test    eax, eax                            ; LA86: a warm-up leftover? the port's word its start's (zero),\n"
        "    jnz     .real                               ; Miner Llama's still its window-1 dump's\n"
        "    cmp     qword [cmp_bname], 0\n"
        "    je      .real\n"
        "    call    fr_bword\n"
        "    cmp     eax, [rdi + rcx]\n"
        "    jne     .real\n"
        "    inc     qword [cmp_left]\n"
        "    jmp     .wn\n"
        ".real:\n"
        "    mov     eax, [rsi + rcx]\n"
        "    inc     r15\n")
    sub(".done:\n    mov     rax, r15\n.close:\n    push    rax\n",
        ".done:\n    mov     rax, r15\n.close:\n    push    rax\n"
        "    mov     rdi, [cmp_bfd]                      ; LA86: the window-1 dump, if the rule opened it\n"
        "    test    rdi, rdi\n"
        "    js      .nob\n"
        "    mov     eax, 3\n"
        "    syscall\n"
        ".nob:\n")
    sub("    call    reply_summary\n",
        "    call    reply_summary\n"
        "    lea     rdi, [s_left3]                      ; LA86\n"
        "    call    sys_write_str\n"
        "    mov     rdi, [fr_left_all]\n"
        "    call    sys_print_u64\n"
        "    lea     rdi, [s_left4]\n"
        "    call    sys_write_str\n")
    sub("now_ms:", ROUTINES + "now_ms:")
    return src


ROUTINES = r"""; fresh_setup() -> rax = 0 (LA86): the pool tables as the server's warm-up passes leave them on every card, in
; fr_ps (gp10x_fresh_tables on a zeroed state of its own; the reply's input code keeps its own)
fresh_setup:
    push    rbx
    lea     rax, [fr_ps]
    mov     qword [rax], PS_CAP_ROWS
    mov     qword [rax + 8], 0
    lea     rcx, [fr_cells]
    mov     [rax + 16], rcx
    lea     rcx, [fr_idxs]
    mov     [rax + 24], rcx
    lea     rcx, [fr_chg]
    mov     [rax + 32], rcx
    lea     rax, [fr_po]
    lea     rcx, [fr_pos]
    mov     [rax], rcx
    lea     rcx, [fr_rows]
    mov     [rax + 8], rcx
    lea     rcx, [fr_rng]
    mov     [rax + 16], rcx
    lea     rcx, [fr_kp]
    mov     [rax + 24], rcx
    lea     rdi, [fr_ps]
    lea     rsi, [fr_po]
    lea     rdx, [fr_warm]
    mov     ecx, FR_NWARM
    call    gp10x_fresh_tables
    push    rax
    lea     rdi, [s_fresh1]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_fresh2]
    call    sys_write_str
    pop     rbx
    xor     eax, eax
    ret

; fresh_fill(rdi = the buffer on the card, rsi = bytes, rdx = its region record (bytes, before dump, after dump, census
; address), rcx = its index) -> rax = 0, or < 0 (LA86): the buffer as the port's start state has it (gp10x_fresh_fill:
; zeroed; the pool tables' rows on the card's tables buffer); its window-1 dump's name kept for the compares' rule
fresh_fill:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     rbx, rdx
    mov     r8, [cur_r]                         ; (a card's first record: record = card)
    imul    r8, r8, MAXREG
    add     r8, rcx
    lea     r9, [fr_bfiles]
    mov     rax, [rbx + 8]
    mov     [r9 + r8 * 8], rax
    lea     r10, [fr]
    mov     rax, [stage]
    mov     [r10], rax
    mov     qword [r10 + 8], CHUNK
    lea     rax, [fr_ps]
    mov     [r10 + 16], rax
    mov     qword [r10 + 24], 0
    mov     rax, [cur_k]
    shl     rax, 4
    lea     rdx, [fr_tabs]
    mov     r11, [rdx + rax]
    cmp     r11, [rbx + 24]
    jne     .fill
    mov     r11, [rdx + rax + 8]                ; the card's pool tables: their rows, and no leftover rule
    mov     [r10 + 24], r11
    mov     qword [r9 + r8 * 8], 0
.fill:
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [fr]
    call    gp10x_fresh_fill
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; fr_report(rax = compare_file's result) -> rax unchanged (LA86): this compare's leftover words, if any, printed and
; added to the run's
fr_report:
    push    rax
    mov     rax, [cmp_left]
    test    rax, rax
    jz      .none
    add     [fr_left_all], rax
    lea     rdi, [s_left1]
    call    sys_write_str
    mov     rdi, [cmp_left]
    call    sys_print_u64
    lea     rdi, [s_left2]
    call    sys_write_str
.none:
    pop     rax
    ret

; fr_bword (inside compare_file: rcx = the word's offset in the chunk, rbp = the chunk's offset, r14 = its bytes)
; -> eax = the compared buffer's window-1 dump's word there (the chunk read once, LA86's leftover rule), or a word
; that is never Miner Llama's after word when the dump cannot be read
fr_bword:
    cmp     qword [cmp_bloaded], 0
    jne     .have
    push    rsi
    push    rdi
    push    rcx
    push    rdx
    push    r8
    push    r9
    push    r10
    push    r11
    mov     rax, [cmp_bfd]
    test    rax, rax
    jns     .opened
    mov     rdi, [cmp_bname]
    call    open_in
    mov     [cmp_bfd], rax
    test    rax, rax
    js      .bad
.opened:
    mov     edi, eax
    lea     rsi, [fr_bbuf]
    mov     rdx, r14
    mov     r10, rbp
    mov     eax, 17                             ; pread64
    syscall
    cmp     rax, r14
    jne     .bad
    mov     qword [cmp_bloaded], 1
    jmp     .pop
.bad:
    mov     qword [cmp_bloaded], 2
.pop:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdx
    pop     rcx
    pop     rdi
    pop     rsi
.have:
    cmp     qword [cmp_bloaded], 1
    jne     .none
    lea     rax, [fr_bbuf]
    mov     eax, [rax + rcx]
    ret
.none:
    mov     eax, [rdi + rcx]
    not     eax
    ret

"""
