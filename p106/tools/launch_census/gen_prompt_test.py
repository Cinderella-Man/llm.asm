#!/usr/bin/env python3
"""gp10x_prompt_test.asm from gp10x_pass_test.asm (LA58, toward M3): a whole prompt on the nine cards, fed 4 tokens a
pass, from Miner Llama's state before the prompt to the first token of its reply.

Miner Llama runs three kinds of 4-token prompt pass (census r10, -ub 4, no draft): the first (its first-time work: 11
launches more on card 0), the middle ones (the same launches every pass, but for which of the server's rotating input
copies they read) and the last (card 8 also runs the output head and the sampler). So each card has three records,
each with the launch list of one snapshot window of one census run (rig/build_prompt.sh: prefixes c<k> for the first
pass, m<k> for the second, l<k> for the last): its own modules and kernels, the first record's buffers.

The pass test's per-card code, rearranged:
1. once per record: its modules and kernels; for the first records also the card's buffers, filled with their
   "before" dumps of the first window (Miner Llama's state before the prompt);
2. per pass, per card, with the pass's record: the pass's inputs (the files prompt_inputs.py wrote, made by the port's
   own input code) written into their buffers, the hop in, the card's operations, the hop out; after the first, the
   second and the last pass every buffer is compared with that window's "after" dumps (the hop in, in the first pass,
   with Miner Llama's too); in the last pass card 8's results (the sampled token) are printed.
Run from the fork's root; rewrites p106/tests/load/gp10x_prompt_test.asm.

  python3 -I p106/tools/launch_census/gen_prompt_test.py
"""
N_REC = 27
PX = ["c", "m", "l"]
src = open("p106/tests/load/gp10x_pass_test.asm", encoding="utf-8").read()


def sub(old, new, count=1):
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} of:\n{old}\nfound {n}")
    src = src.replace(old, new)


i0 = src.index("bits 64")
src = """; ============================================================================
; gp10x_prompt_test.asm - a whole prompt of Flash-Next on the nine cards, fed 4 tokens a pass, from Miner Llama's state
; before the prompt to the first token of its reply (LA58, toward M3). Each card has three launch lists, from three
; snapshot windows of one census run (Miner Llama's server with -ub 4, no draft, no context checkpoints, a prompt of a
; multiple of 4 tokens): the prompt's first pass, its second (the list every middle pass runs) and its last (card 8's
; output head and sampler); the whole model loaded at Miner Llama's offsets (gp10x_load.asm).
; - Once per card: its buffers filled from the first window's "before" dumps (Miner Llama's state before the prompt).
; - Per pass, per card: the pass's inputs (files from prompt_inputs.py: the host's inputs as the port computes them)
;   written into their buffers; on cards 1 to 8 the hop's bytes the port computed on the card before; the card's
;   operations; its hop out kept. After the first, the second and the last pass every buffer is compared with Miner
;   Llama's after that pass (the window's "after" dumps); in the last pass card 8's results to the host (the sampled
;   token) are printed as 32-bit words.
;
;   gp10x_prompt_test <first GGUF shard> <the run's snapshot folder> [-v]
;
; Prints the compared passes' buffers as the pass test does, card 8's results in the last pass; last "prompt: every
; buffer as Miner Llama's after the first, second and last pass" (exit 0), or the counts that differ (exit 1); exit 2
; when a step fails (the step and the card are printed).
; GENERATED from gp10x_pass_test.asm (p106/tools/launch_census/gen_prompt_test.py); the lists come from
; rig/build_prompt.sh, the inputs from prompt_inputs.py (prompt_inputs.inc).
; ============================================================================
""" + src[i0:]

sub('%include "c8.inc"\n', '%include "c8.inc"\n' + "".join(f'%include "{p}{k}.inc"\n' for p in PX[1:] for k in range(9)) +
    '%include "prompt_inputs.inc"\n')
sub("%define N_CARDS     9\n", f"%define N_CARDS     9\n%define N_REC       {N_REC}                          ; three records a card: "
    "the first, a middle and the last pass\n")

# the record: its inputs and their names, and whose buffers it uses
sub("%define CR_RFILES   120\n%define CR_SIZE     128\n",
    "%define CR_RFILES   120\n%define CR_PIN      128                         ; the pass inputs: region, delta, bytes\n"
    "%define CR_NIN      136\n%define CR_PINNAMES 144                         ; their files: pass-major, NIN a pass\n"
    "%define CR_SHARE    152                         ; -1, or the record whose buffers this one uses\n"
    "%define CR_SIZE     160\n")
sub("%macro CARD 2                                   ; CARD <symbol prefix>, <define prefix>\n",
    "%macro CARD 3                                   ; CARD <symbol prefix>, <define prefix>, <shared record or -1>\n")
sub("    dq %1_rfiles\n%endmacro\n", "    dq %1_rfiles\n    dq %1_pin, %2_NIN, %1_pinnames, %3\n%endmacro\n")
sub("".join(f"    CARD c{k}, C{k}\n" for k in range(9)),
    "".join(f"    CARD {p}{k}, {p.upper()}{k}, {-1 if p == 'c' else k}\n" for p in PX for k in range(9)))

# strings
sub('s_pass:     db "pass: ", 0\n',
    's_pass:     db "prompt: ", 0\n'
    's_passn:    db "pass ", 0\n'
    "s_passcmp:  db \", every buffer against Miner Llama's after it:\", 10, 0\n"
    's_passdone: db " done", 10, 0\n')
sub('s_pass_ok:  db "every card\'s buffers and every hop as Miner Llama\'s", 10, 0\n',
    's_pass_ok:  db "every buffer as Miner Llama\'s after the first, second and last pass", 10, 0\n')

# per-record arrays and state
sub("mr_all:     resb MR_SIZE * MAXMOD * N_CARDS\nkix_all:    resd MAXKERN * N_CARDS\nregva_all:  resq MAXREG * N_CARDS\n",
    "mr_all:     resb MR_SIZE * MAXMOD * N_REC\nkix_all:    resd MAXKERN * N_REC\nregva_all:  resq MAXREG * N_REC\n")
sub("cur_rec:    resb CR_SIZE                        ; the current card's record\n",
    "cur_rec:    resb CR_SIZE                        ; the current card's record\n"
    "cur_r:      resq 1                              ; the current record (cur_k: its card)\n"
    "pc_stage:   resq N_REC                          ; per record, kept between passes: its staging, file buffer,\n"
    "pc_fbuf:    resq N_REC                          ; launch slots, push buffer and its cursor, semaphore\n"
    "pc_cmd:     resq N_REC                          ; sequence and scratch\n"
    "pc_pb:      resq N_REC\n"
    "pc_pbcur:   resq N_REC\n"
    "pc_seq:     resq N_REC\n"
    "pc_scratch: resq N_REC\n"
    "pass_k:     resq 1\n"
    "cmp_pass:   resq 1                              ; 1: the current pass is compared with Miner Llama's\n")

# 1. setup: one loop over the records; after a record's buffers, on to the next record
i_card = src.index(".card:\n    mov     rax, [cur_k]\n    cmp     rax, N_CARDS\n    jae     .all_done\n")
i_end = src.index("    mov     [cur_regva], rcx\n    cmp     qword [cur_rec + CR_NMOD], MAXMOD\n")
src = (src[:i_card] + """.card:
    mov     rax, [cur_r]
    cmp     rax, N_REC
    jae     .setup_done
    mov     r15d, 3
    call    load_card                           ; the record, its card selected, its tables
""" + src[i_end + len("    mov     [cur_regva], rcx\n"):])
sub("    mov     qword [cur_k], 0\n    mov     qword [hop_have], 0\n.card:\n",
    "    mov     qword [cur_k], 0\n    mov     qword [cur_r], 0\n    mov     qword [hop_have], 0\n.card:\n")
sub("""    mov     rbx, [cur_rec + CR_REG]
    add     rbx, rax
    mov     rdi, [rbx]
    add     rdi, 0xff                           ; whole 256-byte steps
""", """    mov     rbx, [cur_rec + CR_REG]
    add     rbx, rax
    cmp     qword [cur_rec + CR_SHARE], 0
    jl      .ba_own
    mov     rax, [cur_rec + CR_SHARE]           ; the card's first record's buffer
    imul    rax, rax, 8 * MAXREG
    lea     rcx, [regva_all]
    add     rax, rcx
    mov     rax, [rax + r12 * 8]
    mov     rcx, [cur_regva]
    mov     [rcx + r12 * 8], rax
    inc     r12d
    jmp     .ba
.ba_own:
    mov     rdi, [rbx]
    add     rdi, 0xff                           ; whole 256-byte steps
""")
sub("    cmp     r12, [cur_rec + CR_NREG]\n    jae     .ops\n", "    cmp     r12, [cur_rec + CR_NREG]\n    jae     .setup_next\n")
# a card's later records share its first record's host staging (two 16 MiB buffers a record would be 864 MiB in all)
sub("""    inc     r15d                                ; 4: the buffers, filled with their "before" dumps
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [stage], rax
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [fbuf], rax
""", """    inc     r15d                                ; 4: the buffers, filled with their "before" dumps
    mov     rcx, [cur_rec + CR_SHARE]
    test    rcx, rcx
    js      .stage_own
    lea     rdx, [pc_stage]                     ; the card's first record's staging and file buffer
    mov     rax, [rdx + rcx * 8]
    mov     [stage], rax
    lea     rdx, [pc_fbuf]
    mov     rax, [rdx + rcx * 8]
    mov     [fbuf], rax
    jmp     .stage_done
.stage_own:
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [stage], rax
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [fbuf], rax
.stage_done:
""")
sub("""    inc     r12d
    jmp     .ba

.ops:
""", """    inc     r12d
    jmp     .ba

.setup_next:
    call    save_card
    inc     qword [cur_r]
    jmp     .card
.setup_done:
    mov     qword [pass_k], 0
.pass:
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
    mov     rax, [pass_k]                       ; compared: the first, the second and the last pass
    xor     ecx, ecx
    cmp     rax, 1
    jbe     .pass_cmp
    inc     rax
    cmp     rax, N_PASS
    jne     .pass_nocmp
.pass_cmp:
    lea     rdi, [s_passn]
    call    sys_write_str
    mov     rdi, [pass_k]
    call    sys_print_u64
    lea     rdi, [s_passcmp]
    call    sys_write_str
    mov     ecx, 1
.pass_nocmp:
    mov     [cmp_pass], rcx
.pcard:
    mov     r15d, 7                             ; 7: a pass's inputs
    xor     eax, eax                            ; the record: the first pass's, the middle passes', the last pass's
    cmp     qword [pass_k], 0
    je      .pcard_w
    mov     eax, 1
    mov     rcx, [pass_k]
    inc     rcx
    cmp     rcx, N_PASS
    jne     .pcard_w
    mov     eax, 2
.pcard_w:
    imul    rax, rax, N_CARDS
    add     rax, [cur_k]
    mov     [cur_r], rax
    call    load_card
    xor     r12d, r12d
.pin:
    cmp     r12, [cur_rec + CR_NIN]
    jae     .ops
    imul    rax, r12, 24
    mov     rbx, [cur_rec + CR_PIN]
    add     rbx, rax
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rsi, rax
    mov     rax, [pass_k]
    imul    rax, [cur_rec + CR_NIN]
    add     rax, r12
    mov     rcx, [cur_rec + CR_PINNAMES]
    mov     rdi, [rcx + rax * 8]
    mov     rdx, [rbx + 16]
    call    file_to_vram
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    jmp     .pin

.ops:
""")

# 2. the hop in: compared with Miner Llama's only in the first pass (later its "before" bytes are the port's own)
sub("""    call    reg_addr
    mov     r13, rax
    mov     rdi, [stage]
    mov     rsi, r13
    mov     rdx, [hop_have]
    call    gpu_dma_copy                        ; what Miner Llama's hop delivered
""", """    call    reg_addr
    mov     r13, rax
    cmp     qword [pass_k], 0
    jne     .hop_write
    mov     rdi, [stage]
    mov     rsi, r13
    mov     rdx, [hop_have]
    call    gpu_dma_copy                        ; what Miner Llama's hop delivered
""")
# after the operations: the compare in the compared passes
sub("""    inc     r15d                                ; 6: every buffer against its "after" dump
    xor     r12d, r12d
.cmp:
""", """    cmp     qword [cmp_pass], 0
    je      .card_hop
    mov     r15d, 6                             ; 6: every buffer against its "after" dump
    xor     r12d, r12d
.cmp:
""")
# card 8's results: in the last pass only
sub(""".card_results:
    mov     rbx, [cur_rec + CR_RESULTS]         ; the card's results to the host: region, delta, bytes
""", """.card_results:
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, N_PASS
    jne     .card_next
    mov     rbx, [cur_rec + CR_RESULTS]         ; the card's results to the host: region, delta, bytes
""")
# the next card, the next pass
sub(""".card_next:
    inc     qword [cur_k]
    jmp     .card
.all_done:
""", """.card_next:
    call    save_card
    inc     qword [cur_k]
    cmp     qword [cur_k], N_CARDS
    jb      .pcard
    cmp     qword [cmp_pass], 0
    jne     .pass_next
    lea     rdi, [s_passn]
    call    sys_write_str
    mov     rdi, [pass_k]
    call    sys_print_u64
    lea     rdi, [s_passdone]
    call    sys_write_str
.pass_next:
    inc     qword [pass_k]
    cmp     qword [pass_k], N_PASS
    jb      .pass
.all_done:
""")

# the helpers: a record's state saved and restored
sub("; flush() -> rax = 0", """; save_card(): the current record's state into the per-record arrays (cur_r)
save_card:
    mov     rcx, [cur_r]
""" + "".join(f"""    mov     rax, [{v}]
    lea     rdx, [pc_{v}]
    mov     [rdx + rcx * 8], rax
""" for v in ("stage", "fbuf", "cmd", "pb", "pbcur", "seq", "scratch")) + """    ret

; load_card(): record cur_r's card (cur_k) selected, the record into cur_rec, its tables and state back; counters zeroed
load_card:
    push    rbx
    mov     rax, [cur_r]
    xor     edx, edx
    mov     ecx, N_CARDS
    div     rcx
    mov     [cur_k], rdx                        ; record = window * 9 + card
    mov     edi, edx
    call    gpu_select
    mov     rax, [cur_r]
    imul    rsi, rax, CR_SIZE
    lea     rcx, [cards]
    add     rsi, rcx
    lea     rdi, [cur_rec]
    mov     ecx, CR_SIZE / 8
    rep     movsq
    mov     rax, [cur_r]                        ; the record's tables and state
    imul    rcx, rax, MR_SIZE * MAXMOD
    lea     rdx, [mr_all]
    add     rcx, rdx
    mov     [cur_mr], rcx
    imul    rcx, rax, 4 * MAXKERN
    lea     rdx, [kix_all]
    add     rcx, rdx
    mov     [cur_kix], rcx
    imul    rcx, rax, 8 * MAXREG
    lea     rdx, [regva_all]
    add     rcx, rdx
    mov     [cur_regva], rcx
    mov     rcx, rax
""" + "".join(f"""    lea     rdx, [pc_{v}]
    mov     rax, [rdx + rcx * 8]
    mov     [{v}], rax
""" for v in ("stage", "fbuf", "cmd", "pb", "pbcur", "seq", "scratch")) + """    xor     eax, eax
    mov     [nlaunch], rax
    mov     [nother], rax
    mov     [nodd], rax
    mov     [nrouter], rax
    mov     [ndiff], rax
    pop     rbx
    ret

; flush() -> rax = 0""")

open("p106/tests/load/gp10x_prompt_test.asm", "w", encoding="utf-8").write(src)
print("p106/tests/load/gp10x_prompt_test.asm written")
