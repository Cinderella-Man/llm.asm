; ============================================================================
; gp10x_chat.asm - text in, text out: a typed message answered by Flash-Next on the nine cards (LA87, with LA80)
;
;   gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
;   gp10x_chat <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]
;   gp10x_chat --hold <state file> <first GGUF shard> <start state>
;   gp10x_chat --resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
;   gp10x_chat --resume <state file> <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]
;   (the desk modes --render, --tokens, --decode, --pieces: gp10x_chat_text.asm)
;
; LA94 (LA79's hold and resume, gp10x_resume.asm): --hold loads the model and the start state (no message), writes
; the state at .setup_done to the state file and holds the cards until stopped; --resume (while the holder holds, or
; after the switch) re-makes that state from the file and the cards (its report on stderr), then renders, tokenizes
; and plans the message given here and goes on from .setup_done, every copy by the CPU (dma_any). A message refused
; after the resume touches no card (resume again). --inputs after a resume touches no card either (the desk check).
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
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%include "prompt_inputs.inc"
%include "start_state.inc"
%include "lists_kinds.inc"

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

extern gpu_init, gpu_select, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern gpu_submit_copy, g_gpu_cur
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base
extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform
extern chat_cli, chat_piece, chat_is_eog, chat_out, chat_str, chat_u64, chat_hex
extern chat_shard1, chat_shard3, chat_state, chat_outdir, chat_seed, chat_max, chat_ids, chat_n_ids
extern chat_reply_ids, chat_n_reply
extern gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, g_resumed
extern llmod_keepalive, gp10x_push_copy
extern g_copy_cpu, dma_stage

%define N_CARDS     9
%define N_REC       54                          ; six templates a card (record = (kind - 2) * 9 + card): the prompt's
                                                ; first, a middle and its last 4-token pass, its last pass of 3 and
                                                ; of 2 tokens, any 1-token pass (gp10x_chat_seams.inc)
%define CHAT_MAX_SEQ 131072                     ; the sequence's tokens at most (the cache's cells)
%define CHAT_INPUTS 5                           ; chat_cli's mode: --inputs
%define PS_CAP_ROWS 32832                       ; the pool tables' rows, kpool_pad(32,768) (gp10x_inputs.asm)
%define K_CONST     7                           ; a reply input's kinds (prompt_inputs.py): 0 the embedding, 1 the
                                                ; n-gram rows, 2 positions, 3 cache rows, 4 pool ranges, 5 the pool
                                                ; tables' update, 6 the sampler's draw, 7 constant bytes
%define STAGING     0x40000                     ; the loader's staging half
%define CHUNK       (16 << 20)                  ; file <-> VRAM chunks
%define GK_VALUE    16
%define MR_SIZE     64
%define MK_BANK0    48
%define SLOT        0x1000                      ; per launch: QMD at +0, bank 0 at +0x100, its release at +0xf00
%define PB_BYTES    0x10000
%define SHD_STRIDE  0x800                       ; LA99: a launch slot's host shadow (its last 8 bytes: 1 when valid)
%define SEG_BYTES   24                          ; LA99: the push buffer submitted after every launch (its 24 bytes)
%define CB_OFF      0x100000                    ; LA99: where a card's batch is staged in its staging buffer
%define CB_MAX      32                          ; and how many copies a batch holds
%define MAXMOD      64                          ; per card: modules, kernels, buffers
%define MAXKERN     256
%define MAXREG      64
%define HOPBUF      0x20000
%define OP_KIND     0
%define OP_KIDX     4
%define OP_GX       8
%define OP_SMEM     32
%define OP_BYTES    36
%define OP_NREL     40
%define OP_BLOB     48
%define OP_REL      56
%define OP_VAL      4
%define OP_DREG     8
%define OP_SREG     12
%define OP_W        16
%define OP_H        20
%define OP_SP       24
%define OP_DP       28
%define OP_DDELTA   32
%define OP_SDELTA   40
%define OP_N        48
%define OP_SIZE     64
%define MAX_RUNS    64
%define MAX_DW      64
%define SCRATCH     0x10000
; the card table (128 bytes a card)
%define CR_OPS      0
%define CR_NOPS     8
%define CR_REG      16
%define CR_NREG     24
%define CR_MODS     32
%define CR_NMOD     40
%define CR_KERN     48
%define CR_NKERN    56
%define CR_RESULTS  64
%define CR_HIN_REG  72
%define CR_HIN_DELTA 80
%define CR_HIN_BYTES 88
%define CR_HOUT_REG 96
%define CR_HOUT_DELTA 104
%define CR_HOUT_BYTES 112
%define CR_RFILES   120
%define CR_PIN      128                         ; the pass inputs: region, delta, bytes
%define CR_NIN      136
%define CR_PINNAMES 144                         ; their files: pass-major, NIN a pass
%define CR_SHARE    152                         ; -1, or the record whose buffers this one uses
%define CR_SIZE     160

section .rodata
align 8
split:      dd 6.0, 6.0, 6.0, 6.0, 5.0, 6.0, 5.0, 6.0, 3.0, 1.0, 1.0, 1.0
k_blocks:   db "qwen4exp.block_count", 0
s_step:     db "pass replay failed at step ", 0
s_on:       db " on card ", 0
s_code:     db ", code ", 0
s_b:        db "  B ", 0
s_sp:       db " ", 0
s_same:     db " same", 10, 0
s_differs:  db " differs: ", 0
s_words:    db " of its 4-byte words, the first at +", 0
s_got:      db ": got ", 0
s_want:     db ", Miner Llama ", 0
s_nl:       db 10, 0
s_run:      db "    run +", 0
s_to:       db " to +", 0
s_runs:     db "    and more runs (counted up to): ", 0
s_dw:       db "      word +", 0
s_card:     db "card ", 0
s_sum1:     db ": ", 0
s_sum2:     db " launches, ", 0
s_sum3:     db " other operations; ", 0
s_allsame:  db "every buffer as Miner Llama's", 10, 0
s_ndiff:    db " buffers differ", 10, 0
s_hop1:     db "hop into card ", 0
s_hop2:     db ": ", 0
s_hop_same: db " bytes, the same as Miner Llama's hop", 10, 0
s_hop_diff: db " bytes; bytes that differ from Miner Llama's hop: ", 0
s_res:      db "card 8's result to the host, ", 0
s_res2:     db " bytes: ", 0
s_load:     db "the model on the nine cards: ", 0
s_ms:       db " ms", 10, 0
s_pass:     db "prompt: ", 0
s_passn:    db "pass ", 0
s_passcmp:  db ", every buffer against Miner Llama's after it:", 10, 0
s_passdone: db " done", 10, 0
s_pass_ok:  db "every buffer as Miner Llama's after the first, second and last pass", 10, 0
s_pass_bad1: db " buffers and ", 0
s_pass_bad2: db " hops differ from Miner Llama's", 10, 0
s_cload:    db "gp10x_chat: the model on the nine cards: ", 0
s_cready:   db "gp10x_chat: the cards hold the start state: ", 0
s_cms:      db " ms", 10, 0
s_cplan1:   db "gp10x_chat: prompt ", 0
s_cplan2:   db " tokens, ", 0
s_cplan3:   db " passes, the last of ", 0
s_cplan3b:  db " tokens; seed ", 0
s_cplan4:   db "; at most ", 0
s_cplan5:   db " reply tokens", 0
s_cnolist:  db "gp10x_chat: no pass list for the prompt's pass at position ", 0
s_cnolist2: db " (the lists reach position 2,047, so a prompt of at most 2,047 tokens: docs/list_rules.md, LA95)", 10, 0
s_clong:    db "gp10x_chat: the prompt is longer than the sequence can hold", 10, 0
s_cfail:    db "gp10x_chat: failed at step ", 0
s_con:      db " on card ", 0
s_ccode:    db ", code ", 0
s_cinfail:  db "gp10x_chat: the input code failed (a short read of a shard) at pass ", 0
s_cpeek:    db "gp10x_chat: a list reads a file of the census (a cuBLAS peek or a router check); build with --cublas-router", 10, 0
s_creply:   db "gp10x_chat: ", 0
s_creply2:  db " reply tokens:", 0
s_cstop:    db "gp10x_chat: stopped ", 0
s_ceog:     db "at the end of generation (token ", 0
s_ceog2:    db ", not written)", 10, 0
s_cmax:     db "at the token limit (--max-tokens ", 0
s_cmax2:    db ")", 10, 0
s_cpos:     db "where the pass lists end: no list for a 1-token pass at position ", 0
s_cpos2:    db " (the lists reach position 2,047: docs/list_rules.md, LA95)", 10, 0
s_cfull:    db "with the sequence full", 10, 0
s_ctime1:   db "gp10x_chat: the prompt's passes to the first token ", 0
s_ctime2:   db " ms; the reply's ", 0
s_ctime3:   db " passes ", 0
s_ctime4:   db " ms (", 0
s_ctime5:   db " ms a token)", 10, 0
s_cin1:     db "gp10x_chat --inputs: ", 0
s_cin2:     db " prompt passes and ", 0
s_cin3:     db " reply passes, nine cards' inputs written", 10, 0
s_csp:      db " ", 0
s_cnl:      db 10, 0
s_chold:    db "gp10x_chat: --hold: the model and the start state, then the state written and the cards held until stopped (the message is given to --resume)", 10, 0
s_cres:     db "gp10x_chat: resumed from the held state and the cards, this run's message planned: ", 0
s_chrhelp:  db "usage: gp10x_chat --hold <state file> <first GGUF shard> <start state>", 10
            db '       gp10x_chat --resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]', 10, 0
s_skip:     db " not compared (no dump, or a resumed run)", 10, 0
s_cskip:    db " buffers not compared", 10, 0
s_pass_skip: db " buffer compares skipped (no dumps, or a resumed run): the check is the reply", 10, 0
section .data
in_name:    times 64 db 0                       ; --inputs: a file's name (chat_name)
section .rodata

section .bss
alignb 16
ld:         resb 176
place:      resd 8192
vaddr:      resq 8192
lp:         resb LP_SIZE
mr_all:     resb MR_SIZE * MAXMOD * N_REC
kix_all:    resd MAXKERN * N_REC
regva_all:  resq MAXREG * N_REC
cur_rec:    resb CR_SIZE                        ; the current card's record
cur_r:      resq 1                              ; the current record (cur_k: its card)
pc_stage:   resq N_REC                          ; per record, kept between passes: its staging, file buffer,
pc_fbuf:    resq N_REC                          ; launch slots, push buffer and its cursor, semaphore
pc_cmd:     resq N_REC                          ; sequence and scratch
pc_pb:      resq N_REC
pc_pbcur:   resq N_REC
pc_seq:     resq N_REC
pc_scratch: resq N_REC
pc_shd:     resq N_REC                          ; LA99: per record, its launch slots' host shadow (0: none yet)
pbsubo:     resq 1                              ; LA99: the push buffer's bytes already submitted
alignb 64
slot_h:     resb 0x1000                         ; LA99: a launch slot as built, before it goes to the card
pass_k:     resq 1
cmp_pass:   resq 1                              ; 1: the current pass is compared with Miner Llama's
cur_k:      resq 1
cur_mr:     resq 1
cur_kix:    resq 1
cur_regva:  resq 1
argv1:      resq 1
argv2:      resq 1
stage:      resq 1
fbuf:       resq 1
cmd:        resq 1
pb:         resq 1
pbcur:      resq 1
seq:        resq 1
nlaunch:    resq 1
nother:     resq 1
nodd:       resq 1
scratch:    resq 1
nrouter:    resq 1
c2_spre:    resq 1
c2_dpre:    resq 1
c2_dlen:    resq 1
c2_dbase:   resq 1
ndiff:      resq 1
ndiff_all:  resq 1
nhopdiff:   resq 1
hop_have:   resq 1
hop_diff:   resq 1
hopbuf:     resb HOPBUF
argv3:      resq 1
fd1:        resq 1                              ; shard 1 (token_embd), shard 3 (per_layer_token_embd)
fd3:        resq 1
tseq_pre:   resd 2                              ; -1, -1: the first token's missing predecessors
tseq:       resd CHAT_MAX_SEQ + 8               ; the tokens: the prompt's, then the reply's as drawn
chat_mode:  resq 1
n_pass_prompt: resq 1
cur_n:      resq 1                              ; the current pass's tokens
n_drawn:    resq 1                              ; the reply's tokens drawn
stop_why:   resq 1                              ; 1 end of generation, 2 the token limit, 3 no list, 4 full
stop_tok:   resq 1
stop_pos:   resq 1
t_pass0:    resq 1
t_first:    resq 1
t_ready:    resq 1
n_seq:      resq 1
res_i:      resq 1                              ; card 8's results: which one
ps:         resq 5                              ; gp10x_pass_small's state (PS) and out record (PO)
po:         resq 4
ps_cells:   resd PS_CAP_ROWS
ps_idxs:    resd PS_CAP_ROWS * 4
ps_chg:     resd PS_CAP_ROWS
pos_b:      resd 64
row_b:      resq 16
rng_b:      resd 32
kp_b:       resd 65536
kp_n:       resq 1
mt:         resb 2560                           ; the sampler's std::mt19937 (gp10x_rng.asm: 2,504 bytes)
draw_f:     resd 4
emb_raw:    resb EMB_ROW + 64
ple_ids:    resd 64
alignb 16
emb_f:      resd EMB_BLOCKS * 256 * 4           ; up to 4 tokens a pass
ple_raw:    resb PLE_NROWS * PLE_ROW + 64
alignb 16
ple_f:      resd PLE_NROWS * PLE_BLOCKS * 32 * 4
shift_cur:  resq 1                              ; LA76: this pass and card's copy and slot ranges, or 0
rin_len:    resq 1
rin_buf:    resb 65536                          ; a card's reply inputs, as uploaded, for reply_in/
hold_path:  resq 1                              ; LA79: --hold's state file, or 0
nskip:      resq 1                              ; buffers not compared (no dump, or a resumed run)
cskip:      resq 1                              ; the same, on the current card in this pass
ragree:     resq 1                              ; reply tokens as Miner Llama's from the start
path:       resb 1024
t_ts:       resq 2
t0:         resq 1

section .text
global _start
_start:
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
    mov     [argv1], rax
    mov     rax, [chat_state]
    mov     [argv2], rax
    lea     rax, [chat_shard3]
    mov     [argv3], rax
    call    loop_plan_first                     ; every prompt pass has a list, else it ends here (a chat plans
                                                ; each turn)
    cmp     qword [chat_mode], CHAT_INPUTS
    je      chat_inputs_only
    cmp     dword [g_resumed], 0                ; LA94: a resumed run goes on from the holder's setup
    jne     .resumed
.setup:
    mov     r15d, 1                             ; 1: the model and the nine cards
    mov     qword [cur_k], 0
    mov     rdi, [argv1]
    call    gguf_open
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    xor     r12d, r12d
.init:
    mov     [cur_k], r12
    mov     edi, r12d
    call    gpu_init
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    cmp     r12d, N_CARDS
    jb      .init
    inc     r15d                                ; 2: the whole model, at Miner Llama's offsets
    call    now_ms
    mov     [t0], rax
    lea     rbx, [ld]
    lea     rax, [split]
    mov     [rbx + 0], rax
    mov     dword [rbx + 8], N_CARDS
    lea     rdi, [k_blocks]
    call    gguf_find_kv
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [rbx + 12], eax
    mov     dword [rbx + 16], 99
    mov     dword [rbx + 20], STAGING
    lea     rax, [place]
    mov     [rbx + 24], rax
    lea     rax, [vaddr]
    mov     [rbx + 32], rax
    mov     dword [rbx + 168], 0                ; LD_ONLY 0: every card
    mov     rdi, rbx
    call    gp10x_load_model
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     edi, 2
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
    mov     qword [cur_k], 0
    mov     qword [cur_r], 0
    mov     qword [hop_have], 0
.card:
    mov     rax, [cur_r]
    cmp     rax, N_REC
    jae     .setup_done
    mov     r15d, 3
    call    load_card                           ; the record, its card selected, its tables
    cmp     qword [cur_rec + CR_NMOD], MAXMOD
    ja      .fail
    cmp     qword [cur_rec + CR_NKERN], MAXKERN
    ja      .fail
    cmp     qword [cur_rec + CR_NREG], MAXREG
    ja      .fail
    xor     eax, eax
    mov     [nlaunch], rax
    mov     [nother], rax
    mov     [nodd], rax
    mov     [nrouter], rax
    mov     [ndiff], rax
    xor     r12d, r12d
.mod:
    cmp     r12, [cur_rec + CR_NMOD]
    jae     .kern
    mov     rax, [cur_rec + CR_MODS]
    mov     rdi, [rax + r12 * 8]
    imul    esi, r12d, MR_SIZE
    mov     rax, [cur_mr]
    add     rsi, rax
    call    gp10x_module_load
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    jmp     .mod
.kern:
    xor     r12d, r12d
.kn:
    cmp     r12, [cur_rec + CR_NKERN]
    jae     .bufs
    mov     rax, r12
    shl     rax, 4
    mov     rcx, [cur_rec + CR_KERN]
    add     rcx, rax
    imul    edi, [rcx], MR_SIZE
    mov     rax, [cur_mr]
    add     rdi, rax
    mov     rsi, [rcx + 8]
    call    gp10x_module_find
    mov     r14, r12
    test    eax, eax
    js      .fail
    mov     rcx, [cur_kix]
    mov     [rcx + r12 * 4], eax
    inc     r12d
    jmp     .kn
.bufs:
    inc     r15d                                ; 4: the buffers, filled with their "before" dumps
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
    mov     rdi, [cur_rec + CR_NOPS]
    inc     rdi
    shl     rdi, 12                             ; a slot a launch, and one more
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC   ; LA79: in card memory
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [cmd], rax
    mov     edi, PB_BYTES
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC   ; LA79: in card memory
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [pb], rax
    mov     [pbcur], rax
    push    rax
    mov     edi, SCRATCH
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [scratch], rax
    pop     rax
    mov     qword [rax + PB_BYTES - 0x100], 0
    mov     qword [seq], 0
    xor     r12d, r12d
.ba:
    cmp     r12, [cur_rec + CR_NREG]
    jae     .setup_next
    mov     rax, r12
    shl     rax, 5
    mov     rbx, [cur_rec + CR_REG]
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
    and     rdi, -0x100
    xor     esi, esi
    call    gpu_alloc
    mov     r14, r12
    test    rax, rax
    jz      .fail
    mov     rcx, [cur_regva]
    mov     [rcx + r12 * 8], rax
    mov     rdi, [rbx + 8]                      ; (today: the census's "before" dump)
    mov     rsi, rax                            ; the buffer on the card
    mov     rdx, [rbx]                          ; its bytes
    mov     rcx, r12                            ; its region
    call    start_state                         ; SEAM (LA86): the buffer as it stands before the prompt
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    jmp     .ba

.setup_next:
    call    save_card
    inc     qword [cur_r]
    jmp     .card
.setup_done:
    cmp     qword [hold_path], 0                ; LA94 (LA79's hold): the state written, then the cards held until stopped
    je      .no_hold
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
    mov     rdi, [hold_path]
    call    gp10x_hold_save
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    call    gp10x_hold_wait
.no_hold:
    mov     r15d, 8                             ; 8: the input code (the shards, the tables, the generator)
    call    chat_setup
    mov     r14, rax
    test    rax, rax
    jnz     .fail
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
%ifdef TIMELINE
    lea     rdi, [tl_hdr + 8]                   ; the first pass's TSC and clock
    call    tl_clock
%endif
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
    mov     qword [pass_k], 0
    cmp     qword [loop_on], 0                  ; LA97: a chat's first turn
    je      .pass
    call    loop_turn
    test    rax, rax
    jz      .loop_end
.pass:
    TL      1, [pass_k]
%ifdef EXPERIMENTS
    call    exp_pick
%endif
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
    mov     qword [cmp_pass], 0
    call    chat_rows_now                       ; LA99: this pass's rows asked for all at once
    call    chat_pass_inputs                    ; this pass's inputs, made by the port's input code
    TL      2, [pass_k]
    call    chat_prefetch                       ; LA99: the next prompt pass's rows asked for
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
    TL      3, [cur_k]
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
    TL      4, [cur_k]
    call    ka_stop                             ; LA99: this card's keep-alive block ends
    xor     r12d, r12d
.rpin:
    ; each input the record names (its place, its kind) from the input code's buffers, onto the card through the
    ; staging buffer
.rpin_e:
    cmp     r12, [cur_rec + CR_NIN]
    jae     .rpin_done
    imul    rax, r12, 24
    mov     rbx, [cur_rec + CR_PIN]
    add     rbx, rax                            ; region, delta, bytes
    mov     rcx, [cur_rec + CR_PINNAMES]        ; (its kinds: kind, constant bytes)
    mov     rax, r12
    shl     rax, 4
    mov     rsi, [rcx + rax + 8]
    mov     rax, [rcx + rax]
    mov     rdx, [rbx + 16]
    call    reply_src
    mov     r14, r12
    cmp     rdx, [rbx + 16]
    jne     .fail                               ; the input code made another size than Miner Llama uploaded
    mov     rdi, [stage]                        ; LA99: staged at its own place, queued (cb_add)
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
    inc     r12d
    jmp     .rpin_e
.rpin_done:

.ops:
    ; the hop into this card (cards 1 to 8): the bytes the previous card produced, written where the list's hop
    ; receive left them
    cmp     qword [cur_rec + CR_HIN_REG], -1
    je      .hop_in_done
    mov     rax, [cur_rec + CR_HIN_BYTES]
    cmp     rax, [hop_have]
    jne     .hop_missing
    mov     edi, [cur_rec + CR_HIN_REG]
    mov     rsi, [cur_rec + CR_HIN_DELTA]
    call    reg_addr
    mov     r13, rax
.hop_write:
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
.hop_missing:
    mov     r14, rax
    jmp     .fail
.hop_in_done:
    call    cb_go                               ; LA99: the card's inputs and hop in, one batch, waited for
    TL      6, [hop_have]
    inc     r15d                                ; 5: the window's operations, in order
    xor     r12d, r12d                          ; op
.op:
    cmp     r12, [cur_rec + CR_NOPS]
    jae     .ops_done
    mov     rax, r12
    shl     rax, 6
    mov     rbx, [cur_rec + CR_OPS]
    add     rbx, rax
    mov     eax, [rbx + OP_KIND]
    test    eax, eax
    jz      .launch
    cmp     eax, 5
    je      .launch                             ; a router check: a launch, then its output to a file
    cmp     dword [warm_only], 0                ; LA99: the warm-up makes no copy
    jne     .op_next
    call    flush                               ; the launches before it are done
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     qword [nother]
    TL      12, [rbx + OP_KIND]
    mov     eax, [rbx + OP_KIND]
    cmp     eax, 1
    je      .copy
    cmp     eax, 2
    je      .peek
    cmp     eax, 4
    je      .copy2d
    ; 3: a fill: the byte value from host memory, by the copy engine
    mov     rdi, [stage]
    mov     eax, [rbx + OP_VAL]
    mov     rcx, [rbx + OP_N]
    cmp     rcx, CHUNK
    ja      .fail
    rep     stosb
    sfence
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     rdi, rax
    mov     rsi, [stage]
    mov     rdx, [rbx + OP_N]
    call    dma_any
    jmp     .op_next
.copy:
    mov     edi, [rbx + OP_SREG]
    mov     rsi, [rbx + OP_SDELTA]
    call    reg_addr
    push    rax
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    pop     rsi
    mov     rdi, rax
    mov     rdx, [rbx + OP_N]
    mov     rax, rsi
    or      rax, rdi
    or      rax, rdx
    test    eax, 3
    jnz     .copy_odd
    call    dma_any
    jmp     .op_next
.copy_odd:
    ; a source or size not on a 4-byte step (ggml_cpy of a view into an F16 tensor): read the 256-byte-aligned
    ; span around it into host memory, move it down on the CPU, then copy it to the destination from there
    test    edi, 3
    jnz     .fail                               ; (a destination off a 4-byte step is not handled)
    push    rdi                                 ; the destination
    push    rdx                                 ; the bytes
    mov     rax, rsi
    and     rax, -0x100
    push    rsi
    sub     [rsp], rax                          ; [rsp]: the source's offset in the span
    lea     rdx, [rdx + 0xff]
    add     rdx, [rsp]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     rsi, rax
    mov     rdi, [stage]
    call    dma_any                        ; the span, card -> host
    pop     rsi
    add     rsi, [stage]
    mov     rdi, [stage]
    mov     rcx, [rsp]
    rep     movsb                               ; down to the buffer's start
    sfence
    pop     rdx
    pop     rdi
    mov     rsi, [stage]
    call    dma_any                        ; host -> the destination
    inc     qword [nodd]
    jmp     .op_next
.copy2d:
    ; a 2-D copy (cudaMemcpy2DAsync: h rows of w bytes, the source's rows sp bytes apart, the destination's dp): the
    ; source's span and the destination's, each read 256-byte aligned into host memory (the staging buffer, fbuf), the
    ; rows moved on the CPU, the destination's span written back
    mov     edi, [rbx + OP_SREG]
    mov     rsi, [rbx + OP_SDELTA]
    call    reg_addr
    mov     r13, rax                            ; the source
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     r14, rax                            ; the destination
    cmp     dword [g_copy_cpu], 0               ; LA99: on the copy engine, unless the copies are the CPU's (LA81)
    jne     .c2host
    mov     rdi, r14
    mov     rsi, r13
    call    ce_copy2d
    inc     qword [nodd]
    jmp     .op_next
.c2host:
    mov     eax, [rbx + OP_H]
    dec     eax
    imul    eax, [rbx + OP_SP]
    add     eax, [rbx + OP_W]                   ; the source's span
    mov     rcx, r13
    and     rcx, 0xff
    lea     rdx, [rax + rcx + 0xff]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     [c2_spre], rcx
    mov     rsi, r13
    and     rsi, -0x100
    mov     rdi, [stage]
    call    dma_any
    mov     eax, [rbx + OP_H]
    dec     eax
    imul    eax, [rbx + OP_DP]
    add     eax, [rbx + OP_W]                   ; the destination's span
    mov     rcx, r14
    and     rcx, 0xff
    lea     rdx, [rax + rcx + 0xff]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     [c2_dpre], rcx
    mov     [c2_dlen], rdx
    mov     rsi, r14
    and     rsi, -0x100
    mov     [c2_dbase], rsi
    mov     rdi, [fbuf]
    call    dma_any
    mov     rsi, [stage]
    add     rsi, [c2_spre]
    mov     rdi, [fbuf]
    add     rdi, [c2_dpre]
    mov     r8d, [rbx + OP_H]
.c2row:
    test    r8d, r8d
    jz      .c2done
    push    rsi
    push    rdi
    mov     ecx, [rbx + OP_W]
    rep     movsb
    pop     rdi
    pop     rsi
    mov     eax, [rbx + OP_SP]
    add     rsi, rax
    mov     eax, [rbx + OP_DP]
    add     rdi, rax
    dec     r8d
    jmp     .c2row
.c2done:
    sfence
    mov     rdi, [c2_dbase]
    mov     rsi, [fbuf]
    mov     rdx, [c2_dlen]
    call    dma_any
    inc     qword [nodd]
    jmp     .op_next
.peek:
    mov     edi, 2
    lea     rsi, [s_cpeek]
    call    chat_str
    mov     edi, 2
    jmp     .exit
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     rsi, rax
    mov     rdi, [rbx + OP_SDELTA]              ; the peek's file
    mov     rdx, [rbx + OP_N]
    call    file_to_vram
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    jmp     .op_next
.launch:
    TL      7, r12d
    inc     qword [nlaunch]
    mov     r13, r12
    shl     r13, 12
    add     r13, [cmd]                          ; the launch's slot
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     eax, [rbx + OP_GX]
    mov     [rsi + LP_GRID_X], eax
    mov     eax, [rbx + OP_GX + 4]
    mov     [rsi + LP_GRID_Y], eax
    mov     eax, [rbx + OP_GX + 8]
    mov     [rsi + LP_GRID_Z], eax
    mov     eax, [rbx + OP_GX + 12]
    mov     [rsi + LP_BLOCK_X], eax
    mov     eax, [rbx + OP_GX + 16]
    mov     [rsi + LP_BLOCK_Y], eax
    mov     eax, [rbx + OP_GX + 20]
    mov     [rsi + LP_BLOCK_Z], eax
    mov     eax, [rbx + OP_SMEM]
    mov     [rsi + LP_SMEM], eax
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r13 + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    lea     rax, [r13 + 0xf00]
    mov     [rsi + LP_RELEASE0_VA], rax
    mov     dword [rsi + LP_RELEASE0_PAYLOAD], 0x5106
    ; the kernel: its module record and index
    mov     eax, [rbx + OP_KIDX]
    mov     ecx, eax
    shl     rcx, 4
    mov     rdx, [cur_rec + CR_KERN]
    imul    r9d, [rdx + rcx], MR_SIZE
    mov     rdx, [cur_mr]
    add     r9, rdx                             ; the module record
    mov     rdx, [cur_kix]
    mov     r10d, [rdx + rax * 4]               ; the kernel's index in it
    push    r9
    push    r10
    mov     rdi, r9
    mov     esi, r10d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    lea     rsi, [lp]
    mov     [rsi + LP_CB0_SIZE], eax
    pop     rdx                                 ; kernel index
    pop     rsi                                 ; module record
    lea     rdi, [slot_h]                       ; LA99: the slot built in host memory, then written (slot_write)
    lea     rcx, [lp]
    call    gp10x_module_qmd
    TL      8, r12d
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    lea     rdi, [slot_h + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     rdi, [slot_h + 0x100 + 0x140]       ; the census's block (pointers zeroed), then its pointers
    mov     rsi, [rbx + OP_BLOB]
    mov     ecx, [rbx + OP_BYTES]
    mov     r14, -5
    cmp     ecx, 0x1000 - 0x240
    ja      .fail
    rep     movsb
    mov     ecx, [rbx + OP_NREL]
    mov     r8, [rbx + OP_REL]
.rel:
    test    ecx, ecx
    jz      .rel_done
    push    rcx
    push    r8
    mov     edi, [r8 + 4]                       ; region (-1: the weights)
    mov     rsi, [r8 + 8]                       ; delta
    call    reg_addr
    pop     r8
    pop     rcx
    mov     edx, [r8]                           ; offset in the block
    lea     rdi, [slot_h]
    mov     [rdi + 0x100 + 0x140 + rdx], rax
    add     r8, 16
    dec     ecx
    jmp     .rel
.rel_done:
%ifdef EXPERIMENTS
    call    exp_qmd
%endif
    call    slot_write                          ; LA99: to the card, the bytes that changed
    cmp     dword [warm_only], 0                ; LA99: the warm-up pushes nothing
    jne     .op_next
    ; wait for the previous launch, then this one
    mov     rdi, [pbcur]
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
    mov     rsi, r13
    call    gp10x_push_launch
    mov     [pbcur], rax
%ifdef EXPERIMENTS
.x_nopush:
    mov     rax, [pbcur]
%endif
    TL      9, r12d
    cmp     dword [rbx + OP_KIND], 5
    je      .router_out
    mov     rcx, [pb]
    sub     rax, rcx
    mov     rdx, rax                            ; LA99: every SEG_BYTES, the launches pushed so far to the card
    sub     rdx, [pbsubo]
%ifdef EXPERIMENTS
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
    mov     rdi, rcx
    add     rdi, [pbsubo]
    mov     [pbsubo], rax
    mov     rsi, rdx
    shr     rsi, 2
    push    rax
    push    rax
    TL      13, r12d
    call    gpu_submit_compute                  ; (a segment: no release, no wait)
    pop     rax
    pop     rax
.seg_done:
    cmp     rax, PB_BYTES - 0x400
    jb      .op_next
    call    flush                               ; a full push buffer
    mov     r14, rax
    test    rax, rax
    jnz     .fail
.op_next:
    TL      19, r12d
    inc     r12d
    jmp     .op
.router_out:
    mov     edi, 2
    lea     rsi, [s_cpeek]
    call    chat_str
    mov     edi, 2
    jmp     .exit
    dec     qword [nlaunch]
    call    flush
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     rdi, [stage]
    mov     rsi, [scratch]
    mov     edx, SCRATCH
    call    dma_any
    mov     rax, [nrouter]
    mov     rcx, [cur_rec + CR_RFILES]
    mov     rdi, [rcx + rax * 8]
    inc     qword [nrouter]
    mov     rsi, [stage]
    mov     edx, SCRATCH
    call    write_out
    mov     r14, rax
    test    rax, rax
    js      .fail
    jmp     .op_next
.ops_done:
    cmp     dword [warm_only], 0
    jne     .warm_next
    call    flush
    TL      14, [cur_k]
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    cmp     qword [cmp_pass], 0
    je      .card_hop
    mov     r15d, 6                             ; 6: every buffer against its "after" dump
    mov     qword [cskip], 0
    xor     r12d, r12d
.cmp:
    cmp     r12, [cur_rec + CR_NREG]
    jae     .summary
    mov     rax, r12
    shl     rax, 5
    mov     rbx, [cur_rec + CR_REG]
    add     rbx, rax
    lea     rdi, [s_b]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_sp]
    call    sys_write_str
    mov     rdi, [rbx]
    call    sys_print_u64
    cmp     dword [g_resumed], 0                ; LA79: no compares in a resumed run (20 GB through the window)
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
    lea     rdi, [s_same]
    call    sys_write_str
    jmp     .cmp_next
.cmp_skip:
    inc     qword [nskip]
    inc     qword [cskip]
    lea     rdi, [s_skip]
    call    sys_write_str
    jmp     .cmp_next
.cmp_fail:
    mov     r14, rax
    jmp     .fail
.cmp_diff:
    inc     qword [ndiff]
    push    rax
    lea     rdi, [s_differs]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_words]
    call    sys_write_str
    mov     rdi, [cmp_first]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [cmp_got]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, [cmp_want]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    xor     r13d, r13d                          ; its runs
.runs:
    cmp     r13, [nruns]
    jae     .runs_end
    cmp     r13, MAX_RUNS
    jae     .runs_more
    lea     rdi, [s_run]
    call    sys_write_str
    mov     rax, r13
    shl     rax, 4
    lea     rcx, [runs]
    mov     rdi, [rcx + rax]
    call    sys_print_u64
    lea     rdi, [s_to]
    call    sys_write_str
    mov     rax, r13
    shl     rax, 4
    lea     rcx, [runs]
    mov     rdi, [rcx + rax + 8]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    inc     r13
    jmp     .runs
.runs_more:
    lea     rdi, [s_runs]
    call    sys_write_str
    mov     rdi, [nruns]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
.runs_end:
    xor     r13d, r13d                          ; the first differing words, both values
.dw:
    cmp     r13, [ndw]
    jae     .dw_end
    lea     rdi, [s_dw]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax + 8]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax + 16]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    inc     r13
    jmp     .dw
.dw_end:
.cmp_next:
    inc     r12d
    jmp     .cmp
.summary:
    ; the card's summary; its hop out kept for the next card; card 8's results shown
    lea     rdi, [s_card]
    call    sys_write_str
    mov     rdi, [cur_k]
    call    sys_print_u64
    lea     rdi, [s_sum1]
    call    sys_write_str
    mov     rdi, [nlaunch]
    call    sys_print_u64
    lea     rdi, [s_sum2]
    call    sys_write_str
    mov     rdi, [nother]
    call    sys_print_u64
    lea     rdi, [s_sum3]
    call    sys_write_str
    cmp     qword [ndiff], 0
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
    call    sys_write_str
    jmp     .card_hop
.card_some:
    mov     rdi, [ndiff]
    call    sys_print_u64
    lea     rdi, [s_ndiff]
    call    sys_write_str
    mov     rax, [ndiff]
    add     [ndiff_all], rax
.card_hop:
    mov     qword [hop_have], 0
    cmp     qword [cur_rec + CR_HOUT_REG], -1
    je      .card_results
    mov     rdx, [cur_rec + CR_HOUT_BYTES]
    cmp     rdx, HOPBUF
    ja      .fail
    mov     edi, [cur_rec + CR_HOUT_REG]
    mov     rsi, [cur_rec + CR_HOUT_DELTA]
    call    reg_addr
    mov     rsi, rax
    mov     rdi, [stage]
    mov     rdx, [cur_rec + CR_HOUT_BYTES]
    call    dma_any                        ; the hop's bytes as the port computed them
    TL      15, [cur_rec + CR_HOUT_BYTES]
    lea     rdi, [hopbuf]
    mov     rsi, [stage]
    mov     rcx, [cur_rec + CR_HOUT_BYTES]
    mov     [hop_have], rcx
    rep     movsb
.card_results:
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
    TL      16, [n_drawn]
.card_next:
    TL      17, [cur_k]
%ifdef EXPERIMENTS
    call    exp_prof_out
%endif
    call    ka_start                            ; LA99: the card's keep-alive block until its next part
    call    save_card
    inc     qword [cur_k]
    cmp     qword [cur_k], N_CARDS
    jb      .pcard
.pass_next:
    TL      18, [pass_k]
    call    loop_pass_done                      ; LA97: the cards' tokens; a Ctrl-C ends the reply here
    inc     qword [pass_k]
    call    chat_next                           ; another pass? (the stop, the list for it)
    test    rax, rax
    jnz     .pass
.all_done:
    call    ka_stop_all
%ifdef TIMELINE
    call    tl_write
%endif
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
.hold:                                          ; LA94: --hold <state file> <first GGUF shard> <start state>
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
    cmp     dword [rax], '--ch'                 ; LA97: --chat after the resume
    jne     .rnot_chat
    cmp     dword [rax + 3], 'hat'
    je      .rchat
.rnot_chat:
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
.rchat:
    lea     rdi, [rbx - 2]                      ; argv + 2: (the state file,) the first shard, the options
    lea     rsi, [rbp + 16]
    call    loop_cli
    jmp     .args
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
.exit:
    mov     eax, 60
    syscall

; chat_plan(): the prompt in passes as the server's -ub 4 cuts it (4 tokens each, the last the 1 to 4 left), each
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
    call    pass_walk_begin                     ; LA97: the walk kept: the run walks the same passes again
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
    call    pass_walk_end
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
    add     esi, [loop_s0]                      ; LA97: the turn's first position fed (0 for one message)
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
    call    loop_text                           ; LA97: a chat keeps and shows it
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

; save_card(): the current record's state into the per-record arrays (cur_r)
save_card:
    mov     rcx, [cur_r]
    mov     rax, [stage]
    lea     rdx, [pc_stage]
    mov     [rdx + rcx * 8], rax
    mov     rax, [fbuf]
    lea     rdx, [pc_fbuf]
    mov     [rdx + rcx * 8], rax
    mov     rax, [cmd]
    lea     rdx, [pc_cmd]
    mov     [rdx + rcx * 8], rax
    mov     rax, [pb]
    lea     rdx, [pc_pb]
    mov     [rdx + rcx * 8], rax
    mov     rax, [pbcur]
    lea     rdx, [pc_pbcur]
    mov     [rdx + rcx * 8], rax
    mov     rax, [seq]
    lea     rdx, [pc_seq]
    mov     [rdx + rcx * 8], rax
    mov     rax, [scratch]
    lea     rdx, [pc_scratch]
    mov     [rdx + rcx * 8], rax
    ret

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
    call    rec_fetch                           ; SEAM (LA85): the record from its template (gp10x_chat_seams.inc)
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
    lea     rdx, [pc_stage]
    mov     rax, [rdx + rcx * 8]
    mov     [stage], rax
    lea     rdx, [pc_fbuf]
    mov     rax, [rdx + rcx * 8]
    mov     [fbuf], rax
    lea     rdx, [pc_cmd]
    mov     rax, [rdx + rcx * 8]
    mov     [cmd], rax
    lea     rdx, [pc_pb]
    mov     rax, [rdx + rcx * 8]
    mov     [pb], rax
    lea     rdx, [pc_pbcur]
    mov     rax, [rdx + rcx * 8]
    mov     [pbcur], rax
    lea     rdx, [pc_seq]
    mov     rax, [rdx + rcx * 8]
    mov     [seq], rax
    lea     rdx, [pc_scratch]
    mov     rax, [rdx + rcx * 8]
    mov     [scratch], rax
    xor     eax, eax
    mov     [nlaunch], rax
    mov     [nother], rax
    mov     [nodd], rax
    mov     [nrouter], rax
    mov     [ndiff], rax
    pop     rbx
    ret

; flush() -> rax = 0: submit the push buffer's launches with a semaphore release after them, wait for it, start over
; (nothing to do when it is empty); clobbers rcx, rdx, rsi, rdi, r8-r11
flush:
    mov     rdi, [pbcur]
    mov     rax, [pb]
    cmp     rdi, rax
    je      .empty
    inc     qword [seq]
    lea     rsi, [rax + PB_BYTES - 0x100]
    mov     rdx, [seq]
    call    gp10x_push_sem_release
    mov     rdi, [pb]
    add     rdi, [pbsubo]                       ; LA99: from the first byte not yet submitted
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    TL      10, [seq]
    call    gpu_submit_compute
    mov     rdi, [pb]
    add     rdi, PB_BYTES - 0x100
    mov     rsi, [seq]
%ifdef EXPERIMENTS
    call    exp_wait
%else
    call    gpu_wait_u64
%endif
    TL      11, [seq]
    mov     rax, [pb]
    mov     [pbcur], rax
    mov     qword [pbsubo], 0
.empty:
    xor     eax, eax
    ret

; ce_copy2d(rdi = destination, rsi = source, rbx = the operation: OP_H rows of OP_W bytes, the source's rows OP_SP
; bytes apart, the destination's OP_DP): LA99: one copy by the selected card's copy engine (PASCAL_DMA_COPY_B, pitch
; to pitch, multi-line, flushed), then a semaphore release, waited for; the push buffer and semaphore gpu_dma_copy
; uses. Clobbers rax, rcx, rdx, rsi, rdi, r8-r11
ce_copy2d:
    mov     r8, [g_gpu_cur]
    mov     r9, [r8 + GPU_INIT_PB_VA]           ; the push buffer at +0, the semaphore at +0x8000
    inc     qword [r8 + GPU_SEM_SEQ]
    mov     r10, [r8 + GPU_SEM_SEQ]
    mov     dword [r9], PUSH_INCR(SUBCH_COPY, NVC1B5_OFFSET_IN_UPPER, 8)
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [r9 + 4], eax                       ; OFFSET_IN_UPPER, _LOWER
    mov     [r9 + 8], esi
    mov     rax, rdi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [r9 + 12], eax                      ; OFFSET_OUT_UPPER, _LOWER
    mov     [r9 + 16], edi
    mov     eax, [rbx + OP_SP]
    mov     [r9 + 20], eax                      ; PITCH_IN
    mov     eax, [rbx + OP_DP]
    mov     [r9 + 24], eax                      ; PITCH_OUT
    mov     eax, [rbx + OP_W]
    mov     [r9 + 28], eax                      ; LINE_LENGTH_IN
    mov     eax, [rbx + OP_H]
    mov     [r9 + 32], eax                      ; LINE_COUNT
    mov     dword [r9 + 36], PUSH_INCR(SUBCH_COPY, NVC1B5_LAUNCH_DMA, 1)
    mov     dword [r9 + 40], NVC1B5_LAUNCH_COPY_FLUSHED | (1 << 9)   ; + MULTI_LINE_ENABLE
    lea     rsi, [r9 + 0x8000]
    lea     rdi, [r9 + 44]
    mov     edx, r10d
    call    gp10x_push_sem_release
    push    r9
    push    r10
    mov     rdi, r9
    sub     rax, r9
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_copy
    pop     rsi
    pop     rdi
    add     rdi, 0x8000
    jmp     gpu_wait_u64

; slot_write(r13 = a launch's slot in card memory, rbx = its operation, r12 = its index; slot_h built): LA99: the
; slot's bytes [0, 0x240 + OP_BYTES) to the card, only those that differ from the record's host shadow of the slot
; (what this process last wrote there). The record's shadow is made on its first launch (fresh memory, SHD_STRIDE
; bytes an operation, the last 8 the operation's "valid" mark); a slot not yet written, or one too big for the
; shadow, is written whole. Clobbers rax, rcx, rdx, rsi, rdi, r8-r11
slot_write:
    mov     ecx, [rbx + OP_BYTES]
    add     ecx, 0x240                          ; the bytes
    mov     rax, [cur_r]
    lea     rdx, [pc_shd]
    mov     rsi, [rdx + rax * 8]
    test    rsi, rsi
    jnz     .have
    push    rcx
    push    rcx
    mov     rsi, [cur_rec + CR_NOPS]            ; mmap(0, (ops + 1) * SHD_STRIDE, read | write, private | anonymous)
    inc     rsi
    imul    rsi, rsi, SHD_STRIDE
    xor     edi, edi
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9
    syscall
    pop     rcx
    pop     rcx
    cmp     rax, -4096
    ja      .whole                              ; (no memory: every slot written whole)
    mov     rsi, rax
    mov     rax, [cur_r]
    lea     rdx, [pc_shd]
    mov     [rdx + rax * 8], rsi
.have:
    mov     rax, r12
    imul    rax, rax, SHD_STRIDE
    add     rsi, rax                            ; this operation's shadow
    cmp     ecx, SHD_STRIDE - 8
    ja      .big
    cmp     qword [rsi + SHD_STRIDE - 8], 1
    jne     .first
    lea     rdi, [slot_h]
    xor     edx, edx
.q:
    lea     rax, [rdx + 8]
    cmp     rax, rcx
    ja      .tail
    mov     rax, [rdi + rdx]
    cmp     rax, [rsi + rdx]
    je      .qn
    mov     [rsi + rdx], rax
    mov     [r13 + rdx], rax
.qn:
    add     rdx, 8
    jmp     .q
.tail:
    cmp     rdx, rcx
    jae     .ret
    mov     al, [rdi + rdx]
    cmp     al, [rsi + rdx]
    je      .tn
    mov     [rsi + rdx], al
    mov     [r13 + rdx], al
.tn:
    inc     rdx
    jmp     .tail
.first:
    mov     qword [rsi + SHD_STRIDE - 8], 1     ; the shadow takes the slot's bytes
    push    rcx
    mov     rdi, rsi
    lea     rsi, [slot_h]
    rep     movsb
    pop     rcx
    jmp     .whole
.big:
    mov     qword [rsi + SHD_STRIDE - 8], 0     ; too big for the shadow: no longer valid
.whole:
    mov     rdi, r13
    lea     rsi, [slot_h]
    rep     movsb
.ret:
    ret

; reg_addr(edi = region, -1 the weights, -2 the scratch buffer; rsi = delta) -> rax = the address on the card
reg_addr:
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
.w:
    push    rcx
    mov     rcx, [cur_k]
    lea     rax, [g_ld_base]
    mov     rax, [rax + rcx * 8]
    pop     rcx
    add     rax, rsi
    ret
.s:
    mov     rax, [scratch]
    add     rax, rsi
    ret

; write_out(rdi = file name in the snapshot folder, rsi = bytes, edx = count) -> rax = 0, or < 0
write_out:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    mov     rbx, rdi
    lea     rdi, [path]
    mov     rsi, [argv2]
.c1:
    mov     al, [rsi]
    test    al, al
    jz      .slash
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .c1
.slash:
    mov     byte [rdi], '/'
    inc     rdi
.c2:
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    test    al, al
    jnz     .c2
    mov     eax, 2                              ; open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644)
    lea     rdi, [path]
    mov     esi, 0x241
    mov     edx, 0o644
    syscall
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     eax, 1                              ; write
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, r13d
    syscall
    push    rax
    mov     eax, 3
    mov     edi, ebx
    syscall
    pop     rax
    cmp     rax, r13
    jne     .short
    xor     eax, eax
    jmp     .ret
.short:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; open_in(rdi = file name in the snapshot folder) -> rax = fd, or < 0
open_in:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [path]
    mov     rsi, [argv2]
.c1:
    mov     al, [rsi]
    test    al, al
    jz      .slash
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .c1
.slash:
    mov     byte [rdi], '/'
    inc     rdi
.c2:
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    test    al, al
    jnz     .c2
    mov     eax, 2                              ; open(path, O_RDONLY)
    lea     rdi, [path]
    xor     esi, esi
    xor     edx, edx
    syscall
    pop     rbx
    ret

; read_full(edi = fd, rsi = buffer, rdx = bytes) -> rax = 0, or < 0 (a short file or an error)
read_full:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.r:
    test    r13, r13
    jz      .ok
    xor     eax, eax                            ; read
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    jle     .bad
    add     r12, rax
    sub     r13, rax
    jmp     .r
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; file_to_vram(rdi = file name, rsi = card address, rdx = bytes) -> rax = 0, or < 0; through the staging buffer
file_to_vram:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdx
    call    open_in
    test    rax, rax
    js      .ret
    mov     ebx, eax
.chunk:
    test    r13, r13
    jz      .done
    mov     r14, r13
    cmp     r14, CHUNK
    jbe     .sz
    mov     r14d, CHUNK
.sz:
    mov     edi, ebx
    mov     rsi, [stage]
    mov     rdx, r14
    call    read_full
    test    rax, rax
    js      .close
    mov     rdi, r12
    mov     rsi, [stage]
    mov     rdx, r14
    call    dma_any
    add     r12, r14
    sub     r13, r14
    jmp     .chunk
.done:
    xor     eax, eax
.close:
    push    rax
    mov     eax, 3                              ; close
    mov     edi, ebx
    syscall
    pop     rax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; compare_file(rdi = file name, rsi = card address, rdx = bytes) -> rax = 4-byte words that differ (0: the same), or
; < 0 on an error; the first difference's offset and both words in cmp_first, cmp_got, cmp_want
compare_file:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, rsi
    mov     r13, rdx
    xor     r15d, r15d                          ; words that differ
    xor     ebp, ebp                            ; offset of this chunk
    mov     qword [cmp_first], -1
    mov     qword [nruns], 0
    mov     qword [ndw], 0
    call    open_in
    test    rax, rax
    js      .ret
    mov     ebx, eax
.chunk:
    test    r13, r13
    jz      .done
    mov     r14, r13
    cmp     r14, CHUNK
    jbe     .sz
    mov     r14d, CHUNK
.sz:
    mov     rdi, [stage]                        ; the card's bytes
    mov     rsi, r12
    mov     rdx, r14
    call    dma_any
    mov     edi, ebx                            ; Miner Llama's
    mov     rsi, [fbuf]
    mov     rdx, r14
    call    read_full
    test    rax, rax
    js      .close
    mov     rsi, [stage]
    mov     rdi, [fbuf]
    xor     ecx, ecx
.w:
    lea     rax, [rcx + 4]
    cmp     rax, r14
    ja      .tail
    mov     eax, [rsi + rcx]
    cmp     eax, [rdi + rcx]
    je      .wn
    inc     r15
    cmp     qword [cmp_first], -1
    jne     .run
    lea     rdx, [rbp + rcx]
    mov     [cmp_first], rdx
    mov     [cmp_got], rax
    mov     edx, [rdi + rcx]
    mov     [cmp_want], rdx
.run:                                           ; the runs of differences (gaps under 256 bytes joined)
    mov     r8, [ndw]                           ; and the first MAX_DW differing words themselves
    cmp     r8, MAX_DW
    jae     .run_r
    imul    r8, r8, 24
    lea     r9, [dws]
    lea     rdx, [rbp + rcx]
    mov     [r9 + r8], rdx
    mov     eax, [rsi + rcx]
    mov     [r9 + r8 + 8], rax
    mov     eax, [rdi + rcx]
    mov     [r9 + r8 + 16], rax
    inc     qword [ndw]
.run_r:
    lea     rdx, [rbp + rcx]
    mov     r8, [nruns]
    test    r8, r8
    jz      .newrun
    cmp     r8, MAX_RUNS
    ja      .wn                                 ; (past the kept runs: counted in nruns only once)
    mov     r9, r8
    dec     r9
    shl     r9, 4
    lea     r10, [runs]
    mov     rax, [r10 + r9 + 8]
    add     rax, 256
    cmp     rdx, rax
    ja      .newrun
    lea     rax, [rdx + 4]
    mov     [r10 + r9 + 8], rax
    jmp     .wn
.newrun:
    inc     qword [nruns]
    cmp     r8, MAX_RUNS
    jae     .wn
    shl     r8, 4
    lea     r10, [runs]
    mov     [r10 + r8], rdx
    lea     rax, [rdx + 4]
    mov     [r10 + r8 + 8], rax
.wn:
    add     rcx, 4
    jmp     .w
.tail:                                          ; (dumps are whole 4-byte words)
    add     r12, r14
    add     rbp, r14
    sub     r13, r14
    jmp     .chunk
.done:
    mov     rax, r15
.close:
    push    rax
    mov     eax, 3
    mov     edi, ebx
    syscall
    pop     rax
.ret:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifdef TIMELINE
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

%define KA_POLL     20000                       ; LA99: the keep-alive block's SM cycles between two reads of its word
%define KA_LIMIT    2000000000                  ; and the ns after which it ends by itself

; ka_start(): LA99: the current card's (cur_k) keep-alive block, after its part of a pass: the first time, its module,
; launch slot and word are made (ka_setup); then gen + 1 goes into the block's parameters and its launch is submitted
; from the record's push buffer at PB_BYTES - 0x200 (past what a pass's launches use), with no wait
ka_start:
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
    cmp     rbx, -1
    je      .out
.go:
    lea     rax, [ka_gen]
    cmp     dword [rax + r12 * 4], 0            ; LA81: this process's first block on the card: the word back to 0 (a
    jne     .gen                                ; resumed process starts again at gen 0, while the word in card memory
    lea     rcx, [ka_word]                      ; keeps what an earlier process wrote)
    mov     rcx, [rcx + r12 * 8]
    mov     dword [rcx], 0
.gen:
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
    mov     edi, 0x1000                         ; the word, in card memory (LA81: a resumed process reaches it too)
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC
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

; chat_prefetch(): during a prompt pass, the next prompt pass's rows asked of the kernel; keeps rax (its result)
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

; cb_add(rdi = destination on the card, rsi = source in the staging buffer, rdx = bytes): queued for cb_go (cb_off moves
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

%ifdef EXPERIMENTS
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
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [t_ts]
    syscall
    mov     rax, [t_ts]
    imul    rax, rax, 1000
    mov     rcx, rax
    mov     rax, [t_ts + 8]
    xor     edx, edx
    mov     r8d, 1000000
    div     r8
    add     rax, rcx
    ret

section .bss
cmp_first:  resq 1
cmp_got:    resq 1
cmp_want:   resq 1
nruns:      resq 1
runs:       resq 2 * (MAX_RUNS + 1)
ndw:        resq 1
dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's
ka_mr:      resb MR_SIZE * N_CARDS              ; LA99: the keep-alive module on each card
ka_kix:     resd N_CARDS
ka_gen:     resd N_CARDS
ka_slot:    resq N_CARDS                        ; its launch slot (0: not made yet, -1: none on that card)
ka_word:    resq N_CARDS                        ; its word in host memory
pf_ids:     resd 64                             ; LA99: the n-gram row ids chat_prefetch asks for
cb_n:       resq 1                              ; LA99: the copies queued for cb_go
cb_off:     resq 1                              ; and where the next is staged (from CB_OFF)
cb_tab:     resq 3 * CB_MAX                     ; destination, source, bytes
warm_r:     resq 1                              ; LA99: the warm-up's record
warm_only:  resd 2                              ; LA99: 1 while the warm-up walks a record
%ifdef EXPERIMENTS
exp_str:    resq 1                              ; LA99X, or 0
exp_flags:  resd 2
prof_va:    resq N_CARDS                        ; LA99X p: each card's profile buffer
%endif
%ifdef TIMELINE
tl_n:       resq 1                              ; LA99: the timeline's stamps so far
tl_fd:      resq 1
tl_ts:      resq 2
tl_hdr:     resq 5                              ; "TL99", count; the first pass's TSC, ns; the end's TSC, ns
tl_buf:     resb 16 * TL_CAP
%endif

section .text
%include "gp10x_chat_seams.inc"
%include "gp10x_chat_loop.inc"
