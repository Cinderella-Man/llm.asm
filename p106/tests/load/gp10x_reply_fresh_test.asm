; ============================================================================
; gp10x_reply_fresh_test.asm - the reply test from the port's own start state (LA86): every buffer zeroed, the pool
; tables as the server's warm-up leaves them (gp10x_fresh.asm), no dump of Miner Llama's run read for the state;
; leftovers of Miner Llama's warm-up that neither run touches are counted apart in the compares.
; From gp10x_reply_test.asm, a whole reply of Flash-Next on the nine cards (LA58): the prompt fed 4 tokens a pass from
; that state, as gp10x_prompt_test.asm runs it, then the reply's 1-token passes, each fed the token card 8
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
;   gp10x_reply_test <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v] [--hold <state file>]
;   gp10x_reply_test --resume <state file> <first GGUF shard> <the run's snapshot folder> <third GGUF shard> [-v]
;
; LA79 (gp10x_resume.asm): the launch slots and command buffers in card memory; --hold writes the state at
; .setup_done to the state file and holds the cards until stopped; --resume (while the holder holds, or after the
; switch) re-makes that state from the file and the cards and goes on from .setup_done, its copies by the CPU
; (dma_any), no buffer compared (a dump that is absent is skipped in any run).
;
; Prints the compared passes' buffers, card 8's results, each reply token beside Miner Llama's, the whole reply both
; ways and how many tokens agree from the start; then the prompt test's verdict on the compared buffers (exit 0 when
; all are Miner Llama's, 1 when some differ, as they do with the port's own router); exit 2 when a step fails.
; GENERATED from gp10x_prompt_test.asm (p106/tools/launch_census/gen_reply_test.py --fresh); the lists come from
; rig/build_reply.sh, the inputs and the reply's input table from prompt_inputs.py --reply (prompt_inputs.inc).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%include "c0.inc"
%include "c1.inc"
%include "c2.inc"
%include "c3.inc"
%include "c4.inc"
%include "c5.inc"
%include "c6.inc"
%include "c7.inc"
%include "c8.inc"
%include "m0.inc"
%include "m1.inc"
%include "m2.inc"
%include "m3.inc"
%include "m4.inc"
%include "m5.inc"
%include "m6.inc"
%include "m7.inc"
%include "m8.inc"
%include "l0.inc"
%include "l1.inc"
%include "l2.inc"
%include "l3.inc"
%include "l4.inc"
%include "l5.inc"
%include "l6.inc"
%include "l7.inc"
%include "l8.inc"
%include "r0.inc"
%include "r1.inc"
%include "r2.inc"
%include "r3.inc"
%include "r4.inc"
%include "r5.inc"
%include "r6.inc"
%include "r7.inc"
%include "r8.inc"
%include "s0.inc"
%include "s1.inc"
%include "s2.inc"
%include "s3.inc"
%include "s4.inc"
%include "s5.inc"
%include "s6.inc"
%include "s7.inc"
%include "s8.inc"
%include "prompt_inputs.inc"
%include "start_state.inc"

extern gpu_init, gpu_select, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern gpu_submit_copy, g_gpu_cur
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base
extern gp10x_fresh_tables, gp10x_fresh_fill
extern gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small, gp10x_ple_rows, gp10x_mt_seed, gp10x_uniform
extern gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, g_resumed

%define N_CARDS     9
%define N_REC       45                          ; five records a card: the prompt's first, a middle and its last pass,
                                                ; the reply's first and a later pass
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

%macro CARD 3                                   ; CARD <symbol prefix>, <define prefix>, <shared record or -1>
    dq %1_ops, %2_NOPS, %1_reg, %2_NREG, %1_mods, %2_NMOD, %1_kern, %2_NKERN, %1_results
%ifdef %2_HOPIN_REG
    dq %2_HOPIN_REG, %2_HOPIN_DELTA, %2_HOPIN_BYTES
%else
    dq -1, 0, 0
%endif
%ifdef %2_HOPOUT_REG
    dq %2_HOPOUT_REG, %2_HOPOUT_DELTA, %2_HOPOUT_BYTES
%else
    dq -1, 0, 0
%endif
    dq %1_rfiles
    dq %1_pin, %2_NIN, %1_pinnames, %3
%endmacro

section .rodata
align 8
cards:
    CARD c0, C0, -1
    CARD c1, C1, -1
    CARD c2, C2, -1
    CARD c3, C3, -1
    CARD c4, C4, -1
    CARD c5, C5, -1
    CARD c6, C6, -1
    CARD c7, C7, -1
    CARD c8, C8, -1
    CARD m0, M0, 0
    CARD m1, M1, 1
    CARD m2, M2, 2
    CARD m3, M3, 3
    CARD m4, M4, 4
    CARD m5, M5, 5
    CARD m6, M6, 6
    CARD m7, M7, 7
    CARD m8, M8, 8
    CARD l0, L0, 0
    CARD l1, L1, 1
    CARD l2, L2, 2
    CARD l3, L3, 3
    CARD l4, L4, 4
    CARD l5, L5, 5
    CARD l6, L6, 6
    CARD l7, L7, 7
    CARD l8, L8, 8
    CARD r0, R0, 0
    CARD r1, R1, 1
    CARD r2, R2, 2
    CARD r3, R3, 3
    CARD r4, R4, 4
    CARD r5, R5, 5
    CARD r6, R6, 6
    CARD r7, R7, 7
    CARD r8, R8, 8
    CARD s0, S0, 0
    CARD s1, S1, 1
    CARD s2, S2, 2
    CARD s3, S3, 3
    CARD s4, S4, 4
    CARD s5, S5, 5
    CARD s6, S6, 6
    CARD s7, S7, 7
    CARD s8, S8, 8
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
s_rtok1:    db "reply token ", 0
s_rtok2:    db ": the port ", 0
s_rtok3:    db ", Miner Llama ", 0
s_rsame:    db ", the same", 10, 0
s_rdiff:    db ", DIFFERENT", 10, 0
s_rport:    db "reply, the port's tokens:  ", 0
s_rml:      db "reply, Miner Llama's:      ", 0
s_ragree1:  db "reply: the first ", 0
s_ragree2:  db " tokens as Miner Llama's", 10, 0
s_rfail:    db "the reply's input code failed at reply pass ", 0
s_fresh1:   db "start state: the port's own (LA86): every buffer zeroed, the pool tables' ", 0
s_fresh2:   db " rows of the warm-up; no dump read for it", 10, 0
s_left1:    db " (and ", 0
s_left2:    db " words of Miner Llama's warm-up leftovers, untouched by both runs)", 0
s_left3:    db "warm-up leftovers in all compares (Miner Llama's bytes untouched by both runs, the port's ", "zero): ", 0
s_left4:    db " words", 10, 0
s_skip:     db " not compared (no dump, or a resumed run)", 10, 0
s_cskip:    db " buffers not compared", 10, 0
s_pass_skip: db " buffer compares skipped (no dumps, or a resumed run): the check is the reply", 10, 0
section .data
rin_path:   db "../reply_in/p00_c0.bin", 0         ; in the snapshot folder; digits at 13, 14 and 17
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
fr:         resq 4                              ; gp10x_fresh_fill's record (LA86)
fr_ps:      resq 5                              ; the warm-up's pool tables (gp10x_fresh_tables)
fr_po:      resq 4
fr_cells:   resd PS_CAP_ROWS
fr_idxs:    resd PS_CAP_ROWS * 4
fr_chg:     resd PS_CAP_ROWS
fr_pos:     resd 64
fr_rows:    resq 16
fr_rng:     resd 32
fr_kp:      resd 65536
fr_bfiles:  resq N_CARDS * MAXREG                ; per card and buffer: its window-1 dump (the compares' rule)
cmp_bname:  resq 1                              ; the compared buffer's window-1 dump, or 0
cmp_bfd:    resq 1
cmp_bloaded: resq 1                             ; 0, 1: fr_bbuf holds this chunk's, 2: unreadable
cmp_left:   resq 1                              ; this compare's leftover words
fr_left_all: resq 1
fr_bbuf:    resb CHUNK
fd1:        resq 1                              ; shard 1 (token_embd), shard 3 (per_layer_token_embd)
fd3:        resq 1
tseq:       resd N_PROMPT + N_REPLY + 8         ; the tokens: the prompt's, then the reply's as drawn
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
emb_f:      resd EMB_BLOCKS * 256
ple_raw:    resb PLE_NROWS * PLE_ROW + 64
alignb 16
ple_f:      resd PLE_NROWS * PLE_BLOCKS * 32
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
    and     rsp, -16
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
    lea     rdi, [s_load]
    call    sys_write_str
    call    now_ms
    sub     rax, [t0]
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_ms]
    call    sys_write_str
    call    fresh_setup                         ; LA86: the warm-up's pool tables, once for every card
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
    mov     rdi, rax                            ; LA86: the port's own start state (no dump read)
    mov     rsi, [rbx]
    mov     rdx, rbx
    mov     rcx, r12
    call    fresh_fill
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
    mov     r15d, 8                             ; 8: the reply's input code (the shards, the tables, the generator)
    call    reply_setup
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     qword [pass_k], 0
.pass:
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
    mov     rax, [pass_k]                       ; compared: the prompt's first, second and last pass, the reply's
    xor     ecx, ecx                            ; first and third (the census's five windows)
    cmp     rax, 1
    jbe     .pass_cmp
    cmp     rax, N_PASS - 1
    je      .pass_cmp
    cmp     rax, N_PASS
    je      .pass_cmp
    cmp     rax, N_PASS + 2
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
    mov     r15d, 7                             ; 7: a pass's inputs
    xor     eax, eax                            ; the record: the prompt's first pass's, its middle passes', its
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
    imul    rax, rax, N_CARDS
    add     rax, [cur_k]
    mov     [cur_r], rax
    call    load_card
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
    call    dma_any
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
    ; the hop into this card (cards 1 to 8): the bytes the previous card's replay produced, compared with what Miner
    ; Llama's run delivered (in this card's "before" dump), then written over them, so this card computes from the port's
    ; own data
    cmp     qword [cur_rec + CR_HIN_REG], -1
    je      .hop_in_done
    mov     rax, [cur_rec + CR_HIN_BYTES]
    cmp     rax, [hop_have]
    jne     .hop_missing
    mov     edi, [cur_rec + CR_HIN_REG]
    mov     rsi, [cur_rec + CR_HIN_DELTA]
    call    reg_addr
    mov     r13, rax
    cmp     qword [pass_k], 0
    jne     .hop_write
    mov     rdi, [stage]
    mov     rsi, r13
    mov     rdx, [hop_have]
    call    dma_any                        ; what Miner Llama's hop delivered
    mov     rsi, [stage]
    lea     rdi, [hopbuf]
    mov     rcx, [hop_have]
    xor     r8d, r8d                            ; bytes that differ
.hop_cmp:
    test    rcx, rcx
    jz      .hop_cmp_done
    mov     al, [rsi]
    cmp     al, [rdi]
    je      .hop_cmp_n
    inc     r8
.hop_cmp_n:
    inc     rsi
    inc     rdi
    dec     rcx
    jmp     .hop_cmp
.hop_cmp_done:
    mov     [hop_diff], r8
    lea     rdi, [s_hop1]
    call    sys_write_str
    mov     rdi, [cur_k]
    call    sys_print_u64
    lea     rdi, [s_hop2]
    call    sys_write_str
    mov     rdi, [hop_have]
    call    sys_print_u64
    cmp     qword [hop_diff], 0
    jne     .hop_bad
    lea     rdi, [s_hop_same]
    call    sys_write_str
    jmp     .hop_write
.hop_bad:
    inc     qword [nhopdiff]
    lea     rdi, [s_hop_diff]
    call    sys_write_str
    mov     rdi, [hop_diff]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
.hop_write:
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
.hop_missing:
    mov     r14, rax
    jmp     .fail
.hop_in_done:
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
    call    flush                               ; the launches before it are done
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     qword [nother]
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
    cmp     dword [g_resumed], 0                ; LA99: on the copy engine, unless the copies are the CPU's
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
    call    slot_write                          ; LA99: to the card, the bytes that changed
    ; wait for the previous launch, then this one
    mov     rdi, [pbcur]
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
    mov     rsi, r13
    call    gp10x_push_launch
    mov     [pbcur], rax
    cmp     dword [rbx + OP_KIND], 5
    je      .router_out
    mov     rcx, [pb]
    sub     rax, rcx
    mov     rdx, rax                            ; LA99: every SEG_BYTES, the launches pushed so far to the card
    sub     rdx, [pbsubo]
    cmp     rdx, SEG_BYTES
    jb      .seg_done
    mov     rdi, rcx
    add     rdi, [pbsubo]
    mov     [pbsubo], rax
    mov     rsi, rdx
    shr     rsi, 2
    push    rax
    push    rax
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
    inc     r12d
    jmp     .op
.router_out:
    ; the router check's product (QUEUES LA56) into router_<line>.bin in the snapshot folder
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
    call    flush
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
    mov     rax, [cur_rec + CR_SHARE]           ; LA86: the card's first record's buffer, its window-1 dump
    test    rax, rax
    jns     .fr_own
    mov     rax, [cur_r]
.fr_own:
    imul    rax, rax, MAXREG
    add     rax, r12
    lea     rcx, [fr_bfiles]
    mov     rax, [rcx + rax * 8]
    mov     [cmp_bname], rax
    call    compare_file
    call    fr_report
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
    lea     rdi, [hopbuf]
    mov     rsi, [stage]
    mov     rcx, [cur_rec + CR_HOUT_BYTES]
    mov     [hop_have], rcx
    rep     movsb
.card_results:
    mov     rax, [pass_k]
    inc     rax
    cmp     rax, N_PASS
    jb      .card_next                          ; the prompt's last pass and every reply pass
    mov     qword [res_i], 0
    mov     rbx, [cur_rec + CR_RESULTS]         ; the card's results to the host: region, delta, bytes
.res:
    mov     rdx, [rbx + 16]
    test    rdx, rdx
    jz      .card_next
    lea     rdi, [s_res]
    call    sys_write_str
    mov     rdi, [rbx + 16]
    call    sys_print_u64
    lea     rdi, [s_res2]
    call    sys_write_str
    mov     edi, [rbx]
    mov     rsi, [rbx + 8]
    call    reg_addr
    mov     rsi, rax
    mov     rdi, [stage]
    mov     rdx, [rbx + 16]
    call    dma_any
    xor     r13d, r13d
.res_w:
    lea     rax, [r13 * 4 + 4]
    cmp     rax, [rbx + 16]
    ja      .res_end
    mov     rax, [stage]
    mov     edi, [rax + r13 * 4]
    call    sys_print_hex64
    lea     rdi, [s_sp]
    call    sys_write_str
    inc     r13
    jmp     .res_w
.res_end:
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
.card_next:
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
    cmp     qword [pass_k], N_PASS + N_REPLY
    jb      .pass
.all_done:
    call    reply_summary
    lea     rdi, [s_left3]                      ; LA86
    call    sys_write_str
    mov     rdi, [fr_left_all]
    call    sys_print_u64
    lea     rdi, [s_left4]
    call    sys_write_str
    lea     rdi, [s_pass]
    call    sys_write_str
    cmp     qword [ndiff_all], 0
    jne     .pass_bad
    cmp     qword [nhopdiff], 0
    jne     .pass_bad
    cmp     qword [nskip], 0                    ; LA79: compares skipped: the reply decides (exit 0: all its tokens)
    jne     .pass_skipped
    lea     rdi, [s_pass_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.pass_skipped:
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
    call    sys_print_u64
    lea     rdi, [s_pass_bad1]
    call    sys_write_str
    mov     rdi, [nhopdiff]
    call    sys_print_u64
    lea     rdi, [s_pass_bad2]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.usage:
    mov     edi, 2
    jmp     .exit
.fail:
    lea     rdi, [s_step]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [s_on]
    call    sys_write_str
    mov     rdi, [cur_k]
    call    sys_print_u64
    lea     rdi, [s_code]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 2
.exit:
    mov     eax, 60
    syscall

; reply_setup() -> rax = 0, or < 0: the shards opened; gp10x_pass_small's host copy of the pool tables brought to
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
    mov     [ragree], r13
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
    call    gpu_submit_compute
    mov     rdi, [pb]
    add     rdi, PB_BYTES - 0x100
    mov     rsi, [seq]
    call    gpu_wait_u64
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
    mov     qword [cmp_bfd], -1
    mov     qword [cmp_left], 0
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
    mov     qword [cmp_bloaded], 0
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
    test    eax, eax                            ; LA86: a warm-up leftover? the port's word its start's (zero),
    jnz     .real                               ; Miner Llama's still its window-1 dump's
    cmp     qword [cmp_bname], 0
    je      .real
    call    fr_bword
    cmp     eax, [rdi + rcx]
    jne     .real
    inc     qword [cmp_left]
    jmp     .wn
.real:
    mov     eax, [rsi + rcx]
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
    mov     rdi, [cmp_bfd]                      ; LA86: the window-1 dump, if the rule opened it
    test    rdi, rdi
    js      .nob
    mov     eax, 3
    syscall
.nob:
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

; fresh_setup() -> rax = 0 (LA86): the pool tables as the server's warm-up passes leave them on every card, in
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
