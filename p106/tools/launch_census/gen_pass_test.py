#!/usr/bin/env python3
"""gp10x_pass_test.asm from gp10x_layer_test.asm (LA55): the layer replay's per-card code with its fixed lists swapped
for the current card's record (the nine lists rig/build_pass.sh makes), wrapped in a loop over the nine cards with the
hop between them (the port's bytes compared with Miner Llama's hop and written over them) and card 8's results printed.
Run from the fork's root; rewrites p106/tests/load/gp10x_pass_test.asm.

  python3 -I p106/tools/launch_census/gen_pass_test.py
"""
import re
src = open("p106/tests/load/gp10x_layer_test.asm", encoding="utf-8").read()
i_mod = src.index("    inc     r15d                                ; 3: the modules and their kernels")
i_sum = src.index(".summary:")
i_flush = src.index("; flush() -> rax = 0")
body = src[i_mod:i_sum]
subs = src[i_flush:]
R = [
 ("    cmp     r12d, LL_NMOD\n", "    cmp     r12, [cur_rec + CR_NMOD]\n"),
 ("    lea     rax, [ll_mods]\n", "    mov     rax, [cur_rec + CR_MODS]\n"),
 ("    lea     rax, [mr]\n", "    mov     rax, [cur_mr]\n"),
 ("    cmp     r12d, LL_NKERN\n", "    cmp     r12, [cur_rec + CR_NKERN]\n"),
 ("    lea     rcx, [ll_kern]\n", "    mov     rcx, [cur_rec + CR_KERN]\n"),
 ("    lea     rcx, [kix]\n", "    mov     rcx, [cur_kix]\n"),
 ("    mov     edi, LL_NOPS * SLOT + SLOT\n", "    mov     rdi, [cur_rec + CR_NOPS]\n    inc     rdi\n    shl     rdi, 12                             ; a slot a launch, and one more\n"),
 ("    cmp     r12d, LL_NREG\n", "    cmp     r12, [cur_rec + CR_NREG]\n"),
 ("    lea     rbx, [ll_reg]\n", "    mov     rbx, [cur_rec + CR_REG]\n"),
 ("    lea     rcx, [reg_va]\n", "    mov     rcx, [cur_regva]\n"),
 ("    cmp     r12d, LL_NOPS\n", "    cmp     r12, [cur_rec + CR_NOPS]\n"),
 ("    lea     rbx, [ll_ops]\n", "    mov     rbx, [cur_rec + CR_OPS]\n"),
 ("    lea     rdx, [ll_kern]\n", "    mov     rdx, [cur_rec + CR_KERN]\n"),
 ("    lea     rdx, [mr]\n", "    mov     rdx, [cur_mr]\n"),
 ("    lea     rdx, [kix]\n", "    mov     rdx, [cur_kix]\n"),
 ("    lea     rcx, [ll_rfiles]\n", "    mov     rcx, [cur_rec + CR_RFILES]\n"),
 ("    lea     rdi, [s_b]\n", "    lea     rdi, [s_b]\n"),
]
for a, b in R:
    if a not in body:
        raise SystemExit("missing in body: " + a)
    body = body.replace(a, b)
for bad in (r"\bll_", r"\bLL_", r"\[mr\]", r"\[kix\]", r"\[reg_va\]"):
    m = re.search(bad, body)
    if m:
        raise SystemExit("left in body: " + bad + " at " + body[m.start() - 80: m.start() + 40])
# the hop in: after the "before" uploads (the .ops label), before the operations
hop_in = """.ops:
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
    mov     rdi, [stage]
    mov     rsi, r13
    mov     rdx, [hop_have]
    call    gpu_dma_copy                        ; what Miner Llama's hop delivered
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
    call    gpu_dma_copy
    jmp     .hop_in_done
.hop_missing:
    mov     r14, rax
    jmp     .fail
.hop_in_done:
"""
assert body.count(".ops:\n") == 1
body = body.replace(".ops:\n", hop_in)
card_end = """.summary:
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
    call    gpu_dma_copy                        ; the hop's bytes as the port computed them
    lea     rdi, [hopbuf]
    mov     rsi, [stage]
    mov     rcx, [cur_rec + CR_HOUT_BYTES]
    mov     [hop_have], rcx
    rep     movsb
.card_results:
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
    call    gpu_dma_copy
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
    add     rbx, 24
    jmp     .res
.card_next:
    inc     qword [cur_k]
    jmp     .card
.all_done:
    lea     rdi, [s_pass]
    call    sys_write_str
    cmp     qword [ndiff_all], 0
    jne     .pass_bad
    cmp     qword [nhopdiff], 0
    jne     .pass_bad
    lea     rdi, [s_pass_ok]
    call    sys_write_str
    xor     edi, edi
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

"""
# subroutines: reg_addr by the current card
subs = subs.replace("""    cmp     edi, -2
    je      .s
    lea     rax, [reg_va]
    mov     rax, [rax + rdi * 8]
    add     rax, rsi
    ret""", """    cmp     edi, -2
    je      .s
    mov     rax, [cur_regva]
    mov     rax, [rax + rdi * 8]
    add     rax, rsi
    ret""")
subs = subs.replace("""    lea     rax, [g_ld_base]
    mov     rax, [rax + LL_CARD * 8]
    add     rax, rsi
    ret""", """    push    rcx
    mov     rcx, [cur_k]
    lea     rax, [g_ld_base]
    mov     rax, [rax + rcx * 8]
    pop     rcx
    add     rax, rsi
    ret""")
for bad in (r"\bLL_", r"\bll_", r"\[reg_va\]"):
    if re.search(bad, subs):
        raise SystemExit("left in subs: " + bad)
head = r"""; ============================================================================
; gp10x_pass_test.asm - a whole verify pass of Flash-Next replayed on the nine cards by the port, card after card, against
; Miner Llama's own buffers (LA55, toward M3): the launch lists layer_list.py made from one snapshot census of all nine
; cards (launch_log.c with SNAP_DEVS=0..8, one run, one seed), the whole model loaded at Miner Llama's offsets
; (gp10x_load.asm). Per card, in pass order: its buffers filled from their "before" dumps; on cards 1 to 8 the hop's
; bytes, as the port computed them on the card before, compared with what Miner Llama's hop delivered and written over
; them; the card's operations (as gp10x_layer_test runs them); every buffer compared with its "after" dump; the hop's
; bytes kept for the next card. Card 8's results to the host (the sampled tokens) are printed as 32-bit words.
;
;   gp10x_pass_test <first GGUF shard> <snapshot folder> [-v]
;
; Prints per card its buffers ("B ..."), "hop into card <k>: <bytes> bytes, the same as Miner Llama's hop" and a
; summary; last "pass: every card's buffers and every hop as Miner Llama's" (exit 0), or the counts that differ (exit 1);
; exit 2 when a step fails (the step and the card are printed).
; GENERATED from gp10x_layer_test.asm's per-card code (p106/tools/launch_census/gen_pass_test.py); the card table and the
; nine lists come from rig/build_pass.sh.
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

extern gpu_init, gpu_select, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base

%define N_CARDS     9
%define STAGING     0x40000                     ; the loader's staging half
%define CHUNK       (16 << 20)                  ; file <-> VRAM chunks
%define GK_VALUE    16
%define MR_SIZE     64
%define MK_BANK0    48
%define SLOT        0x1000                      ; per launch: QMD at +0, bank 0 at +0x100, its release at +0xf00
%define PB_BYTES    0x10000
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
%define CR_SIZE     128

%macro CARD 2                                   ; CARD <symbol prefix>, <define prefix>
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
%endmacro

section .rodata
align 8
cards:
    CARD c0, C0
    CARD c1, C1
    CARD c2, C2
    CARD c3, C3
    CARD c4, C4
    CARD c5, C5
    CARD c6, C6
    CARD c7, C7
    CARD c8, C8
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
s_pass:     db "pass: ", 0
s_pass_ok:  db "every card's buffers and every hop as Miner Llama's", 10, 0
s_pass_bad1: db " buffers and ", 0
s_pass_bad2: db " hops differ from Miner Llama's", 10, 0

section .bss
alignb 16
ld:         resb 176
place:      resd 8192
vaddr:      resq 8192
lp:         resb LP_SIZE
mr_all:     resb MR_SIZE * MAXMOD * N_CARDS
kix_all:    resd MAXKERN * N_CARDS
regva_all:  resq MAXREG * N_CARDS
cur_rec:    resb CR_SIZE                        ; the current card's record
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
path:       resb 1024
t_ts:       resq 2
t0:         resq 1

section .text
global _start
_start:
    mov     rax, [rsp]
    cmp     rax, 3
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    cmp     rax, 4
    jb      .quiet
    mov     rcx, [rsp + 32]
    cmp     word [rcx], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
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
    mov     qword [cur_k], 0
    mov     qword [hop_have], 0
.card:
    mov     rax, [cur_k]
    cmp     rax, N_CARDS
    jae     .all_done
    mov     r15d, 3
    mov     edi, eax
    call    gpu_select
    mov     rax, [cur_k]                        ; the card's record and its state
    imul    rsi, rax, CR_SIZE
    lea     rcx, [cards]
    add     rsi, rcx
    lea     rdi, [cur_rec]
    mov     ecx, CR_SIZE / 8
    rep     movsq
    mov     rax, [cur_k]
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
"""
out = head + body.replace("    inc     r15d                                ; 3: the modules and their kernels\n", "") + card_end + subs
open("p106/tests/load/gp10x_pass_test.asm", "w", encoding="utf-8").write(out)
print(len(out.splitlines()), "lines")
