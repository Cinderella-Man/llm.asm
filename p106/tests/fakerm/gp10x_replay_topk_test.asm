; ============================================================================
; gp10x_replay_topk_test.asm - the router's choice replayed from the census (LA55): launch 30 of a verify pass on card
; 0, topk_moe_cuda<512, false> (llama-server.48): per token the softmax over 512 experts' logits, the 10 most probable
; experts in order and their probabilities divided by their sum (with_norm, clamped below at 2^-14, times the scale
; 1.0), with the census's 80-byte parameter block and only the logits (offset 0), the weights (8) and the ids (16)
; moved to this test's buffers. From the block: the tokens @32, the experts used @36, the clamp and scale @40 and @44,
; the config @48 (no sigmoid, no square-root softplus, with_norm, no delayed softmax, no expert groups, no tail) and the
; ids' token stride @60. The logits are a permutation of (v - 256) / 64, v = 0..511, per token (expert j gets
; v = (167 j + 61 t) mod 512), so the top 10 are well apart and the expected ids exact. The CPU: the softmax in double
; (exp as the x87 computes it), the 10 largest in order, each weight within 1e-5 of p / max(sum of the 10, clamp)
; * scale, relative; every id exactly, and nothing written past a token's 10 ids.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU leaves out the division by the sum (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_topk_block.inc"
%endif
%include REPLAY_INC
%include "replay_common.inc"

%if RB_NREL != 3 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 16
%error "the include is not the topk_moe launch this test checks (logits at 0, weights at 8, ids at 16, no bias)"
%endif
%define NEXP        512                         ; the kernel's n_experts
%define NTOK        RB_W32_32
%define NUSED       RB_W32_36
%define IDSTR       RB_W32_60
%if RB_W32_48 != 0x00010000 || RB_W32_52 || RB_W32_56 || (RB_W32_64 & 0xff) || IDSTR < NUSED || NUSED > 32
%error "a config this test does not check (only softmax, with_norm, no groups, no tail)"
%endif
%if RB_GRID_X * RB_BLOCK_Y < NTOK
%error "the grid does not cover the tokens"
%endif
%define NL          (NEXP * NTOK)
%define NW          (NUSED * NTOK)
%define NI          (IDSTR * NTOK)

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: topk_moe_cuda<512> with the census's parameter block, every id exact and every weight within 1e-5 of the CPU", 10, 0
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_badid:    db "replay id differs from the CPU's at int ", 0
s_extra:    db "replay wrote past a token's ids at int ", 0
s_bad:      db "replay weight differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_tol:      dq 1.0e-5
d_64th:     dq 0.015625
d_256:      dq 256.0

section .bss
alignb 8
v_l:        resq 1
v_w:        resq 1
v_i:        resq 1
h_l:        resq 1
h_w:        resq 1
h_i:        resq 1
bad_i:      resq 1
bad_got:    resq 1
bad_want:   resq 1
p:          resq NEXP                           ; one token's probabilities (double)
taken:      resb NEXP
top:        resd 32                             ; the CPU's ids
ftmp:       resq 1

section .text
global _start
_start:
    REPLAY_START
    VALLOC  v_l, NL * 4
    HALLOC  h_l, NL * 4
    VALLOC  v_w, NW * 4
    HALLOC  h_w, NW * 4
    VALLOC  v_i, NI * 4
    HALLOC  h_i, NI * 4
    REPLAY_QMD_PAGE
    ; the logits: token t, expert j: ((167 j + 61 t) mod 512 - 256) / 64
    mov     rdi, [h_l]
    xor     r9d, r9d                            ; t
.lt:
    xor     r10d, r10d                          ; j
.lj:
    imul    eax, r10d, 167
    imul    edx, r9d, 61
    add     eax, edx
    and     eax, NEXP - 1
    sub     eax, 256
    cvtsi2sd xmm0, eax
    mulsd   xmm0, [d_64th]
    cvtsd2ss xmm0, xmm0
    movss   [rdi], xmm0
    add     rdi, 4
    inc     r10d
    cmp     r10d, NEXP
    jb      .lj
    inc     r9d
    cmp     r9d, NTOK
    jb      .lt
    mov     eax, MARK
    mov     rdi, [h_w]
    mov     ecx, NW
    rep     stosd
    mov     rdi, [h_i]
    mov     ecx, NI
    rep     stosd
    sfence
    TOVRAM  v_l, h_l, NL * 4
    TOVRAM  v_w, h_w, NW * 4
    TOVRAM  v_i, h_i, NI * 4
    REPLAY_LAUNCH_BEGIN
    mov     rax, [v_l]
    mov     [r8 + 0], rax
    mov     rax, [v_w]
    mov     [r8 + 8], rax
    mov     rax, [v_i]
    mov     [r8 + 16], rax
    REPLAY_LAUNCH_END
    FROMVRAM h_w, v_w, NW * 4
    FROMVRAM h_i, v_i, NI * 4
    mov     rsi, [h_w]                          ; nothing written at all: the fake GPU
    cmp     dword [rsi], MARK
    jne     .check
    mov     rsi, [h_i]
    cmp     dword [rsi], MARK
    je      .unrun
.check:
    xor     r12d, r12d                          ; t
.tok:
    ; the softmax in double: p_j = exp(l_j - max) / sum
    imul    eax, r12d, NEXP
    mov     rsi, [h_l]
    lea     rsi, [rsi + rax * 4]                ; the token's logits
    movss   xmm7, [rsi]
    xor     ecx, ecx
.mx:
    maxss   xmm7, [rsi + rcx * 4]
    inc     ecx
    cmp     ecx, NEXP
    jb      .mx
    cvtss2sd xmm7, xmm7                         ; the max
    xorpd   xmm6, xmm6                          ; the sum
    xor     ecx, ecx
.ex:
    cvtss2sd xmm0, [rsi + rcx * 4]
    subsd   xmm0, xmm7
    call    exp_d
    movsd   [p + rcx * 8], xmm0
    addsd   xmm6, xmm0
    mov     byte [taken + rcx], 0
    inc     ecx
    cmp     ecx, NEXP
    jb      .ex
    ; the NUSED largest, in order (the logits are distinct: no ties)
    xorpd   xmm5, xmm5                          ; the sum of the chosen
    xor     r13d, r13d                          ; k
.pick:
    mov     r9d, -1
    xorpd   xmm4, xmm4                          ; the best so far (every p > 0)
    xor     ecx, ecx
.scan:
    cmp     byte [taken + rcx], 0
    jne     .snext
    movsd   xmm0, [p + rcx * 8]
    ucomisd xmm0, xmm4
    jbe     .snext
    movapd  xmm4, xmm0
    mov     r9d, ecx
.snext:
    inc     ecx
    cmp     ecx, NEXP
    jb      .scan
    mov     byte [taken + r9], 1
    mov     [top + r13 * 4], r9d
    addsd   xmm5, xmm4
    inc     r13d
    cmp     r13d, NUSED
    jb      .pick
    divsd   xmm5, xmm6                          ; the chosen's share of the whole softmax
    movss   xmm0, [rb_block + 40]               ; max(sum, clamp)
    cvtss2sd xmm0, xmm0
    maxsd   xmm5, xmm0
    ; compare: ids exactly, weights within 1e-5 relative, nothing past the ids
    xor     r13d, r13d
.cmp:
    imul    eax, r12d, IDSTR
    add     eax, r13d
    mov     rsi, [h_i]
    mov     edx, [rsi + rax * 4]
    cmp     edx, [top + r13 * 4]
    je      .wcmp
    mov     [bad_i], rax
    mov     [bad_got], rdx
    mov     edx, [top + r13 * 4]
    mov     [bad_want], rdx
    lea     rdi, [s_badid]
    jmp     .report
.wcmp:
    mov     ecx, [top + r13 * 4]
    movsd   xmm0, [p + rcx * 8]
    divsd   xmm0, xmm6                          ; p
%ifndef REPLAY_BREAK
    divsd   xmm0, xmm5                          ; / max(the chosen's sum, clamp)
%endif
    movss   xmm1, [rb_block + 44]               ; * scale
    cvtss2sd xmm1, xmm1
    mulsd   xmm0, xmm1
    imul    eax, r12d, NUSED
    add     eax, r13d
    mov     rsi, [h_w]
    mov     edx, [rsi + rax * 4]
    movd    xmm2, edx
    cvtss2sd xmm2, xmm2
    subsd   xmm2, xmm0
    andpd   xmm2, [abs_mask]
    movapd  xmm3, xmm0
    andpd   xmm3, [abs_mask]
    mulsd   xmm3, [d_tol]
    ucomisd xmm3, xmm2
    jae     .cnext
    mov     [bad_i], rax
    mov     [bad_got], rdx
    cvtsd2ss xmm0, xmm0
    movd    edx, xmm0
    mov     [bad_want], rdx
    lea     rdi, [s_bad]
    jmp     .report
.cnext:
    inc     r13d
    cmp     r13d, NUSED
    jb      .cmp
.past:                                          ; the ids past the token's NUSED keep the marker
    cmp     r13d, IDSTR
    jae     .tnext
    imul    eax, r12d, IDSTR
    add     eax, r13d
    mov     rsi, [h_i]
    mov     edx, [rsi + rax * 4]
    cmp     edx, MARK
    je      .pnext
    mov     [bad_i], rax
    mov     [bad_got], rdx
    mov     qword [bad_want], MARK
    lea     rdi, [s_extra]
    jmp     .report
.pnext:
    inc     r13d
    jmp     .past
.tnext:
    inc     r12d
    cmp     r12d, NTOK
    jb      .tok
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.report:
    call    sys_write_str
    mov     rdi, [bad_i]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [bad_got]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, [bad_want]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.fail:
    lea     rdi, [s_fail]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

; exp_d(xmm0 = x <= 0, a double) -> xmm0 = e^x by the x87 (2^(x log2 e): f2xm1 on the fraction, fscale by the integer
; part), in extended precision rounded to double
exp_d:
    movsd   [ftmp], xmm0
    fld     qword [ftmp]
    fldl2e
    fmulp                                       ; y = x log2 e
    fld     st0
    frndint                                     ; n = round(y)
    fsub    st1, st0                            ; st1 = y - n, in [-0.5, 0.5]
    fxch
    f2xm1
    fld1
    faddp                                       ; 2^(y - n)
    fscale                                      ; * 2^n
    fstp    st1
    fstp    qword [ftmp]
    movsd   xmm0, [ftmp]
    ret
