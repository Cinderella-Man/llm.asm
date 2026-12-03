; ============================================================================
; gp10x_spec.asm - the host's part of Miner Llama v5's probabilistic speculative step (--spec-type draft-mtp
; --spec-draft-sampling probabilistic --spec-draft-p-min 0, LLAMA_SPEC_REJECT_STOP=1), bit for bit, so that the port
; drafts, accepts and rejects the tokens Miner Llama does for the same seed and the same card outputs.
;
; The draft (common/speculative.cpp, the MTP driver): the card keeps the draft head's ten best tokens (a top-k chain on
; the device), and the host samples from them with the chain spec_retune builds at the request's temperature:
; top_k(10) -> temperature -> dist, the dist seeded with seed ^ 0x85ebca6b (src/llama-sampler.cpp). The candidates it
; leaves (sorted, with their probabilities) are q, handed to the verifier.
; The verifier (common/sampling.cpp, common_sampler_sample_and_accept_n_rejection): per drafted token, accept with
; probability min(1, p/q) (a uniform float from the target sampler's own generator, seeded with seed ^ 0x9e3779b9,
; drawn only when p < q); on a rejection, one more draw picks from the residual max(0, p - q), and the step ends; when
; every drafted token is accepted, the card's own sample at the last row is added.
;
;   gp10x_partial_sort(rdi = TD records, esi = k, edx = n)
;       std::partial_sort(data, data + k, data + n) by logit, greater first, as libstdc++ does it (heap select, then
;       heap sort): the same order, ties included. 0 <= k <= n.
;   gp10x_draft_sample(rdi = TD records, esi = n, edx = top_k, xmm0 = temperature, rcx = MT state)
;       -> eax = the index of the drawn token (-1: no candidates; -2: top_k above 128, not supported), edx = the
;       candidates kept. The records are rewritten as the chain leaves them: the kept ones sorted, logits divided by
;       the temperature, p their probabilities (q). A temperature of exactly 0 makes the chain greedy instead (no
;       dist, no draw): not this function.
;   gp10x_reject_verify(rdi = RV_* record) -> eax = tokens out (-1: a row longer than RES_MAX)
;
; A TD record is llama_token_data: id (i32), logit (f32), p (f32). The grammar enters only as each row's mask (the
; candidates it rejects: those whose logit the grammar sampler sets to -inf) and the screen-head stop flag; the
; grammar itself, and the host resample after the grammar rejects the card's token, are not here.
; SSE2 only. Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

extern gp10x_expf, gp10x_uniform_d, gp10x_uniform_f

global gp10x_partial_sort, gp10x_draft_sample, gp10x_reject_verify

%define TD_ID       0
%define TD_LOGIT    4
%define TD_P        8
%define TD_SIZE     12

; ---- the verifier's input and output
%define RV_N        0       ; u32: drafted tokens
%define RV_STOP     4       ; u32: LLAMA_SPEC_REJECT_STOP
%define RV_DRAFT    8       ; u64 -> i32[n]: the drafted tokens
%define RV_ROWS     16      ; u64 -> RW records [n + 1]: the target's sampling at each verify row
%define RV_Q        24      ; u64 -> QR records [n]: the draft's candidates for each drafted token
%define RV_EOG      32      ; u64 -> i32[]: the vocabulary's end-of-generation tokens
%define RV_NEOG     40      ; u32
%define RV_MT       48      ; u64 -> MT state: the target sampler's own generator (common_sampler::rng)
%define RV_OUT      56      ; u64 -> i32[n + 1]: out: the tokens the step outputs
%define RV_NOUT     64      ; u32: out
%define RV_DRAWS    68      ; u32: out: uniform draws taken from the generator
%define RV_SIZE     72
; a row: the candidates the card's sampling chain left, in its order, with probabilities, and the token it drew
%define RW_CAND     0       ; u64 -> TD records
%define RW_N        8       ; u32
%define RW_ID       12      ; i32: the card's sampled token
%define RW_MASK     16      ; u64 -> u8 per candidate (1: the grammar rejects it), or 0: no grammar applies
%define RW_SCREEN   24      ; u32: stop after accepting this row's token (screen head with an active grammar)
%define RW_SIZE     32
%define QR_CAND     0       ; u64 -> TD records
%define QR_N        8       ; u32
%define QR_SIZE     16

%define RES_MAX     4096    ; candidates in a row, at most (the residual's buffer)

section .rodata
align 4
one_f:      dd 0x3f800000
neg_inf:    dd 0xff800000

section .bss
alignb 16
residual:   resb RES_MAX * 8            ; (id, r) pairs

section .text

; copy TD record at index (reg a * 3 dwords) to index (reg b * 3 dwords) in the array at rdi; clobbers xmm2, xmm3
%macro TDCOPY 2
    movq    xmm2, [rdi + %1 * 4]
    movd    xmm3, [rdi + %1 * 4 + 8]
    movq    [rdi + %2 * 4], xmm2
    movd    [rdi + %2 * 4 + 8], xmm3
%endmacro

; ---- libstdc++'s __adjust_heap (then __push_heap) with comp(a, b) = a.logit > b.logit
; rdi = first, rsi = holeIndex, rdx = len, value = (r8d id, r9d logit bits, r10d p bits)
; clobbers rax, rcx, rsi, r11, xmm0-xmm3
adjust_heap:
    push    rbx
    push    r12
    mov     r11, rsi                    ; topIndex
    mov     rcx, rsi                    ; secondChild
    lea     rax, [rdx - 1]
    shr     rax, 1                      ; (len - 1) / 2
.down:
    cmp     rcx, rax
    jge     .tail
    lea     rcx, [rcx * 2 + 2]          ; secondChild = 2 * (secondChild + 1)
    lea     rbx, [rcx + rcx * 2]
    movss   xmm0, [rdi + rbx * 4 + TD_LOGIT]
    comiss  xmm0, [rdi + rbx * 4 - TD_SIZE + TD_LOGIT]
    jbe     .keep                       ; comp(first + sc, first + sc - 1): sc--
    dec     rcx
    sub     rbx, 3
.keep:
    lea     r12, [rsi + rsi * 2]
    TDCOPY  rbx, r12                    ; first[hole] = first[sc]
    mov     rsi, rcx
    jmp     .down
.tail:
    test    dl, 1
    jnz     .up
    lea     rax, [rdx - 2]
    shr     rax, 1
    cmp     rcx, rax                    ; (len & 1) == 0 && sc == (len - 2) / 2
    jne     .up
    lea     rcx, [rcx * 2 + 2]
    lea     rbx, [rcx + rcx * 2 - 3]
    lea     r12, [rsi + rsi * 2]
    TDCOPY  rbx, r12                    ; first[hole] = first[sc - 1]
    lea     rsi, [rcx - 1]
.up:                                    ; __push_heap(first, hole, top, value)
    cmp     rsi, r11
    jle     .place
    lea     rax, [rsi - 1]
    shr     rax, 1                      ; parent
    lea     rbx, [rax + rax * 2]
    movss   xmm0, [rdi + rbx * 4 + TD_LOGIT]
    movd    xmm1, r9d
    comiss  xmm0, xmm1                  ; comp(first + parent, value)
    jbe     .place
    lea     r12, [rsi + rsi * 2]
    TDCOPY  rbx, r12
    mov     rsi, rax
    jmp     .up
.place:
    lea     r12, [rsi + rsi * 2]
    mov     [rdi + r12 * 4 + TD_ID], r8d
    mov     [rdi + r12 * 4 + TD_LOGIT], r9d
    mov     [rdi + r12 * 4 + TD_P], r10d
    pop     r12
    pop     rbx
    ret

; load the TD record at (reg * 3 dwords) into r8d, r9d, r10d
%macro TDLOAD 1
    mov     r8d, [rdi + %1 * 4 + TD_ID]
    mov     r9d, [rdi + %1 * 4 + TD_LOGIT]
    mov     r10d, [rdi + %1 * 4 + TD_P]
%endmacro

gp10x_partial_sort:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14d, esi                   ; k (middle)
    mov     r15d, edx                   ; n
    ; __make_heap(first, middle)
    cmp     r14, 2
    jl      .select
    lea     r13, [r14 - 2]
    shr     r13, 1                      ; parent = (len - 2) / 2
.mk:
    lea     rax, [r13 + r13 * 2]
    TDLOAD  rax
    mov     rsi, r13
    mov     rdx, r14
    call    adjust_heap
    test    r13, r13
    jz      .select
    dec     r13
    jmp     .mk
.select:                                ; for i in [middle, last): if comp(i, first) __pop_heap(first, middle, i)
    mov     r13, r14
.sel:
    cmp     r13, r15
    jae     .sort
    lea     rax, [r13 + r13 * 2]
    movss   xmm0, [rdi + rax * 4 + TD_LOGIT]
    comiss  xmm0, [rdi + TD_LOGIT]
    jbe     .next
    TDLOAD  rax                         ; value = *i
    xor     ecx, ecx
    TDCOPY  rcx, rax                    ; *i = *first
    xor     esi, esi
    mov     rdx, r14
    call    adjust_heap
.next:
    inc     r13
    jmp     .sel
.sort:                                  ; __sort_heap(first, middle)
    mov     r13, r14
.sh:
    cmp     r13, 1
    jle     .done
    dec     r13
    lea     rax, [r13 + r13 * 2]
    TDLOAD  rax                         ; value = *last
    xor     ecx, ecx
    TDCOPY  rcx, rax                    ; *last = *first
    xor     esi, esi
    mov     rdx, r13
    call    adjust_heap
    jmp     .sh
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- the draft's host chain: top_k -> temperature -> dist
gp10x_draft_sample:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp] temp, [rsp+4] max_l, [rsp+8] sum_cum, [rsp+16] sum_tgt
    mov     rbx, rdi
    mov     r12d, esi                   ; size
    mov     r13d, edx                   ; k
    mov     rbp, rcx                    ; the dist sampler's generator
    movss   [rsp], xmm0
    xor     r14d, r14d                  ; sorted
    ; llama_sampler_top_k_impl
    test    r13d, r13d
    jle     .temp
    cmp     r13d, r12d
    cmovg   r13d, r12d                  ; k = min(k, size)
    cmp     r13d, 128
    jg      .too_many                   ; the bucket sort of larger k is not ported
    mov     rdi, rbx
    mov     esi, r13d
    mov     edx, r12d
    call    gp10x_partial_sort
    mov     r12d, r13d
    mov     r14d, 1
.temp:                                  ; llama_sampler_temp_impl
    test    r12d, r12d
    jz      .dist
    movss   xmm0, [rsp]
    xorps   xmm1, xmm1
    ucomiss xmm1, xmm0
    jae     .mask                       ; temp <= 0: keep only the first highest logit
    xor     ecx, ecx
.div:
    lea     rax, [rcx + rcx * 2]
    movss   xmm1, [rbx + rax * 4 + TD_LOGIT]
    divss   xmm1, xmm0
    movss   [rbx + rax * 4 + TD_LOGIT], xmm1
    inc     ecx
    cmp     ecx, r12d
    jb      .div
    jmp     .dist
.mask:
    xor     r8d, r8d                    ; max_i
    movss   xmm2, [rbx + TD_LOGIT]      ; max_l
    mov     ecx, 1
.mk:
    cmp     ecx, r12d
    jae     .dist
    lea     rax, [rcx + rcx * 2]
    movss   xmm1, [rbx + rax * 4 + TD_LOGIT]
    comiss  xmm1, xmm2
    jbe     .mk_else
    lea     rdx, [r8 + r8 * 2]
    mov     edi, [rel neg_inf]
    mov     [rbx + rdx * 4 + TD_LOGIT], edi
    mov     r8d, ecx
    movss   xmm2, xmm1
    jmp     .mk_next
.mk_else:
    mov     edi, [rel neg_inf]
    mov     [rbx + rax * 4 + TD_LOGIT], edi
.mk_next:
    inc     ecx
    jmp     .mk
.dist:                                  ; llama_sampler_dist_apply
    mov     edx, r12d
    mov     eax, -1
    test    r12d, r12d
    jz      .ret
    cmp     r12d, 1
    jne     .many
    mov     rdi, rbp
    call    gp10x_uniform_d             ; one draw, as the card would take
    mov     eax, [rel one_f]
    mov     [rbx + TD_P], eax
    xor     eax, eax
    mov     edx, 1
    jmp     .ret
.many:
    movss   xmm0, [rbx + TD_LOGIT]      ; max_l
    test    r14d, r14d
    jnz     .have_max
    mov     ecx, 1
.mx:
    lea     rax, [rcx + rcx * 2]
    movss   xmm1, [rbx + rax * 4 + TD_LOGIT]
    comiss  xmm1, xmm0                  ; std::max(max_l, x): x when max_l < x
    jbe     .mx_next
    movss   xmm0, xmm1
.mx_next:
    inc     ecx
    cmp     ecx, r12d
    jb      .mx
.have_max:
    movss   [rsp + 4], xmm0
    xorpd   xmm0, xmm0
    movsd   [rsp + 8], xmm0             ; sum_cum = 0 (double)
    xor     r15d, r15d
.sm:
    lea     rax, [r15 + r15 * 2]
    movss   xmm0, [rbx + rax * 4 + TD_LOGIT]
    subss   xmm0, [rsp + 4]
    call    gp10x_expf                  ; p = expf(logit - max_l)
    lea     rax, [r15 + r15 * 2]
    movss   [rbx + rax * 4 + TD_P], xmm0
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [rsp + 8]
    movsd   [rsp + 8], xmm0             ; sum_cum += p
    inc     r15d
    cmp     r15d, r12d
    jb      .sm
    mov     rdi, rbp
    call    gp10x_uniform_d             ; rnd
    mulsd   xmm0, [rsp + 8]             ; sum_tgt = sum_cum * rnd
    movapd  xmm3, xmm0
    movsd   xmm4, [rsp + 8]             ; sum_cum
    xorpd   xmm2, xmm2                  ; sum_run
    mov     eax, -1                     ; not found
    xor     ecx, ecx
.pick:
    lea     rdx, [rcx + rcx * 2]
    movss   xmm0, [rbx + rdx * 4 + TD_P]
    cvtss2sd xmm0, xmm0
    test    eax, eax
    jns     .norm
    addsd   xmm2, xmm0                  ; sum_run += p
    comisd  xmm2, xmm3
    jb      .norm                       ; sum_run >= sum_tgt: this one
    mov     eax, ecx
.norm:
    divsd   xmm0, xmm4
    cvtsd2ss xmm0, xmm0                 ; p /= sum_cum (in double, stored as float)
    movss   [rbx + rdx * 4 + TD_P], xmm0
    inc     ecx
    cmp     ecx, r12d
    jb      .pick
    test    eax, eax
    jns     .found
    lea     eax, [r12 - 1]              ; not reached in practice: the last one
.found:
    mov     edx, r12d
    jmp     .ret
.too_many:
    mov     eax, -2
    mov     edx, r12d
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; prob_of(rdi = TD records, esi = n, edx = id) -> xmm0: the first record's p with that id, else 0. Clobbers rax, rcx
prob_of:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.l:
    cmp     ecx, esi
    jae     .r
    lea     rax, [rcx + rcx * 2]
    cmp     [rdi + rax * 4 + TD_ID], edx
    je      .hit
    inc     ecx
    jmp     .l
.hit:
    movss   xmm0, [rdi + rax * 4 + TD_P]
.r:
    ret

; p_of(k) for the current row: (masked && mask[k] ? 0 : cand[k].p) * p_norm -> xmm0
; r13 = the row, ecx = k, [rsp + 0] = p_norm. Clobbers rax, rdx
%macro P_OF 0
    xorps   xmm0, xmm0
    mov     rdx, [r13 + RW_MASK]
    test    rdx, rdx
    jz      %%raw
    cmp     byte [rdx + rcx], 0
    jne     %%scaled
%%raw:
    lea     rax, [rcx + rcx * 2]
    mov     rdx, [r13 + RW_CAND]
    movss   xmm0, [rdx + rax * 4 + TD_P]
%%scaled:
    mulss   xmm0, [rsp]
%endmacro

; ---- the verifier
gp10x_reject_verify:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp] p_norm, [rsp+4] q_x, [rsp+8] p_x, [rsp+12] sum, [rsp+16] u, [rsp+20] k
    mov     rbx, rdi
    mov     dword [rbx + RV_NOUT], 0
    mov     dword [rbx + RV_DRAWS], 0
    xor     r12d, r12d                  ; i
.row:
    cmp     r12d, [rbx + RV_N]
    jae     .all_accepted
    imul    r13, r12, RW_SIZE
    add     r13, [rbx + RV_ROWS]        ; the target's row i
    cmp     dword [r13 + RW_N], RES_MAX
    ja      .too_long
    imul    r14, r12, QR_SIZE
    add     r14, [rbx + RV_Q]           ; the draft's candidates for token i
    mov     rax, [rbx + RV_DRAFT]
    mov     ebp, [rax + r12 * 4]        ; draft[i]
    ; p_norm: 1 / (the probability the grammar leaves), 1 without a grammar or with nothing left
    mov     eax, [rel one_f]
    mov     [rsp], eax
    mov     rdx, [r13 + RW_MASK]
    test    rdx, rdx
    jz      .norm_done
    xorps   xmm1, xmm1                  ; p_sum
    mov     rsi, [r13 + RW_CAND]
    xor     ecx, ecx
.psum:
    cmp     ecx, [r13 + RW_N]
    jae     .psum_done
    cmp     byte [rdx + rcx], 0
    jne     .psum_next                  ; p_raw = 0
    lea     rax, [rcx + rcx * 2]
    addss   xmm1, [rsi + rax * 4 + TD_P]
.psum_next:
    inc     ecx
    jmp     .psum
.psum_done:
    xorps   xmm0, xmm0
    comiss  xmm1, xmm0
    jbe     .norm_done
    movss   xmm0, [rel one_f]
    divss   xmm0, xmm1
    movss   [rsp], xmm0
.norm_done:
    ; q_x
    mov     rdi, [r14 + QR_CAND]
    mov     esi, [r14 + QR_N]
    mov     edx, ebp
    call    prob_of
    movss   [rsp + 4], xmm0
    ; p_x: the first candidate with the drafted id
    xorps   xmm0, xmm0
    movss   [rsp + 8], xmm0
    xor     ecx, ecx
.px:
    cmp     ecx, [r13 + RW_N]
    jae     .px_done
    lea     rax, [rcx + rcx * 2]
    mov     rdx, [r13 + RW_CAND]
    cmp     [rdx + rax * 4 + TD_ID], ebp
    je      .px_hit
    inc     ecx
    jmp     .px
.px_hit:
    P_OF
    movss   [rsp + 8], xmm0
.px_done:
    ; q_x > 0 && (p_x >= q_x || uni < p_x / q_x)
    movss   xmm1, [rsp + 4]
    xorps   xmm0, xmm0
    comiss  xmm1, xmm0
    jbe     .reject
    movss   xmm0, [rsp + 8]
    comiss  xmm0, xmm1
    jae     .accept
    mov     rdi, [rbx + RV_MT]
    call    gp10x_uniform_f
    inc     dword [rbx + RV_DRAWS]
    movss   xmm1, [rsp + 8]
    divss   xmm1, [rsp + 4]             ; p_x / q_x
    comiss  xmm1, xmm0
    jbe     .reject                     ; uni < p_x / q_x: accept
.accept:
    mov     rax, [rbx + RV_OUT]
    mov     ecx, [rbx + RV_NOUT]
    mov     [rax + rcx * 4], ebp
    inc     dword [rbx + RV_NOUT]
    cmp     dword [rbx + RV_STOP], 0
    je      .next_row
    ; no drafted token after an accepted end of generation
    lea     eax, [r12 + 1]
    cmp     eax, [rbx + RV_N]
    jae     .screen
    mov     rdi, [rbx + RV_EOG]
    xor     ecx, ecx
.eog:
    cmp     ecx, [rbx + RV_NEOG]
    jae     .screen
    cmp     [rdi + rcx * 4], ebp
    je      .done
    inc     ecx
    jmp     .eog
.screen:
    cmp     dword [r13 + RW_SCREEN], 0
    jne     .done
.next_row:
    inc     r12d
    jmp     .row
.reject:                                ; the residual max(0, p - q), in the target's order
    xorps   xmm0, xmm0
    movss   [rsp + 12], xmm0            ; sum
    xor     r15d, r15d                  ; residual count
    xor     ecx, ecx
.res:
    cmp     ecx, [r13 + RW_N]
    jae     .res_done
    mov     [rsp + 20], ecx
    P_OF
    movss   [rsp + 16], xmm0            ; p_of(k)
    lea     rax, [rcx + rcx * 2]
    mov     rdx, [r13 + RW_CAND]
    mov     edx, [rdx + rax * 4 + TD_ID]
    mov     rdi, [r14 + QR_CAND]
    mov     esi, [r14 + QR_N]
    mov     r8d, edx                    ; the candidate's id
    call    prob_of                     ; clobbers rax, rcx
    movss   xmm1, [rsp + 16]
    subss   xmm1, xmm0                  ; r = p_of(k) - prob_of(q, id)
    xorps   xmm0, xmm0
    comiss  xmm1, xmm0
    jbe     .res_next
    lea     rax, [rel residual]
    mov     [rax + r15 * 8], r8d
    movss   [rax + r15 * 8 + 4], xmm1
    inc     r15d
    movss   xmm0, [rsp + 12]
    addss   xmm0, xmm1
    movss   [rsp + 12], xmm0            ; sum += r
.res_next:
    mov     ecx, [rsp + 20]
    inc     ecx
    jmp     .res
.res_done:
    mov     ebp, [r13 + RW_ID]          ; id = id_tgt
    movss   xmm1, [rsp + 12]
    xorps   xmm0, xmm0
    comiss  xmm1, xmm0
    jbe     .emit
    mov     rdi, [rbx + RV_MT]
    call    gp10x_uniform_f
    inc     dword [rbx + RV_DRAWS]
    mulss   xmm0, [rsp + 12]            ; u = uni * sum
    lea     rax, [rel residual]
    mov     ebp, [rax + r15 * 8 - 8]    ; residual.back().id
    xor     ecx, ecx
    xorps   xmm1, xmm1
.walk:
    cmp     ecx, r15d
    jae     .emit
    subss   xmm0, [rax + rcx * 8 + 4]   ; u -= e.p
    comiss  xmm1, xmm0
    jb      .walk_next                  ; u <= 0: this one
    mov     ebp, [rax + rcx * 8]
    jmp     .emit
.walk_next:
    inc     ecx
    jmp     .walk
.emit:
    mov     rax, [rbx + RV_OUT]
    mov     ecx, [rbx + RV_NOUT]
    mov     [rax + rcx * 4], ebp
    inc     dword [rbx + RV_NOUT]
    jmp     .done
.all_accepted:                          ; the card's sample at the last row
    imul    r13, r12, RW_SIZE
    add     r13, [rbx + RV_ROWS]
    mov     edx, [r13 + RW_ID]
    mov     rax, [rbx + RV_OUT]
    mov     ecx, [rbx + RV_NOUT]
    mov     [rax + rcx * 4], edx
    inc     dword [rbx + RV_NOUT]
.done:
    mov     eax, [rbx + RV_NOUT]
    jmp     .ret
.too_long:
    mov     eax, -1
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
