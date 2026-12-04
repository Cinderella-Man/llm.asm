; ============================================================================
; gp10x_lists.asm - each card's launch list for any pass of Flash-Next, made from a template and rules (LA85, LA95;
; p106/docs/list_rules.md). Miner Llama's lists for one card differ from pass to pass in a few fields only, and each
; such field is a rule of the pass's tokens n and first position s: the pool tables' rows R = max(64,
; ceil((floor((s+n)/4)+1)/64)*64) and the cache view V = max(256, ceil((s+n)/256)*256) (grids, block sizes, shared
; memory, counts and strides of the sparse-attention launches, the top-k's 2-D copy), the server's pass number k (the
; hop mailbox's sequence number 8k+1) and the input copy (the server keeps four copies of a pass's inputs and its hop
; slot, and moves to the next copy on every graph it builds). Where R and V cross the engine's own bounds a pass runs
; other kernels: from a cache view of 0.45 n (4 min(R, 512) + 3) cells the sparse attention instead of the tile
; kernel, and past 512 pool rows other top-k's over the pools (bitonic for 2-10 rows to 1,024; then the radix top-k;
; for one row CUB's argsort to 4,096, then the radix top-k). So a pass's kind is its shape and that variant, and each
; kind has its own template. The templates and rules are generated from the censuses (gp10x_lists_tpl.inc,
; p106/tools/launch_census/list_rules.py gen) and every recorded pass of censuses r15, r18a, r18b, r18c, r19, r20a,
; r20b, r20c and r20d is made exactly by them (p106/tests/lists/check_lists.sh).
;
; A template is one card's list of one kind in gp10x_reply_test's record layout (CR, 160 bytes: the 64-byte entries,
; blobs and pointers as layer_list.py writes them, the regions in census r15's snapshot order, the modules and kernels,
; the hop's buffers, the pass's input places), then:
;   +160 the hop's receive launch (an entry, or 0), +168 its send launch (or 0): Miner Llama's, which the replay
;        carries itself; kept for the check (their sequence number is patched too);
;   +176 the patch table, +184 its count: per entry dq target; dd width, quantity, multiplier, shift; dq addend:
;        [target] = ((quantity * multiplier) >> shift) + addend, the quantities 1 R, 2 V, 3 the power of two >= R,
;        4 ceil(R/256), 5 the sparse kernel's splits min(n_kv_max/64, ceil(20/n)), 6 k, 7 the input copy,
;        8 min(R, 512), 9 the radix top-k's blocks_per_row min(ceil(R/1024), 64), 10 its block_cols
;        ceil(R/(256 blocks_per_row)) * 256.
; The 4-token templates hold the port's router (router_sgemm_tn in cuBLAS's order) where Miner Llama calls cuBLAS,
; as layer_list.py --cublas-router places it.
;
;   gp10x_lists_reset(edi = 0: after the server's two warm-up passes, the prompt's first pass next; 1: before them)
;   gp10x_lists_pass(edi = tokens n, esi = first position s, edx = flags) -> rax = the list kind (0..LT_NKIND-1) or -1
;       flags: 1 a warm-up or prompt pass (the server builds a graph for each), 2 the prompt's first pass, 4 its last
;       pass, 8 a warm-up pass. Kinds (lt_kindmap): 0 the first warm-up pass, 1 the second, 2 the prompt's first
;       4-token pass, 3 a middle 4-token pass (dense attention, bitonic top-k), 4 the prompt's last pass of 4 tokens
;       (dense, bitonic), 5 of 3 (dense, bitonic), 6 of 2 (sparse, bitonic), 7 any 1-token pass (the reply's, or a
;       1-token last prompt pass; sparse, bitonic): LA85's eight; and past position 2,047 (LA95): 8 a middle 4-token
;       pass with sparse attention, 9 the same with the radix top-k, 10 the 3-token last pass sparse, 11 the same with
;       the radix top-k, 12 the 2-token last pass with the radix top-k, 13 a 1-token pass with CUB's argsort, 14 with
;       the radix top-k. Call it once per pass, in order: it advances the pass number and the input copy. -1 (nothing
;       changes): tokens not 1-4, a pass no shape covers (2 or 3 tokens not the prompt's last, a 1-token prompt pass not
;       the last, a warm-up pass not of 2 tokens, a first prompt pass not of 4 tokens or also the last), s + n past
;       the reach (LT_SNMAX_1 for 1 token, LT_SNMAX_N for more: past it the radix top-k's blocks step where no census
;       recorded them), or a shape and variant no census recorded (the prompt's last 4-token pass with sparse attention,
;       from a view of 3,840 cells; a 2-token pass with dense attention: one ending on a 256-cell step below 2,048).
;   gp10x_lists_card(edi = card) -> rax = the card's record for the pass gp10x_lists_pass took last, patched in place
;       (rdx = 0: no input-copy shift is needed, the record's pointers and input places are the pass's own copy);
;       rax = 0 when there is no pass or no template. Call it for each card before running the card's pass.
;   gp10x_lists_save(), gp10x_lists_restore(): the walk copied aside and put back (LA97: a plan ahead of the run).
;   gp10x_lists_state() -> rax = the state: dq k of the next pass, the last pass's copy, n, R, V, kind, then the
;       quantities (11 qwords, by number).
; No libc, no SIMD.
; ============================================================================
bits 64
default rel

%define LT_HINOP    160
%define LT_HOUTOP   168
%define LT_PATCH    176
%define LT_NPATCH   184

global gp10x_lists_reset, gp10x_lists_pass, gp10x_lists_card, gp10x_lists_state, lt_recs
global gp10x_lists_save, gp10x_lists_restore

%include "gp10x_lists_tpl.inc"

section .bss
alignb 8
lt_state:
lt_k:       resq 1                              ; the server's number of the next pass (the warm-up's are 0 and 1)
lt_copy:    resq 1                              ; the input copy of the last pass
lt_n:       resq 1                              ; the last pass's tokens, pool rows and cache view
lt_r:       resq 1
lt_v:       resq 1
lt_kind:    resq 1                              ; the last pass's kind, -1 none
lt_q:       resq 11                             ; the quantities of the last pass, by number
lt_state_end:
lt_saved:   resb lt_state_end - lt_state        ; LA97: gp10x_lists_save's copy of the walk

section .rodata
lt_splits:  db 0, 20, 10, 7, 5                  ; ceil(4 * 10 SMs / (2 KV heads * n)) by tokens n

section .text

gp10x_lists_reset:
    xor     eax, eax
    mov     [lt_n], rax
    mov     [lt_r], rax
    mov     [lt_v], rax
    mov     qword [lt_kind], -1
    mov     qword [lt_k], 2                     ; after the warm-up: the prompt's first pass is the server's pass 2,
    mov     qword [lt_copy], 0                  ; the warm-up's second used copy 0
    test    edi, edi
    jz      .done
    mov     qword [lt_k], 0                     ; before it: the first pass builds and takes copy 3
    mov     qword [lt_copy], 2
.done:
    ret

; LA97: gp10x_lists_save() copies the walk (the server's next pass number, the input copy, the last pass and its
; quantities) aside, gp10x_lists_restore() puts it back: a plan walks ahead of the run (each pass taken once) and the run
; walks the same passes again from the same walk, so each turn of a chat continues the server's pass numbers and input
; copies instead of starting again from the warm-up's end
gp10x_lists_save:
    lea     rsi, [lt_state]
    lea     rdi, [lt_saved]
    mov     ecx, lt_state_end - lt_state
    rep     movsb
    ret

gp10x_lists_restore:
    lea     rsi, [lt_saved]
    lea     rdi, [lt_state]
    mov     ecx, lt_state_end - lt_state
    rep     movsb
    ret

gp10x_lists_state:
    lea     rax, [lt_state]
    ret

; gp10x_lists_pass(edi = n, esi = s, edx = flags) -> rax = kind or -1
gp10x_lists_pass:
    push    rbx
    mov     r8d, edi                            ; n
    mov     r9d, esi                            ; s
    mov     r10d, edx                           ; flags
    lea     eax, [r8 - 1]
    cmp     eax, 3
    ja      .no
    ; the kind
    test    r10d, 8
    jz      .notwarm
    cmp     r8d, 2
    jne     .no
    xor     ebx, ebx                            ; 0: the first warm-up pass, 1: the second
    cmp     qword [lt_k], 0
    je      .kind
    mov     ebx, 1
    jmp     .kind
.notwarm:
    test    r10d, 2                             ; the prompt's first pass: 4 tokens, and not also its last (a prompt
    jz      .notfirst                           ; of one pass has no recorded list)
    cmp     r8d, 4
    jne     .no
    test    r10d, 4
    jnz     .no
.notfirst:
    cmp     r8d, 4
    jne     .not4
    mov     ebx, 2                              ; the prompt's first
    test    r10d, 2
    jnz     .kind
    mov     ebx, 4                              ; its last
    test    r10d, 4
    jnz     .kind
    mov     ebx, 3                              ; a middle pass
    jmp     .kind
.not4:
    cmp     r8d, 1
    je      .one
    test    r10d, 4                             ; 2 or 3 tokens: only as the prompt's last pass
    jz      .no
    mov     ebx, 5                              ; 3 tokens
    cmp     r8d, 3
    je      .kind
    mov     ebx, 6                              ; 2 tokens
    jmp     .kind
.one:
    mov     ebx, 7
    test    r10d, 1                             ; a 1-token prompt pass only as the last
    jz      .kind
    test    r10d, 4
    jz      .no
.kind:
    ; the reach: s + n <= LT_SNMAX_1 for a 1-token pass, LT_SNMAX_N for more tokens
    lea     eax, [r9 + r8]
    mov     edx, LT_SNMAX_N
    mov     ecx, LT_SNMAX_1
    cmp     r8d, 1
    cmove   edx, ecx
    cmp     eax, edx
    ja      .no
    ; R = max(64, ceil((floor((s+n)/4) + 1)/64)*64), V = max(256, ceil((s+n)/256)*256)
    mov     ecx, eax
    shr     eax, 2
    add     eax, 64                             ; + 1, + 63
    and     eax, -64
    mov     edx, 64
    cmp     eax, edx
    cmovb   eax, edx
    mov     r11d, eax                           ; R
    add     ecx, 255
    and     ecx, -256
    mov     edx, 256
    cmp     ecx, edx
    cmovb   ecx, edx                            ; V
    ; the variant: the attention (fasp_rule_takes, mode 1, ratio 0.45: sparse unless 20 V < 9 n (4 min(R, 512) + 3))
    ; and the pools' top-k (top_k_pick: bitonic while R <= 512, or for 2+ rows while R <= 1,024; then the radix top-k
    ; for 2+ rows; 1 row: CUB's argsort while R <= 4,096, the radix top-k beyond)
    mov     eax, r11d
    mov     edx, LT_RCMAX
    cmp     eax, edx
    cmova   eax, edx                            ; min(R, 512)
    lea     eax, [rax * 4 + 3]                  ; n_kv_max
    imul    eax, r8d
    imul    eax, eax, 9                         ; 9 n n_kv_max
    imul    edx, ecx, 20                        ; 20 V
    xor     esi, esi
    cmp     edx, eax
    jb      .dense
    mov     esi, 4                              ; sparse
.dense:
    cmp     r11d, 512
    jbe     .topk                               ; bitonic (0)
    cmp     r8d, 1
    je      .onerow
    cmp     r11d, 1024
    jbe     .topk
    add     esi, 2                              ; radix
    jmp     .topk
.onerow:
    inc     esi                                 ; CUB's argsort
    cmp     r11d, 4096
    jbe     .topk
    inc     esi                                 ; radix
.topk:
    lea     eax, [rbx * 8 + rsi]
    lea     rdx, [lt_kindmap]
    movsx   ebx, byte [rdx + rax]               ; the kind, -1 where no recorded list has this shape and variant
    test    ebx, ebx
    js      .no
    ; the input copy: the next one when the server builds a graph: for every warm-up and prompt pass, and for a reply
    ; pass whose tokens, pool rows or cache view differ from the pass before (else the graph is reused)
    mov     rax, [lt_copy]
    test    r10d, 1
    jnz     .build
    cmp     r8, [lt_n]
    jne     .build
    cmp     r11, [lt_r]
    jne     .build
    cmp     rcx, [lt_v]
    je      .same
.build:
    inc     eax
    and     eax, 3
.same:
    mov     [lt_copy], rax
    mov     [lt_n], r8
    mov     [lt_r], r11
    mov     [lt_v], rcx
    mov     [lt_kind], rbx
    ; the quantities
    mov     qword [lt_q], 0
    mov     [lt_q + 8], r11                     ; 1 R
    mov     [lt_q + 16], rcx                    ; 2 V
    mov     edx, 1                              ; 3 the power of two >= R
.p2:
    cmp     edx, r11d
    jae     .p2done
    shl     edx, 1
    jmp     .p2
.p2done:
    mov     [lt_q + 24], rdx
    lea     edx, [r11 + 255]                    ; 4 ceil(R/256)
    shr     edx, 8
    mov     [lt_q + 32], rdx
    mov     edx, r11d                           ; 8 min(R, 512)
    mov     ecx, LT_RCMAX
    cmp     edx, ecx
    cmova   edx, ecx
    mov     [lt_q + 64], rdx
    lea     edx, [rdx * 4 + 3]                  ; 5 the sparse kernel's splits (fasp_pick_splits):
    shr     edx, 6                              ; min(n_kv_max/64, ceil(4 * 10 SMs / (2 KV heads * n)))
    lea     rcx, [lt_splits]
    movzx   ecx, byte [rcx + r8]
    cmp     edx, ecx
    cmova   edx, ecx
    mov     [lt_q + 40], rdx
    mov     rdx, [lt_k]                         ; 6 k
    mov     [lt_q + 48], rdx
    mov     [lt_q + 56], rax                    ; 7 the copy
    inc     rdx
    mov     [lt_k], rdx
    lea     eax, [r11 + 1023]                   ; 9 the radix top-k's blocks_per_row = min(ceil(R/1024), 64)
    shr     eax, 10
    mov     ecx, 64
    cmp     eax, ecx
    cmova   eax, ecx
    mov     [lt_q + 72], rax
    shl     eax, 8                              ; 10 its block_cols = ceil(R/(256 blocks_per_row)) * 256
    mov     ecx, eax
    lea     eax, [r11 + rcx - 1]
    xor     edx, edx
    div     ecx
    shl     eax, 8
    mov     [lt_q + 80], rax
    mov     rax, rbx
    pop     rbx
    ret
.no:
    mov     rax, -1
    pop     rbx
    ret

; gp10x_lists_card(edi = card) -> rax = record (patched) or 0, rdx = 0
gp10x_lists_card:
    push    rbx
    xor     eax, eax
    mov     rcx, [lt_kind]
    test    rcx, rcx
    js      .out
    cmp     edi, LT_NCARD
    jae     .out
    imul    rcx, rcx, LT_NCARD
    add     ecx, edi
    lea     rdx, [lt_recs]
    mov     rax, [rdx + rcx * 8]
    test    rax, rax
    jz      .out
    mov     rbx, [rax + LT_PATCH]
    mov     r8, [rax + LT_NPATCH]
    lea     r10, [lt_q]
.patch:
    test    r8, r8
    jz      .out
    mov     r9, [rbx]                           ; the target
    mov     ecx, [rbx + 12]                     ; the quantity
    mov     r11, [r10 + rcx * 8]
    movsxd  rdx, dword [rbx + 16]               ; the multiplier
    imul    r11, rdx
    mov     ecx, [rbx + 20]                     ; the shift
    sar     r11, cl
    add     r11, [rbx + 24]                     ; the addend
    mov     edx, [rbx + 8]                      ; the width
    cmp     edx, 8
    je      .w8
    cmp     edx, 4
    je      .w4
    cmp     edx, 2
    je      .w2
    mov     [r9], r11b
    jmp     .next
.w2:
    mov     [r9], r11w
    jmp     .next
.w4:
    mov     [r9], r11d
    jmp     .next
.w8:
    mov     [r9], r11
.next:
    add     rbx, 32
    dec     r8
    jmp     .patch
.out:
    xor     edx, edx
    pop     rbx
    ret
