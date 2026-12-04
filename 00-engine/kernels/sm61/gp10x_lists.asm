; ============================================================================
; gp10x_lists.asm - each card's launch list for any pass of Flash-Next, made from a template and rules (LA85,
; p106/docs/list_rules.md). Miner Llama's lists for one card differ from pass to pass in a few fields only, and each
; such field is a rule of the pass's tokens n and first position s: the pool tables' rows R = max(64,
; ceil((floor((s+n)/4)+1)/64)*64) and the cache view V = max(256, ceil((s+n)/256)*256) (grids, block sizes, shared
; memory, counts and strides of the sparse-attention launches, the top-k's 2-D copy), the server's pass number k (the
; hop mailbox's sequence number 8k+1) and the input copy (the server keeps four copies of a pass's inputs and its hop
; slot, and moves to the next copy on every graph it builds). The templates and rules are generated from the censuses
; (gp10x_lists_tpl.inc, p106/tools/launch_census/list_rules.py gen) and every recorded pass of censuses r15, r18a,
; r18b, r18c and r19 within their reach is made exactly by them (p106/tests/lists/check_lists.sh).
;
; A template is one card's list of one kind in gp10x_reply_test's record layout (CR, 160 bytes: the 64-byte entries,
; blobs and pointers as layer_list.py writes them, the regions in census r15's snapshot order, the modules and kernels,
; the hop's buffers, the pass's input places), then:
;   +160 the hop's receive launch (an entry, or 0), +168 its send launch (or 0): Miner Llama's, which the replay
;        carries itself; kept for the check (their sequence number is patched too);
;   +176 the patch table, +184 its count: per entry dq target; dd width, quantity, multiplier, shift; dq addend:
;        [target] = ((quantity * multiplier) >> shift) + addend, the quantities 1 R, 2 V, 3 the power of two >= R,
;        4 ceil(R/256), 5 min(R/16, 20), 6 k, 7 the input copy.
; The 4-token templates hold the port's router (router_sgemm_tn in cuBLAS's order) where Miner Llama calls cuBLAS,
; as layer_list.py --cublas-router places it.
;
;   gp10x_lists_reset(edi = 0: after the server's two warm-up passes, the prompt's first pass next; 1: before them)
;   gp10x_lists_pass(edi = tokens n, esi = first position s, edx = flags) -> rax = the list kind (0..7) or -1
;       flags: 1 a warm-up or prompt pass (the server builds a graph for each), 2 the prompt's first pass, 4 its last
;       pass, 8 a warm-up pass. Kinds: 0 the first warm-up pass, 1 the second, 2 the prompt's first 4-token pass,
;       3 a middle 4-token pass, 4 the prompt's last pass of 4 tokens, 5 of 3, 6 of 2, 7 any 1-token pass (the
;       reply's, or a 1-token last prompt pass). Call it once per pass, in order: it advances the pass number and the
;       input copy. -1 (nothing changes): tokens not 1-4, a pass no kind covers (2 or 3 tokens not the prompt's last,
;       a 1-token prompt pass not the last, a warm-up pass not of 2 tokens, a first prompt pass not of 4 tokens or
;       also the last), R > LT_RMAX (past 512 pool rows the
;       top-k keeps 512 of them, a 1-token pass sorts with CUB, and from a cache view of 3,840 cells 4-token passes
;       take the sparse kernel: not recorded yet, so the rules stop there, at position 2,047), or a 2-token pass
;       ending on a 256-cell step (the dense tile kernel takes it; a prompt of 4k + 2 tokens never ends there).
;   gp10x_lists_card(edi = card) -> rax = the card's record for the pass gp10x_lists_pass took last, patched in place
;       (rdx = 0: no input-copy shift is needed, the record's pointers and input places are the pass's own copy);
;       rax = 0 when there is no pass or no template. Call it for each card before running the card's pass.
;   gp10x_lists_state() -> rax = the state: dq k of the next pass, the last pass's copy, n, R, V, kind, then the
;       quantities (8 qwords, by number).
; No libc, no SIMD.
; ============================================================================
bits 64
default rel

%define LT_HINOP    160
%define LT_HOUTOP   168
%define LT_PATCH    176
%define LT_NPATCH   184

global gp10x_lists_reset, gp10x_lists_pass, gp10x_lists_card, gp10x_lists_state, lt_recs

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
lt_q:       resq 8                              ; the quantities of the last pass, by number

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
    ; R = max(64, ceil((floor((s+n)/4) + 1)/64)*64), V = max(256, ceil((s+n)/256)*256)
    lea     eax, [r9 + r8]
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
    cmp     r11d, LT_RMAX
    ja      .no                                 ; past the rules' reach
    cmp     r8d, 2                              ; 2 tokens ending on a 256-cell step: the cache view does not exceed
    jne     .reach                              ; 0.9 (4R + 3) cells and the dense tile kernel takes the pass (no
    lea     eax, [r9 + r8]                      ; recorded list; a prompt of 4k + 2 tokens never ends there)
    test    eax, 255
    jz      .no
.reach:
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
    mov     edx, r11d                           ; 5 min(R/16, 20): the sparse decode kernel's splits
    shr     edx, 4
    mov     ecx, 20
    cmp     edx, ecx
    cmova   edx, ecx
    mov     [lt_q + 40], rdx
    mov     rdx, [lt_k]                         ; 6 k
    mov     [lt_q + 48], rdx
    mov     [lt_q + 56], rax                    ; 7 the copy
    inc     rdx
    mov     [lt_k], rdx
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
