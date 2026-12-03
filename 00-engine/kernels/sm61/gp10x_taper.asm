; ============================================================================
; gp10x_taper.asm - how Miner Llama splits a call's tokens into micro-batches under its micro-batch taper
; (--ubatch-taper; the v5 preset: short=600:64, with -ub 512): llama_ubatch_taper_plan and llama_ubatch_taper_floor
; from src/llama-batch.cpp, step for step. The split decides which kernels a prompt runs (1 to 8 tokens take the
; matrix-vector products, which round differently from the micro-batch kernels), so the port must split as Miner Llama
; does to give the same results.
;
;   gp10x_taper_plan(rdi = TP_* rules, esi = n_tokens, edx = n_ubatch, ecx = bit 0 head (the call starts with nothing in
;                    flight), bit 1 tail (the caller waits after it), r8 = u32 cuts[], r9d = number of cuts,
;                    [rsp + 8] = u32 out ends[] (room for n_tokens + cuts + 2)) -> eax = number of ends;
;                    0: the plain split (n_ubatch tokens at a time, the remainder last), as the C++ returns an empty plan
; Single-threaded (its scratch is static). SSE not used. Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

; ---- the rules (llama_ubatch_taper)
%define TP_HEAD_N   0
%define TP_HEAD_S   4
%define TP_TAIL_N   8
%define TP_TAIL_S   12
%define TP_SHORT_N  16
%define TP_SHORT_S  20
%define TP_MIN_S    24      ; 9 by default
%define TP_CUTS     28      ; 0 or 1
%define TP_SIZE     32

%define MAX_PIECES  65536

global gp10x_taper_plan

section .bss
alignb 16
t_rules:    resq 1
t_out:      resq 1
t_n:        resd 1          ; n_tokens
t_nub:      resd 1          ; n_ubatch
t_short:    resd 1          ; is_short
t_nhead:    resd 1
t_ntail:    resd 1
t_slo:      resd 1
t_cnt:      resd 1          ; ends so far
t_sz:       resd MAX_PIECES ; sizes for the floor step
t_plain:    resd MAX_PIECES
t_cuts:     resd 1024       ; the call's cuts inside it, sorted, each once
t_ncuts:    resd 1

section .text

; push_end(eax = end)
push_end:
    mov     rcx, [rel t_out]
    mov     edx, [rel t_cnt]
    mov     [rcx + rdx * 4], eax
    inc     dword [rel t_cnt]
    ret

; add(edi = b, esi = e, edx = s, ecx = remainder_first): [b, e) in pieces of s (clamped to s_lo .. n_ubatch)
add_range:
    cmp     esi, edi
    jbe     .ret
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi                    ; pos
    mov     r12d, esi                   ; e
    mov     eax, [rel t_nub]
    cmp     edx, eax
    cmova   edx, eax                    ; min(s, n_ubatch)
    mov     eax, [rel t_slo]
    cmp     edx, eax
    cmovb   edx, eax                    ; max(s_lo, ...)
    mov     r13d, edx                   ; s
    mov     eax, r12d
    sub     eax, ebx
    xor     edx, edx
    div     r13d                        ; edx = (e - b) % s
    test    ecx, ecx
    jz      .loop
    test    edx, edx
    jz      .loop
    add     ebx, edx
    mov     eax, ebx
    call    push_end
.loop:
    mov     eax, r12d
    sub     eax, ebx
    cmp     eax, r13d
    jb      .tail
    add     ebx, r13d
    mov     eax, ebx
    call    push_end
    jmp     .loop
.tail:
    cmp     ebx, r12d
    jae     .done
    mov     eax, r12d
    call    push_end
.done:
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; lay_out(edi = sb, esi = se)
lay_out:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12d, esi
    mov     r8, [rel t_rules]
    cmp     dword [rel t_short], 0
    je      .rules
    mov     edx, [r8 + TP_SHORT_S]
    xor     ecx, ecx
    call    add_range                   ; add(sb, se, short_s, false)
    jmp     .ret
.rules:
    ; add(sb, min(se, n_head), head_s, true)
    mov     edi, ebx
    mov     esi, r12d
    mov     eax, [rel t_nhead]
    cmp     esi, eax
    cmova   esi, eax
    mov     edx, [r8 + TP_HEAD_S]
    mov     ecx, 1
    call    add_range
    ; add(max(sb, n_head), min(se, n_tokens - n_tail), n_ubatch, false)
    mov     edi, ebx
    mov     eax, [rel t_nhead]
    cmp     edi, eax
    cmovb   edi, eax
    mov     esi, r12d
    mov     eax, [rel t_n]
    sub     eax, [rel t_ntail]
    cmp     esi, eax
    cmova   esi, eax
    mov     edx, [rel t_nub]
    xor     ecx, ecx
    call    add_range
    ; add(max(sb, n_tokens - n_tail), se, tail_s, false)
    mov     edi, ebx
    mov     eax, [rel t_n]
    sub     eax, [rel t_ntail]
    cmp     edi, eax
    cmovb   edi, eax
    mov     esi, r12d
    mov     r8, [rel t_rules]
    mov     edx, [r8 + TP_TAIL_S]
    xor     ecx, ecx
    call    add_range
.ret:
    pop     r12
    pop     rbx
    ret

; floor(esi = pieces in t_sz) -> esi = pieces after (llama_ubatch_taper_floor with min_s, n_ubatch)
floor_sizes:
    push    rbx
    push    r12
    push    r13
    mov     r8, [rel t_rules]
    mov     r12d, [r8 + TP_MIN_S]       ; min_s
    lea     r13d, [rsi * 2 + 2]         ; n_steps, from the size before
    lea     rbx, [rel t_sz]
.step:
    test    r13d, r13d
    jz      .ret
    dec     r13d
    xor     ecx, ecx                    ; i: the first piece under min_s
.find:
    cmp     ecx, esi
    jae     .ret                        ; none
    cmp     [rbx + rcx * 4], r12d
    jb      .found
    inc     ecx
    jmp     .find
.found:
    cmp     esi, 2
    jb      .ret
    mov     edx, ecx                    ; a = i > 0 ? i - 1 : 0
    test    edx, edx
    jz      .a0
    dec     edx
.a0:
    mov     eax, [rbx + rdx * 4]
    add     eax, [rbx + rdx * 4 + 4]    ; t = sz[a] + sz[b]
    cmp     eax, [rel t_nub]
    ja      .halve
    mov     [rbx + rdx * 4], eax        ; join, then erase b
    lea     ecx, [rdx + 1]
.erase:
    lea     edi, [rcx + 1]
    cmp     edi, esi
    jae     .erased
    mov     edi, [rbx + rcx * 4 + 4]
    mov     [rbx + rcx * 4], edi
    inc     ecx
    jmp     .erase
.erased:
    dec     esi
    jmp     .step
.halve:
    mov     ecx, eax
    shr     ecx, 1                      ; t / 2
    sub     eax, ecx                    ; t - t / 2
    mov     [rbx + rdx * 4], eax
    mov     [rbx + rdx * 4 + 4], ecx
    jmp     .step
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; sizes_from_ends(edi = first end index, esi = start position) -> eax = pieces in t_sz (the ends from index edi on)
sizes_from_ends:
    mov     r8, [rel t_out]
    lea     r9, [rel t_sz]
    xor     eax, eax
    mov     ecx, edi
.l:
    cmp     ecx, [rel t_cnt]
    jae     .ret
    mov     edx, [r8 + rcx * 4]
    mov     r10d, edx
    sub     edx, esi
    mov     [r9 + rax * 4], edx
    mov     esi, r10d
    inc     eax
    inc     ecx
    jmp     .l
.ret:
    ret

; ends_from_sizes(edi = first end index, esi = start position, edx = pieces): t_out[edi..] = running ends; t_cnt set
ends_from_sizes:
    mov     r8, [rel t_out]
    lea     r9, [rel t_sz]
    xor     ecx, ecx
.l:
    cmp     ecx, edx
    jae     .ret
    add     esi, [r9 + rcx * 4]
    mov     [r8 + rdi * 4], esi
    inc     edi
    inc     ecx
    jmp     .l
.ret:
    mov     [rel t_cnt], edi
    ret

gp10x_taper_plan:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rax, [rsp + 64]             ; the 7th argument: out
    mov     [rel t_out], rax
    mov     [rel t_rules], rdi
    mov     [rel t_n], esi
    mov     [rel t_nub], edx
    mov     dword [rel t_cnt], 0
    mov     r12d, ecx                   ; head/tail bits
    mov     r13, r8                     ; cuts
    mov     r14d, r9d                   ; number of cuts
    mov     rbx, rdi
    ; enabled(), n_tokens, n_ubatch
    xor     eax, eax
    test    esi, esi
    jz      .empty
    test    edx, edx
    jz      .empty
    mov     ecx, [rbx + TP_HEAD_N]
    test    ecx, ecx
    jz      .e1
    cmp     dword [rbx + TP_HEAD_S], 0
    jne     .enabled
.e1:
    cmp     dword [rbx + TP_TAIL_N], 0
    je      .e2
    cmp     dword [rbx + TP_TAIL_S], 0
    jne     .enabled
.e2:
    cmp     dword [rbx + TP_SHORT_N], 0
    je      .empty
    cmp     dword [rbx + TP_SHORT_S], 0
    je      .empty
.enabled:
    ; is_short = head && tail && short_n > 0 && short_s > 0 && n_tokens <= short_n
    xor     eax, eax
    mov     ecx, r12d
    and     ecx, 3
    cmp     ecx, 3
    jne     .s_done
    mov     ecx, [rbx + TP_SHORT_N]
    test    ecx, ecx
    jz      .s_done
    cmp     dword [rbx + TP_SHORT_S], 0
    je      .s_done
    cmp     [rel t_n], ecx
    ja      .s_done
    mov     eax, 1
.s_done:
    mov     [rel t_short], eax
    ; n_head = !short && head && head_n > 0 && head_s > 0 ? min(head_n, n_tokens) : 0
    xor     ecx, ecx
    test    eax, eax
    jnz     .h_done
    test    r12d, 1
    jz      .h_done
    mov     edx, [rbx + TP_HEAD_N]
    test    edx, edx
    jz      .h_done
    cmp     dword [rbx + TP_HEAD_S], 0
    je      .h_done
    mov     ecx, [rel t_n]
    cmp     ecx, edx
    cmova   ecx, edx
.h_done:
    mov     [rel t_nhead], ecx
    ; n_tail = !short && tail && tail_n > 0 && tail_s > 0 ? min(tail_n, n_tokens - n_head) : 0
    xor     edx, edx
    test    eax, eax
    jnz     .t_done
    test    r12d, 2
    jz      .t_done
    mov     r8d, [rbx + TP_TAIL_N]
    test    r8d, r8d
    jz      .t_done
    cmp     dword [rbx + TP_TAIL_S], 0
    je      .t_done
    mov     edx, [rel t_n]
    sub     edx, ecx
    cmp     edx, r8d
    cmova   edx, r8d
.t_done:
    mov     [rel t_ntail], edx
    test    eax, eax
    jnz     .planned
    or      ecx, edx
    jz      .empty                      ; no rule touches this call
.planned:
    ; use_min = min_s > 1 && n_ubatch >= 2 * min_s && n_tokens >= min_s; s_lo = use_min ? min_s : 1
    xor     r15d, r15d                  ; use_min
    mov     eax, [rbx + TP_MIN_S]
    cmp     eax, 1
    jbe     .m_done
    lea     ecx, [rax * 2]
    cmp     [rel t_nub], ecx
    jb      .m_done
    cmp     [rel t_n], eax
    jb      .m_done
    mov     r15d, 1
.m_done:
    mov     dword [rel t_slo], 1
    test    r15d, r15d
    jz      .slo
    mov     eax, [rbx + TP_MIN_S]
    mov     [rel t_slo], eax
.slo:
    ; the cuts inside the call, sorted, each once (only read with cuts=1)
    mov     dword [rel t_ncuts], 0
    cmp     dword [rbx + TP_CUTS], 0
    je      .whole
    xor     ebp, ebp
.cut:
    cmp     ebp, r14d
    jae     .cuts_sorted
    mov     eax, [r13 + rbp * 4]
    inc     ebp
    test    eax, eax
    jz      .cut
    cmp     eax, [rel t_n]
    jae     .cut
    ; insert into t_cuts (sorted, no duplicates)
    lea     r8, [rel t_cuts]
    mov     ecx, [rel t_ncuts]
    xor     edx, edx
.pos:
    cmp     edx, ecx
    jae     .ins
    cmp     [r8 + rdx * 4], eax
    je      .cut                        ; already there
    ja      .ins
    inc     edx
    jmp     .pos
.ins:
    cmp     ecx, 1024
    jae     .cut
.shift:
    cmp     ecx, edx
    jbe     .put
    mov     r9d, [r8 + rcx * 4 - 4]
    mov     [r8 + rcx * 4], r9d
    dec     ecx
    jmp     .shift
.put:
    mov     [r8 + rdx * 4], eax
    inc     dword [rel t_ncuts]
    jmp     .cut
.cuts_sorted:
    cmp     dword [rel t_ncuts], 0
    jne     .segments
.whole:
    ; ---- the plan of the whole call
    xor     edi, edi
    mov     esi, [rel t_n]
    call    lay_out
    test    r15d, r15d
    jz      .stock
    xor     edi, edi
    xor     esi, esi
    call    sizes_from_ends
    mov     esi, eax
    call    floor_sizes
    mov     edx, esi
    xor     edi, edi
    xor     esi, esi
    call    ends_from_sizes
.stock:
    ; the plain split (n_ubatch at a time, the remainder last) is returned as no plan
    mov     r8, [rel t_out]
    xor     ecx, ecx
    xor     r9d, r9d                    ; (i + 1) * n_ubatch, 64-bit as the C++ computes it
    mov     r10d, [rel t_nub]
    mov     r11d, [rel t_n]
.st:
    cmp     ecx, [rel t_cnt]
    jae     .is_stock
    add     r9, r10
    mov     rax, r9
    cmp     rax, r11
    cmova   rax, r11                    ; min(n_tokens, (i + 1) * n_ubatch)
    mov     edx, [r8 + rcx * 4]
    cmp     rdx, rax
    jne     .result
    inc     ecx
    jmp     .st
.is_stock:
    jmp     .empty

    ; ---- cuts=1: each segment between the cuts on its own
.segments:
    xor     r14d, r14d                  ; sb
    xor     ebp, ebp                    ; k
    xor     r13d, r13d                  ; plain count
.seg:
    mov     eax, [rel t_ncuts]
    cmp     ebp, eax
    ja      .seg_done
    mov     r12d, [rel t_n]             ; se
    jae     .se_set
    lea     rcx, [rel t_cuts]
    mov     r12d, [rcx + rbp * 4]
.se_set:
    mov     ebx, [rel t_cnt]            ; first
    mov     edi, r14d
    mov     esi, r12d
    call    lay_out
    ; use_min_seg = min_s > 1 && n_ubatch >= 2 * min_s
    mov     r8, [rel t_rules]
    mov     eax, [r8 + TP_MIN_S]
    cmp     eax, 1
    jbe     .plain_seg
    lea     ecx, [rax * 2]
    cmp     [rel t_nub], ecx
    jb      .plain_seg
    mov     ecx, r12d
    sub     ecx, r14d
    cmp     ecx, eax
    jb      .one_piece
    mov     edi, ebx
    mov     esi, r14d
    call    sizes_from_ends
    mov     esi, eax
    call    floor_sizes
    mov     edx, esi
    mov     edi, ebx
    mov     esi, r14d
    call    ends_from_sizes
    jmp     .plain_seg
.one_piece:
    mov     [rel t_cnt], ebx
    mov     eax, r12d
    call    push_end
.plain_seg:
    ; the plain split of this segment
    mov     eax, r14d
    lea     r8, [rel t_plain]
.pl:
    cmp     eax, r12d
    jae     .pl_done
    add     eax, [rel t_nub]
    cmp     eax, r12d
    cmova   eax, r12d
    mov     [r8 + r13 * 4], eax
    inc     r13d
    jmp     .pl
.pl_done:
    mov     r14d, r12d
    inc     ebp
    jmp     .seg
.seg_done:
    ; ends == plain: no plan
    cmp     r13d, [rel t_cnt]
    jne     .result
    mov     r8, [rel t_out]
    lea     r9, [rel t_plain]
    xor     ecx, ecx
.cmp:
    cmp     ecx, r13d
    jae     .empty
    mov     eax, [r8 + rcx * 4]
    cmp     eax, [r9 + rcx * 4]
    jne     .result
    inc     ecx
    jmp     .cmp
.result:
    mov     eax, [rel t_cnt]
    jmp     .ret
.empty:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
