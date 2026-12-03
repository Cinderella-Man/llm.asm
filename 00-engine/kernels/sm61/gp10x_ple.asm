; ============================================================================
; gp10x_ple.asm - the rows of Flash-Next's n-gram table (the PLE at layer 1) that one token reads: the host's share of
; the n-gram step, computed per token on the Celeron, exactly as Miner Llama computes them
; (llama_ngram_prefetch::token_rows in src/llama-ngram-prefetch.cpp, the loop of llm_graph_input_qwen4exp_ple).
;
;   gp10x_ple_rows(edi = token, rsi = int32 predecessors[n_gram - 1] (oldest first; < 0 = missing),
;                  rdx = PLE_* parameter record, rcx = int32 out[(n_gram - 1) * heads_per_ngram]) -> void
;
; The token and its predecessors form a context; a missing predecessor or an end-of-sequence token cuts it there,
; and everything at or before the cut reads as end-of-sequence (the token itself does not cut). For each n-gram length
; n = 2 .. n_gram, mixed = ctx[0] * m[0] ^ ctx[1] * m[1] ^ ... ^ ctx[n-1] * m[n-1] (64-bit, wrapping), and each of its
; heads takes row (mixed mod vocab[h]) + offset[h]. Flash-Next: n_gram 3, 8 heads an n-gram, so 16 rows of 160 values.
; Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
; ============================================================================
bits 64
default rel

; ---- the parameter record (from the GGUF's qwen4exp.ple.* keys)
%define PLE_NGRAM       0       ; u32: ple.ngram_size (2 to 8)
%define PLE_PER_GRAM    4       ; u32: ple.heads_per_ngram
%define PLE_EOS         8       ; u32: ple.eos_token_id
%define PLE_MULT        16      ; u64[8]: ple.layer_multipliers
%define PLE_OFFSET      80      ; u32[64]: ple.head_offsets
%define PLE_VOCAB       336     ; u32[64]: ple.head_vocab_sizes
%define PLE_SIZE        592

global gp10x_ple_rows

section .text
gp10x_ple_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                         ; ctx[8] (int64)
    mov     r12, rdx                        ; parameters
    mov     r13, rcx                        ; out
    mov     r14d, [r12 + PLE_NGRAM]
    movsxd  rax, edi
    mov     [rsp], rax                      ; ctx[0] = the token
    ; ctx[s] for s = 1 .. n_gram-1: predecessor prev[n_prev - s], cut at the first missing one or EOS
    lea     r15d, [r14 - 1]                 ; n_prev
    xor     ebx, ebx                        ; cut
    mov     ecx, 1
    mov     ebp, [r12 + PLE_EOS]
.ctx:
    cmp     ecx, r14d
    jae     .ctx_done
    mov     rax, -1                         ; LLAMA_TOKEN_NULL once cut
    test    ebx, ebx
    jnz     .have
    mov     edx, r15d
    sub     edx, ecx
    movsxd  rax, dword [rsi + rdx * 4]
.have:
    test    rax, rax
    js      .cut
    cmp     eax, ebp
    jne     .keep
.cut:
    mov     ebx, 1
.keep:
    test    ebx, ebx
    jz      .store
    mov     eax, ebp                        ; cut: reads as EOS
.store:
    mov     [rsp + rcx * 8], rax
    inc     ecx
    jmp     .ctx
.ctx_done:
    ; n-gram lengths n = 2 .. n_gram
    mov     r15d, 2
.gram:
    cmp     r15d, r14d
    ja      .done
    mov     rax, [rsp]
    imul    rax, [r12 + PLE_MULT]           ; low 64 bits: the same as an unsigned product
    mov     rbx, rax                        ; mixed
    mov     ecx, 1
.mix:
    cmp     ecx, r15d
    jae     .heads
    mov     rax, [rsp + rcx * 8]
    imul    rax, [r12 + PLE_MULT + rcx * 8]
    xor     rbx, rax
    inc     ecx
    jmp     .mix
.heads:
    lea     eax, [r15 - 2]
    imul    eax, [r12 + PLE_PER_GRAM]       ; base head
    mov     r8d, eax
    xor     r9d, r9d                        ; g
.head:
    cmp     r9d, [r12 + PLE_PER_GRAM]
    jae     .next_gram
    lea     r10d, [r8 + r9]                 ; h
    mov     r11d, [r12 + PLE_VOCAB + r10 * 4]
    mov     rax, rbx
    xor     edx, edx
    div     r11                             ; mixed mod vocab[h] (unsigned 64-bit)
    add     edx, [r12 + PLE_OFFSET + r10 * 4]
    mov     [r13 + r10 * 4], edx            ; as int32
    inc     r9d
    jmp     .head
.next_gram:
    inc     r15d
    jmp     .gram
.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
