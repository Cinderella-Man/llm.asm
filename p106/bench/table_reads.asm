; ============================================================================
; table_reads.asm - what reading Flash-Next's n-gram table costs on the rig (QUEUES LA31r/LA32r): the 28.8 GB table
; (per_layer_token_embd.weight, IQ4_NL, 160 values a row) stays on the SSD, memory-mapped, and each token reads 16
; rows of it (gp10x_ple.asm). Miner Llama maps it with random-access advice and asks the kernel for a token's row pages
; (madvise MADV_WILLNEED) as soon as the token is drafted (LLAMA_DRAFT_PREFETCH=1), so the reads overlap the cards.
;
;   table_reads <first shard> [tokens (default 2000, at most 8192)] [verify]
;
; Opens the model with gguf_p106.asm, takes the hash constants from its qwen4exp.ple.* keys, and over a pseudo-random
; token stream (each token's context: the two before it) times per token, with clock_gettime:
;   rows only      the 16 row numbers (16 64-bit divisions), no memory touched;
;   cold faults    the rows read straight from the mapping (page faults, synchronous), on tokens not read before;
;   madvise ahead  the rows of the token 4 ahead asked for (MADV_WILLNEED), then this token's rows read, on new tokens;
;   warm           the cold-fault tokens again (their pages now in memory);
;   madvise chunks Miner Llama's way (llama_prefetch, src/llama-mmap.cpp): a chunk of 32 tokens' rows as page ranges,
;                  sorted by address, touching ones merged, one madvise(MADV_WILLNEED) per merged range, a chunk ahead
;                  of the tokens being read; on new tokens.
; Prints per method the mean, the 50th, 90th and 99th percentiles and the maximum, in nanoseconds a token. "verify":
; the table is a test table whose rows each begin with their own row number (u32); every row read is checked.
; Only Linux system calls; SSE2 at most.
; ============================================================================
bits 64
default rel

extern gguf_open, gguf_find_tensor, gguf_find_kv, g_gguf, gp10x_ple_rows

%define GM_BASE         16
%define GT_TYPE         12
%define GT_NE           16
%define GT_SHARD        48
%define GT_OFFSET       56
%define GT_BYTES        64
%define GK_VALUE        16
%define PLE_NGRAM       0
%define PLE_PER_GRAM    4
%define PLE_EOS         8
%define PLE_MULT        16
%define PLE_OFFSET      80
%define PLE_VOCAB       336
%define PLE_SIZE        592

%define MAX_TOK         8192
%define AHEAD           4
%define CHUNK           32
%define MADV_RANDOM     1
%define MADV_WILLNEED   3

section .rodata
t_name:     db "per_layer_token_embd.weight", 0
k_ngram:    db "qwen4exp.ple.ngram_size", 0
k_per:      db "qwen4exp.ple.heads_per_ngram", 0
k_eos:      db "qwen4exp.ple.eos_token_id", 0
k_mult:     db "qwen4exp.ple.layer_multipliers", 0
k_off:      db "qwen4exp.ple.head_offsets", 0
k_voc:      db "qwen4exp.ple.head_vocab_sizes", 0
k_tokens:   db "tokenizer.ggml.tokens", 0
s_verify:   db "verify", 0
s_usage:    db "usage: table_reads <first shard> [tokens] [verify]", 10, 0
s_nomodel:  db "table_reads: the model did not open (gguf_open ", 0
s_notab:    db "table_reads: no per_layer_token_embd.weight or qwen4exp.ple.* keys in this model", 10, 0
s_close:    db ")", 10, 0
s_table:    db "table: per_layer_token_embd.weight, ", 0
s_rows:     db " rows of ", 0
s_bytes:    db " bytes, ", 0
s_heads:    db " rows a token; ", 0
s_tokens:   db " tokens a method", 10, 0
s_m0:       db "rows only:     ", 0
s_m1:       db "cold faults:   ", 0
s_m2:       db "madvise ahead: ", 0
s_m3:       db "warm:          ", 0
s_m4:       db "madvise chunks:", 0
s_mean:     db "mean ", 0
s_p50:      db " ns, p50 ", 0
s_p90:      db ", p90 ", 0
s_p99:      db ", p99 ", 0
s_max:      db ", max ", 0
s_ns:       db " ns a token", 10, 0
s_ver:      db "rows verified: ", 0
s_of:       db " of ", 0
s_bad:      db " (first wrong row: ", 0
s_nl:       db 10, 0

section .bss
alignb 16
ple:        resb PLE_SIZE
tokens:     resd 4 * MAX_TOK + 2 * CHUNK
ranges:     resq 2 * CHUNK * 64         ; (start, end) page ranges of a chunk's rows
times_ns:   resq MAX_TOK
rows:       resd 64
num_buf:    resb 32
ts:         resq 2
tab_base:   resq 1
row_bytes:  resq 1
n_rows:     resq 1
n_heads:    resq 1
n_tok:      resq 1
verify:     resq 1
checked:    resq 1
wrong:      resq 1
first_bad:  resq 1
sink:       resq 1
rng:        resq 1

section .text
global _start

; ---- output
write_str:                              ; rdi = NUL-terminated string
    mov     rsi, rdi
    xor     edx, edx
.l:
    cmp     byte [rsi + rdx], 0
    je      .w
    inc     rdx
    jmp     .l
.w:
    mov     eax, 1
    mov     edi, 1
    syscall
    ret
print_u64:                              ; rdi = value
    lea     rsi, [num_buf + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    mov     rdi, rsi
    jmp     write_str

now_ns:                                 ; -> rax = CLOCK_MONOTONIC in ns
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    rax, rax, 1000000000
    add     rax, [ts + 8]
    ret

; ---- a GGUF array element (u32 or u64 elements): rdi = key -> rsi = data, ecx = element type, rdx = count; 0 if none
array_of:
    call    gguf_find_kv
    test    rax, rax
    jz      .none
    mov     rax, [rax + GK_VALUE]
    mov     ecx, [rax]
    mov     rdx, [rax + 4]
    lea     rsi, [rax + 12]
    ret
.none:
    xor     esi, esi
    ret
; load element i: rsi = data, ecx = type, r8 = i -> rax
elem:
    cmp     ecx, 10
    jae     .q
    mov     eax, [rsi + r8 * 4]
    ret
.q:
    mov     rax, [rsi + r8 * 8]
    ret

; ---- the rows of token index i in the stream (its two predecessors as context) into rows[]
token_rows:                             ; edi = stream index
    push    rbx
    sub     rsp, 16
    mov     ebx, edi
    lea     rcx, [tokens]
    mov     dword [rsp], -1
    mov     dword [rsp + 4], -1
    cmp     ebx, 2
    jb      .one
    mov     eax, [rcx + rbx * 4 - 8]
    mov     [rsp], eax
.one:
    test    ebx, ebx
    jz      .call
    mov     eax, [rcx + rbx * 4 - 4]
    mov     [rsp + 4], eax
.call:
    mov     edi, [rcx + rbx * 4]
    mov     rsi, rsp
    cmp     dword [ple + PLE_NGRAM], 3
    je      .go
    ; other n-gram sizes: only the newest predecessors are used (preds[n_gram - 1], oldest first)
    lea     rsi, [rsp + 4]
.go:
    lea     rdx, [ple]
    lea     rcx, [rows]
    call    gp10x_ple_rows
    add     rsp, 16
    pop     rbx
    ret

; touch the rows in rows[] (first and last byte of each); verify if asked
touch_rows:
    xor     ecx, ecx
.l:
    cmp     rcx, [n_heads]
    jae     .r
    mov     eax, [rows + rcx * 4]
    mov     r8, rax
    imul    rax, [row_bytes]
    add     rax, [tab_base]
    movzx   edx, byte [rax]
    add     [sink], rdx
    mov     rdx, [row_bytes]
    movzx   edx, byte [rax + rdx - 1]
    add     [sink], rdx
    cmp     qword [verify], 0
    je      .n
    inc     qword [checked]
    cmp     [rax], r8d
    je      .n
    cmp     qword [wrong], 0
    jne     .w
    mov     [first_bad], r8
.w:
    inc     qword [wrong]
.n:
    inc     rcx
    jmp     .l
.r:
    ret

; ask for the row pages of rows[] (MADV_WILLNEED)
advise_rows:
    push    rbx
    xor     ebx, ebx
.l:
    cmp     rbx, [n_heads]
    jae     .r
    mov     eax, [rows + rbx * 4]
    imul    rax, [row_bytes]
    add     rax, [tab_base]
    mov     rdi, rax
    and     rdi, -4096
    lea     rsi, [rax + 4095]
    add     rsi, [row_bytes]
    and     rsi, -4096
    sub     rsi, rdi
    mov     edx, MADV_WILLNEED
    mov     eax, 28
    syscall
    inc     rbx
    jmp     .l
.r:
    pop     rbx
    ret

; ---- Miner Llama's llama_prefetch over CHUNK tokens from stream index edi: page ranges, sorted, merged, one madvise each
advise_chunk:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    xor     r13d, r13d                  ; ranges collected
    xor     r14d, r14d                  ; token in the chunk
.tok:
    cmp     r14d, CHUNK
    jae     .sort
    lea     edi, [r12 + r14]
    call    token_rows
    xor     ebx, ebx
.row:
    cmp     rbx, [n_heads]
    jae     .tok_next
    mov     eax, [rows + rbx * 4]
    imul    rax, [row_bytes]
    add     rax, [tab_base]
    mov     rdx, rax
    and     rdx, -4096                  ; first page
    add     rax, [row_bytes]
    add     rax, 4095
    and     rax, -4096                  ; past the last page
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [ranges]
    mov     [r8 + rcx], rdx
    mov     [r8 + rcx + 8], rax
    inc     r13
    inc     rbx
    jmp     .row
.tok_next:
    inc     r14d
    jmp     .tok
.sort:                                  ; insertion sort by start
    lea     r8, [ranges]
    mov     ecx, 1
.si:
    cmp     rcx, r13
    jae     .merge
    mov     rax, rcx
    shl     rax, 4
    mov     r9, [r8 + rax]
    mov     r10, [r8 + rax + 8]
    mov     rdx, rcx
.sj:
    test    rdx, rdx
    jz      .sput
    mov     rax, rdx
    shl     rax, 4
    cmp     [r8 + rax - 16], r9
    jbe     .sput
    mov     r11, [r8 + rax - 16]
    mov     [r8 + rax], r11
    mov     r11, [r8 + rax - 8]
    mov     [r8 + rax + 8], r11
    dec     rdx
    jmp     .sj
.sput:
    mov     rax, rdx
    shl     rax, 4
    mov     [r8 + rax], r9
    mov     [r8 + rax + 8], r10
    inc     rcx
    jmp     .si
.merge:                                 ; begin/end as llama_prefetch keeps them; a gap starts a new range
    xor     r14d, r14d                  ; index
    xor     r9d, r9d                    ; begin
    xor     r10d, r10d                  ; end (0: none open)
.m:
    cmp     r14, r13
    jae     .last
    mov     rax, r14
    shl     rax, 4
    lea     r8, [ranges]
    mov     rdx, [r8 + rax]             ; first
    mov     rbx, [r8 + rax + 8]         ; last
    test    r10, r10
    jz      .open
    cmp     rdx, r10
    jbe     .extend
    mov     rdi, r9                     ; first > end: issue [begin, end)
    mov     rsi, r10
    sub     rsi, r9
    push    rdx
    push    rbx
    mov     edx, MADV_WILLNEED
    mov     eax, 28
    syscall
    pop     rbx
    pop     rdx
    xor     r10d, r10d
.open:
    mov     r9, rdx
.extend:
    cmp     rbx, r10
    cmova   r10, rbx
    inc     r14
    jmp     .m
.last:
    test    r10, r10
    jz      .done
    mov     rdi, r9
    mov     rsi, r10
    sub     rsi, r9
    mov     edx, MADV_WILLNEED
    mov     eax, 28
    syscall
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- statistics over times_ns[0 .. n_tok): sort, print mean, p50, p90, p99, max
report:                                 ; rdi = label
    push    rbx
    push    r12
    push    r13
    call    write_str
    mov     r12, [n_tok]
    ; insertion sort
    mov     ecx, 1
.s:
    cmp     rcx, r12
    jae     .sorted
    mov     rax, [times_ns + rcx * 8]
    mov     rdx, rcx
.in:
    test    rdx, rdx
    jz      .put
    cmp     [times_ns + rdx * 8 - 8], rax
    jbe     .put
    mov     r8, [times_ns + rdx * 8 - 8]
    mov     [times_ns + rdx * 8], r8
    dec     rdx
    jmp     .in
.put:
    mov     [times_ns + rdx * 8], rax
    inc     rcx
    jmp     .s
.sorted:
    xor     eax, eax
    xor     ecx, ecx
.sum:
    cmp     rcx, r12
    jae     .mean
    add     rax, [times_ns + rcx * 8]
    inc     rcx
    jmp     .sum
.mean:
    xor     edx, edx
    div     r12
    mov     rbx, rax
    lea     rdi, [s_mean]
    call    write_str
    mov     rdi, rbx
    call    print_u64
    lea     r13, [pcts]
.p:
    mov     rdi, [r13]
    test    rdi, rdi
    jz      .done
    call    write_str
    mov     rax, r12
    imul    rax, [r13 + 8]
    xor     edx, edx
    mov     ecx, 100
    div     rcx
    cmp     rax, r12
    jb      .ok
    lea     rax, [r12 - 1]
.ok:
    mov     rdi, [times_ns + rax * 8]
    call    print_u64
    add     r13, 16
    jmp     .p
.done:
    lea     rdi, [s_ns]
    call    write_str
    pop     r13
    pop     r12
    pop     rbx
    ret

section .data
align 8
pcts:       dq s_p50, 50, s_p90, 90, s_p99, 99, s_max, 100, 0, 0

section .text
parse_u64:                              ; rdi = string -> rax
    xor     eax, eax
.l:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .r
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .l
.r:
    ret

_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16
    cmp     r12, 2
    jb      .usage
    mov     qword [n_tok], 2000
    cmp     r12, 3
    jb      .args_done
    mov     rdi, [r13 + 16]
    call    parse_u64
    test    rax, rax
    jz      .args_v
    cmp     rax, MAX_TOK
    jbe     .ntok
    mov     eax, MAX_TOK
.ntok:
    mov     [n_tok], rax
.args_v:
    ; "verify" as the second or third argument
    mov     rbx, 2
.av:
    cmp     rbx, r12
    jae     .args_done
    mov     rdi, [r13 + rbx * 8]
    lea     rsi, [s_verify]
.cmp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .anext
    test    al, al
    jz      .is_v
    inc     rdi
    inc     rsi
    jmp     .cmp
.is_v:
    mov     qword [verify], 1
.anext:
    inc     rbx
    jmp     .av
.args_done:
    mov     rdi, [r13 + 8]
    call    gguf_open
    test    rax, rax
    jz      .opened
    mov     rbx, rax
    lea     rdi, [s_nomodel]
    call    write_str
    mov     rdi, rbx
    neg     rdi
    call    print_u64
    lea     rdi, [s_close]
    call    write_str
    mov     edi, 1
    jmp     .exit
.opened:
    lea     rdi, [t_name]
    call    gguf_find_tensor
    test    rax, rax
    jz      .notab
    mov     rbx, rax
    mov     rcx, [rbx + GT_NE + 8]      ; rows
    mov     [n_rows], rcx
    mov     rax, [rbx + GT_BYTES]
    xor     edx, edx
    div     rcx
    mov     [row_bytes], rax
    mov     eax, [rbx + GT_SHARD]
    lea     rcx, [g_gguf]
    mov     rax, [rcx + GM_BASE + rax * 8]
    add     rax, [rbx + GT_OFFSET]
    mov     [tab_base], rax
    ; the hash constants
    lea     rdi, [k_ngram]
    call    gguf_find_kv
    test    rax, rax
    jz      .notab
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [ple + PLE_NGRAM], eax
    lea     rdi, [k_per]
    call    gguf_find_kv
    test    rax, rax
    jz      .notab
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [ple + PLE_PER_GRAM], eax
    mov     ecx, [ple + PLE_NGRAM]
    dec     ecx
    imul    ecx, eax
    mov     [n_heads], rcx
    lea     rdi, [k_eos]
    call    gguf_find_kv
    test    rax, rax
    jz      .notab
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [ple + PLE_EOS], eax
    lea     rdi, [k_mult]
    call    array_of
    test    rsi, rsi
    jz      .notab
    xor     r8d, r8d
.mul:
    cmp     r8, rdx
    jae     .offs
    cmp     r8, 8
    jae     .offs
    call    elem
    mov     [ple + PLE_MULT + r8 * 8], rax
    inc     r8
    jmp     .mul
.offs:
    lea     rdi, [k_off]
    call    array_of
    test    rsi, rsi
    jz      .notab
    xor     r8d, r8d
.of:
    cmp     r8, rdx
    jae     .vocs
    cmp     r8, 64
    jae     .vocs
    call    elem
    mov     [ple + PLE_OFFSET + r8 * 4], eax
    inc     r8
    jmp     .of
.vocs:
    lea     rdi, [k_voc]
    call    array_of
    test    rsi, rsi
    jz      .notab
    xor     r8d, r8d
.vo:
    cmp     r8, rdx
    jae     .vocab
    cmp     r8, 64
    jae     .vocab
    call    elem
    mov     [ple + PLE_VOCAB + r8 * 4], eax
    inc     r8
    jmp     .vo
.vocab:
    ; tokens drawn from the vocabulary (its size from the tokenizer's list, else Flash-Next's 248,320)
    mov     r14d, 248320
    lea     rdi, [k_tokens]
    call    array_of
    test    rsi, rsi
    jz      .stream
    mov     r14, rdx
.stream:
    mov     rax, 0x9E3779B97F4A7C15
    mov     [rng], rax
    mov     rcx, [n_tok]
    imul    rcx, rcx, 4
    add     rcx, 2 * CHUNK
    xor     ebx, ebx
.tk:
    cmp     rbx, rcx
    jae     .random
    mov     rax, [rng]                  ; xorshift64
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     [rng], rax
    xor     edx, edx
    div     r14
    lea     rax, [tokens]
    mov     [rax + rbx * 4], edx
    inc     rbx
    jmp     .tk
.random:
    ; random-access advice on the table, as Miner Llama maps it (no read-ahead around a row)
    mov     rdi, [tab_base]
    and     rdi, -4096
    mov     rsi, [n_rows]
    imul    rsi, [row_bytes]
    add     rsi, [tab_base]
    sub     rsi, rdi
    add     rsi, 4095
    and     rsi, -4096
    mov     edx, MADV_RANDOM
    mov     eax, 28
    syscall
    ; the header line
    lea     rdi, [s_table]
    call    write_str
    mov     rdi, [n_rows]
    call    print_u64
    lea     rdi, [s_rows]
    call    write_str
    mov     rdi, [row_bytes]
    call    print_u64
    lea     rdi, [s_bytes]
    call    write_str
    mov     rdi, [n_heads]
    call    print_u64
    lea     rdi, [s_heads]
    call    write_str
    mov     rdi, [n_tok]
    call    print_u64
    lea     rdi, [s_tokens]
    call    write_str
    ; 0: rows only (tokens 0 .. n)
    xor     ebx, ebx
.m0:
    cmp     rbx, [n_tok]
    jae     .m0d
    call    now_ns
    mov     r15, rax
    mov     edi, ebx
    call    token_rows
    call    now_ns
    sub     rax, r15
    mov     [times_ns + rbx * 8], rax
    inc     rbx
    jmp     .m0
.m0d:
    lea     rdi, [s_m0]
    call    report
    ; 1: cold faults (tokens n .. 2n)
    xor     ebx, ebx
.m1:
    cmp     rbx, [n_tok]
    jae     .m1d
    call    now_ns
    mov     r15, rax
    mov     rdi, rbx
    add     rdi, [n_tok]
    call    token_rows
    call    touch_rows
    call    now_ns
    sub     rax, r15
    mov     [times_ns + rbx * 8], rax
    inc     rbx
    jmp     .m1
.m1d:
    lea     rdi, [s_m1]
    call    report
    ; 2: madvise ahead (tokens 2n .. 3n; the first AHEAD asked for before the clock starts)
    xor     ebx, ebx
.m2a:
    cmp     rbx, AHEAD
    jae     .m2s
    mov     rdi, [n_tok]
    lea     rdi, [rdi * 2 + rbx]
    call    token_rows
    call    advise_rows
    inc     rbx
    jmp     .m2a
.m2s:
    xor     ebx, ebx
.m2:
    cmp     rbx, [n_tok]
    jae     .m2d
    call    now_ns
    mov     r15, rax
    mov     rdi, [n_tok]
    lea     rdi, [rdi * 2 + rbx + AHEAD]
    call    token_rows
    call    advise_rows
    mov     rdi, [n_tok]
    lea     rdi, [rdi * 2 + rbx]
    call    token_rows
    call    touch_rows
    call    now_ns
    sub     rax, r15
    mov     [times_ns + rbx * 8], rax
    inc     rbx
    jmp     .m2
.m2d:
    lea     rdi, [s_m2]
    call    report
    ; 3: warm (the cold-fault tokens again)
    xor     ebx, ebx
.m3:
    cmp     rbx, [n_tok]
    jae     .m3d
    call    now_ns
    mov     r15, rax
    mov     rdi, rbx
    add     rdi, [n_tok]
    call    token_rows
    call    touch_rows
    call    now_ns
    sub     rax, r15
    mov     [times_ns + rbx * 8], rax
    inc     rbx
    jmp     .m3
.m3d:
    lea     rdi, [s_m3]
    call    report
    ; 4: Miner Llama's chunks (tokens 3n .. 4n; the first chunk asked for before the clock starts)
    mov     rdi, [n_tok]
    imul    rdi, rdi, 3
    call    advise_chunk
    xor     ebx, ebx
.m4:
    cmp     rbx, [n_tok]
    jae     .m4d
    call    now_ns
    mov     r15, rax
    test    bl, CHUNK - 1
    jnz     .m4r
    mov     rdi, [n_tok]
    imul    rdi, rdi, 3
    lea     rdi, [rdi + rbx + CHUNK]    ; at a chunk's start, the next chunk
    call    advise_chunk
.m4r:
    mov     rdi, [n_tok]
    imul    rdi, rdi, 3
    add     rdi, rbx
    call    token_rows
    call    touch_rows
    call    now_ns
    sub     rax, r15
    mov     [times_ns + rbx * 8], rax
    inc     rbx
    jmp     .m4
.m4d:
    lea     rdi, [s_m4]
    call    report
    cmp     qword [verify], 0
    je      .ok
    lea     rdi, [s_ver]
    call    write_str
    mov     rdi, [checked]
    sub     rdi, [wrong]
    call    print_u64
    lea     rdi, [s_of]
    call    write_str
    mov     rdi, [checked]
    call    print_u64
    cmp     qword [wrong], 0
    je      .vok
    lea     rdi, [s_bad]
    call    write_str
    mov     rdi, [first_bad]
    call    print_u64
    lea     rdi, [s_close]
    call    write_str
    mov     edi, 2
    jmp     .exit
.vok:
    lea     rdi, [s_nl]
    call    write_str
.ok:
    xor     edi, edi
    jmp     .exit
.notab:
    lea     rdi, [s_notab]
    call    write_str
    mov     edi, 1
    jmp     .exit
.usage:
    lea     rdi, [s_usage]
    call    write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall
