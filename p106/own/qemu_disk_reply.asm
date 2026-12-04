; ============================================================================
; qemu_disk_reply.asm - a stand-in for the reply test's table reads in QEMU (QUEUES LA91; p106/own/qemu_disk_test.sh):
; it reads the test disk's table file through own.bin's layer the way the reply test reads Flash-Next's (per token:
; pread of its row of token_embd from the first shard, then gp10x_ple_rows over the token and its two predecessors,
; then one pread per n-gram row), checks every row (test rows begin with their own number: row r = r as 8 bytes, then
; 82 bytes (k + i) & 0xff, k = (37 r + (r >> 8)) & 0xff) and times each token's reads; then rows at random, and rows
; after posix_fadvise(WILLNEED). Each token is followed by a pause (the cards' time for a pass), so rows asked for
; ahead can arrive. Prints its counts, then the reply test's summary lines (so own.bin's end screen shows PASS when
; every row was right) and exits 0, or 2 when a row was wrong.
;   qemu_disk_reply <plan>
; The plan (the test script writes it): 'LA91PLAN', u64 emb_off, emb_row, tab_off, tab_row, tab_n, u32 n_ctx, n_feed,
; n_random, pause_us (bit 31: a real table, Flash-Next's: rows are counted, not checked; own.bin checks them against
; the rows Linux read), the first shard's path [256], the table's path [256], gp10x_ple's record [592], u32 tokens
; (n_ctx of context, then n_feed fed).
; Build: nasm -f elf64 qemu_disk_reply.asm, nasm -f elf64 gp10x_ple.asm, ld -static -nostdlib (links at 0x400000)
; ============================================================================
bits 64
default rel

%define PL_EMB_OFF      8
%define PL_EMB_ROW      16
%define PL_TAB_OFF      24
%define PL_TAB_ROW      32
%define PL_TAB_N        40
%define PL_NCTX         48
%define PL_NFEED        52
%define PL_NRAND        56
%define PL_PAUSE        60
%define PL_EMB_PATH     64
%define PL_TAB_PATH     320
%define PL_PLE          576
%define PL_TOKENS       1168

extern gp10x_ple_rows

section .data
s_start:    db "disk stand-in: the table read through own.bin's disk code as the reply test reads it", 10, 0
s_tok1:     db "disk stand-in: ", 0
s_tok2:     db " tokens, ", 0
s_tok3:     db " n-gram rows read: ", 0
s_right:    db " right, ", 0
s_wrong:    db " wrong", 0
s_tok4:     db "; a token's rows took mean ", 0
s_us:       db " us", 0
s_min:      db " (min ", 0
s_max:      db ", max ", 0
s_close:    db ")", 10, 0
s_emb:      db "disk stand-in: token_embd rows read: ", 0
s_rnd1:     db "disk stand-in: random rows: ", 0
s_rnd2:     db " read, ", 0
s_rnd3:     db "; mean ", 0
s_rnd4:     db " a row", 10, 0
s_fad1:     db "disk stand-in: posix_fadvise(WILLNEED) of 64 KiB: ", 0
s_fad2:     db ", then 100 rows in it: ", 0
s_fad3:     db " right; they took ", 0
s_fad4:     db 10, 0
s_eof:      db "disk stand-in: a read across the file's end: ", 0
s_bytes:    db " bytes (", 0
s_eofok:    db " expected)", 10, 0
s_pass:     db "disk stand-in: PASS", 10, 0
s_fail:     db "disk stand-in: FAIL", 10, 0
s_noplan:   db "disk stand-in: no plan (usage: qemu_disk_reply <plan>)", 10, 0
s_noopen:   db "disk stand-in: a file did not open", 10, 0
s_nl:       db 10, 0
s_tok:      db "reply, the port's tokens:  760 1156 6587 264 2716 12654 709 421 11039 1330 4947 13 1061 369 4145 13 353 "
            db "3172 3300 264 61446 709 321 264 ", 10
            db "reply, Miner Llama's:      760 1156 6587 264 2716 12654 709 421 11039 1330 4947 13 1061 369 4145 13 353 "
            db "3172 3300 264 61446 709 321 264 ", 10
            db "reply: the first 24 tokens as Miner Llama's", 10, 0
s_tok_bad:  db "reply: the first 0 tokens as Miner Llama's (a table row was wrong)", 10, 0

section .bss
alignb 16
plan:       resb 65536
st:         resb 144
embbuf:     resb 8192
rowbuf:     resb 4096
rows:       resd 64
hist:       resd 8
ts:         resq 2
numb:       resb 32
fd1:        resq 1
fd3:        resq 1
good:       resq 1
bad:        resq 1
emb_ok:     resq 1
t_sum:      resq 1
t_min:      resq 1
t_max:      resq 1
rnd:        resq 1
nrows:      resd 1

section .text
global _start
_start:
    mov     rcx, [rsp]
    cmp     rcx, 2
    jb      .noplan
    mov     rdi, [rsp + 16]
    lea     rdi, [s_start]
    call    puts
    ; the plan
    mov     eax, 2
    mov     rdi, [rsp + 16]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .noplan
    mov     edi, eax
    xor     eax, eax
    lea     rsi, [plan]
    mov     edx, 65536
    syscall
    cmp     rax, PL_TOKENS
    jb      .noplan
    mov     rax, 'LA91PLAN'
    cmp     [plan], rax
    jne     .noplan
    mov     eax, [plan + PL_PLE]                ; rows a token: (n_gram - 1) * heads
    dec     eax
    imul    eax, [plan + PL_PLE + 4]
    mov     [nrows], eax
    ; the files
    mov     eax, 2
    lea     rdi, [plan + PL_EMB_PATH]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .noopen
    mov     [fd1], rax
    mov     eax, 2
    lea     rdi, [plan + PL_TAB_PATH]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .noopen
    mov     [fd3], rax
    ; the context
    mov     ecx, [plan + PL_NCTX]
    lea     rsi, [plan + PL_TOKENS]
    lea     rdi, [hist]
    rep     movsd
    mov     qword [t_min], -1
    ; ---- the tokens
    xor     r12d, r12d
.tok:
    cmp     r12d, [plan + PL_NFEED]
    jae     .tok_done
    mov     eax, [plan + PL_NCTX]
    add     eax, r12d
    lea     rcx, [plan + PL_TOKENS]
    mov     r13d, [rcx + rax * 4]               ; the token
    call    now_ns
    mov     r14, rax
    mov     eax, 17                             ; pread64(shard 1, its row of token_embd)
    mov     rdi, [fd1]
    lea     rsi, [embbuf]
    mov     rdx, [plan + PL_EMB_ROW]
    mov     r10, r13
    imul    r10, rdx
    add     r10, [plan + PL_EMB_OFF]
    syscall
    cmp     rax, [plan + PL_EMB_ROW]
    jne     .emb_n
    test    dword [plan + PL_PAUSE], 0x80000000
    jnz     .emb_ok
    cmp     [embbuf], r13                       ; the fake first shard's rows begin with their token
    jne     .emb_n
.emb_ok:
    inc     qword [emb_ok]
.emb_n:
    mov     edi, r13d
    lea     rsi, [hist]
    lea     rdx, [plan + PL_PLE]
    lea     rcx, [rows]
    call    gp10x_ple_rows
    xor     ebx, ebx
.row:
    cmp     ebx, [nrows]
    jae     .row_done
    lea     rax, [rows]
    mov     r15d, [rax + rbx * 4]
    mov     rdi, r15
    call    read_row
    inc     ebx
    jmp     .row
.row_done:
    call    now_ns
    mov     rcx, rax
    sub     rax, r14
    add     [t_sum], rax
    cmp     rax, [t_min]
    jae     .mn
    mov     [t_min], rax
.mn:
    cmp     rax, [t_max]
    jbe     .mx
    mov     [t_max], rax
.mx:
    ; the history: the token joins it
    mov     ecx, [plan + PL_NCTX]
    xor     edx, edx
.sh:
    lea     eax, [rdx + 1]
    cmp     eax, ecx
    jae     .sh_last
    lea     rsi, [hist]
    mov     eax, [rsi + rax * 4]
    mov     [rsi + rdx * 4], eax
    inc     edx
    jmp     .sh
.sh_last:
    lea     rsi, [hist]
    mov     [rsi + rdx * 4], r13d
    ; the cards' time for a pass
    call    now_ns
    mov     r14, rax
    mov     eax, [plan + PL_PAUSE]
    and     eax, 0x7fffffff
    imul    rax, rax, 1000
    add     r14, rax
.pause:
    call    now_ns
    cmp     rax, r14
    jb      .pause
    inc     r12d
    jmp     .tok
.tok_done:
    lea     rdi, [s_tok1]
    call    puts
    mov     edi, [plan + PL_NFEED]
    call    putu
    lea     rdi, [s_tok2]
    call    puts
    mov     rdi, [good]
    add     rdi, [bad]
    call    putu
    lea     rdi, [s_tok3]
    call    puts
    mov     rdi, [good]
    call    putu
    lea     rdi, [s_right]
    call    puts
    mov     rdi, [bad]
    call    putu
    lea     rdi, [s_wrong]
    call    puts
    lea     rdi, [s_tok4]
    call    puts
    mov     rax, [t_sum]
    xor     edx, edx
    mov     ecx, [plan + PL_NFEED]
    test    ecx, ecx
    jz      .nz
    div     rcx
.nz:
    mov     rdi, rax
    call    put_us
    lea     rdi, [s_min]
    call    puts
    mov     rdi, [t_min]
    call    put_us
    lea     rdi, [s_max]
    call    puts
    mov     rdi, [t_max]
    call    put_us
    lea     rdi, [s_close]
    call    puts
    lea     rdi, [s_emb]
    call    puts
    mov     rdi, [emb_ok]
    call    putu
    lea     rdi, [s_nl]
    call    puts
    ; ---- rows at random
    mov     r13, [good]
    mov     r14, [bad]
    mov     rax, 0x9e3779b97f4a7c15
    mov     [rnd], rax
    call    now_ns
    mov     r15, rax
    xor     r12d, r12d
.rnd:
    cmp     r12d, [plan + PL_NRAND]
    jae     .rnd_done
    mov     rax, [rnd]                          ; xorshift64
    mov     rcx, rax
    shl     rcx, 13
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 7
    xor     rax, rcx
    mov     rcx, rax
    shl     rcx, 17
    xor     rax, rcx
    mov     [rnd], rax
    xor     edx, edx
    div     qword [plan + PL_TAB_N]
    mov     rdi, rdx
    call    read_row
    inc     r12d
    jmp     .rnd
.rnd_done:
    call    now_ns
    sub     rax, r15
    mov     r15, rax
    lea     rdi, [s_rnd1]
    call    puts
    mov     edi, [plan + PL_NRAND]
    call    putu
    lea     rdi, [s_rnd2]
    call    puts
    mov     rdi, [good]
    sub     rdi, r13
    call    putu
    lea     rdi, [s_right]
    call    puts
    mov     rdi, [bad]
    sub     rdi, r14
    call    putu
    lea     rdi, [s_wrong]
    call    puts
    lea     rdi, [s_rnd3]
    call    puts
    mov     rax, r15
    xor     edx, edx
    mov     ecx, [plan + PL_NRAND]
    test    ecx, ecx
    jz      .nz2
    div     rcx
.nz2:
    mov     rdi, rax
    call    put_us
    lea     rdi, [s_rnd4]
    call    puts
    ; ---- posix_fadvise(WILLNEED) of 64 KiB, then 100 rows inside it
    mov     r13, [good]
    mov     rbx, [plan + PL_TAB_N]
    shr     rbx, 1                              ; the middle row
    mov     eax, 221
    mov     rdi, [fd3]
    mov     rsi, rbx
    imul    rsi, [plan + PL_TAB_ROW]
    add     rsi, [plan + PL_TAB_OFF]
    mov     edx, 65536
    mov     r10d, 3
    syscall
    mov     r12, rax
    lea     rdi, [s_fad1]
    call    puts
    mov     rdi, r12
    call    putu
    lea     rdi, [s_fad2]
    call    puts
    call    now_ns
    mov     r15, rax
    xor     r12d, r12d
.fad:
    cmp     r12d, 100
    jae     .fad_done
    lea     rdi, [rbx + r12]
    call    read_row
    inc     r12d
    jmp     .fad
.fad_done:
    call    now_ns
    sub     rax, r15
    mov     r15, rax
    mov     rdi, [good]
    sub     rdi, r13
    call    putu
    lea     rdi, [s_fad3]
    call    puts
    mov     rdi, r15
    call    put_us
    lea     rdi, [s_fad4]
    call    puts
    ; ---- a read across the file's end: what is left of the file
    mov     eax, 5
    mov     rdi, [fd3]
    lea     rsi, [st]
    syscall
    mov     r12, [st + 48]                      ; its size
    mov     eax, 17
    mov     rdi, [fd3]
    lea     rsi, [rowbuf]
    mov     edx, 100
    lea     r10, [r12 - 40]
    syscall
    mov     r13, rax
    lea     rdi, [s_eof]
    call    puts
    mov     rdi, r13
    call    putu
    lea     rdi, [s_bytes]
    call    puts
    mov     edi, 40
    call    putu
    lea     rdi, [s_eofok]
    call    puts
    cmp     r13, 40
    je      .eof_ok
    test    dword [plan + PL_PAUSE], 0x80000000 ; (a real table's end is not a row's)
    jnz     .eof_ok
    inc     qword [bad]
.eof_ok:
    ; ---- the verdict
    cmp     qword [bad], 0
    jne     .fail
    mov     rax, [emb_ok]
    cmp     eax, [plan + PL_NFEED]
    jne     .fail
    lea     rdi, [s_pass]
    call    puts
    lea     rdi, [s_tok]
    call    puts
    xor     edi, edi
    jmp     .exit
.fail:
    lea     rdi, [s_fail]
    call    puts
    lea     rdi, [s_tok_bad]
    call    puts
    mov     edi, 2
    jmp     .exit
.noopen:
    lea     rdi, [s_noopen]
    call    puts
    mov     edi, 2
    jmp     .exit
.noplan:
    lea     rdi, [s_noplan]
    call    puts
    mov     edi, 2
.exit:
    mov     eax, 60
    syscall

; read_row(rdi = row): pread of the row, its bytes checked; good or bad counted
read_row:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     eax, 17
    mov     rdi, [fd3]
    lea     rsi, [rowbuf]
    mov     rdx, [plan + PL_TAB_ROW]
    mov     r10, r12
    imul    r10, rdx
    add     r10, [plan + PL_TAB_OFF]
    syscall
    cmp     rax, [plan + PL_TAB_ROW]
    jne     .bad
    test    dword [plan + PL_PAUSE], 0x80000000 ; a real table: read, not checked here
    jnz     .good
    cmp     [rowbuf], r12
    jne     .bad
    mov     rax, r12                            ; k = (37 r + (r >> 8)) & 0xff
    imul    rax, rax, 37
    mov     rcx, r12
    shr     rcx, 8
    add     rax, rcx
    xor     ecx, ecx
.b:
    mov     rdx, [plan + PL_TAB_ROW]
    sub     rdx, 8
    cmp     rcx, rdx
    jae     .good
    lea     edx, [eax + ecx]
    cmp     [rowbuf + 8 + rcx], dl
    jne     .bad
    inc     ecx
    jmp     .b
.good:
    inc     qword [good]
    jmp     .r
.bad:
    inc     qword [bad]
.r:
    pop     r12
    pop     rbx
    ret

now_ns:                                         ; -> rax: CLOCK_MONOTONIC in ns
    push    rcx
    push    rdi
    push    rsi
    push    r11
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [ts]
    syscall
    mov     rax, [ts]
    imul    rax, rax, 1000000000
    add     rax, [ts + 8]
    pop     r11
    pop     rsi
    pop     rdi
    pop     rcx
    ret

put_us:                                         ; rdi = ns: microseconds, one decimal
    mov     rax, rdi
    xor     edx, edx
    mov     ecx, 100
    div     rcx                                 ; tenths of a microsecond
    xor     edx, edx
    mov     ecx, 10
    div     rcx
    push    rdx
    mov     rdi, rax
    call    putu
    lea     rdi, [numb]
    mov     byte [rdi], '.'
    pop     rax
    add     al, '0'
    mov     [rdi + 1], al
    mov     byte [rdi + 2], 0
    call    puts
    lea     rdi, [s_us]
    jmp     puts

puts:                                           ; rdi = text
    xor     edx, edx
.l:
    cmp     byte [rdi + rdx], 0
    je      .w
    inc     edx
    jmp     .l
.w:
    mov     rsi, rdi
    mov     eax, 1
    mov     edi, 1
    syscall
    ret

putu:                                           ; rdi = value
    lea     rsi, [numb + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    jmp     puts
section .note.GNU-stack noalloc noexec nowrite progbits
