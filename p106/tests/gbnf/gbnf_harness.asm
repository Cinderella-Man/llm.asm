; ============================================================================
; gbnf_harness.asm - gp10x_gbnf.asm's parser on GBNF files, printed as gbnf_oracle.cpp prints the fork's parser:
; per file "ok <n rules> root <id>" and "<id>: type:value ..." per rule, or "error" ("capacity" when a table of this
; harness is full, which the fork would not refuse).
;   gbnf_harness [--init | --stacks] <file>...   (--init: after gbnf_init, the start-up; --stacks: and the first
;   stacks, one line each: "s rule:offset ...", bottom first; --accept: the file is a grammar, a line "%%%%" and a
;   text in pieces cut at byte 1; the stacks after taking them one after another; --tokens: the same, with lines
;   "<token id> <its text in hex>" after the "%%%%" line, each token taken in turn; --partial: after the start-up,
;   for every character element that starts a class, one digit per split state of a fixed list: could it match;
;   --mask <pieces.bin>: a grammar, "%%%%", token ids one a line; per step the full-row mask ("m <step> <refused>
;   <fnv1a of the refused ids>"), then the token taken, or "stop <step>" if refused; pieces.bin as mask_oracle --dump ("ok <stacks> partial <value> <n_remain>" and the stack lines), or "reject")
; ============================================================================
bits 64
default rel

extern gbnf_parse, gbnf_init, gbnf_stacks, gbnf_accept_str, gbnf_accept_token, gbnf_match_partial, gbnf_mask

%define CAP_ELEMS   (4 << 20)
%define CAP_RULES   (1 << 20)
%define CAP_SYMS    (1 << 20)
%define CAP_NAMES   (16 << 20)
%define CAP_SCRATCH (1 << 20)
%define CAP_TMP     (1 << 20)
%define CAP_TEXT    (4 << 20)
%define CAP_SPOOL   (4 << 20)
%define CAP_SDESC   (1 << 20)

section .rodata
s_ok:       db "ok ", 0
s_root:     db " root ", 0
s_error:    db "error", 10, 0
s_cap:      db "capacity", 10, 0
s_partial:  db " partial ", 0
s_okp:      db "ok", 10, 0
s_stop:     db "stop ", 0
s_throw:    db "throw ", 0
; split states (value, n_remain): invalid, overlong, the starts and middles of real 2-, 3- and 4-byte characters
%define NSTATES 20
align 4
states:     dd 0, -1, 0, 1, 1, 1, 2, 1, 3, 1, 0x1f, 1, 0x138, 1, 0x7d8, 1, 0, 2, 1, 2
            dd 4, 2, 0xd, 2, 0xf, 2, 0x1f, 2, 0, 3, 1, 3, 4, 3, 7, 3, 0x1e, 2, 0x3c, 1
s_reject:   db "reject", 10, 0

section .bss
alignb 16
g:          resb 384
elems:      resq CAP_ELEMS
rules:      resq CAP_RULES
syms:       resb 16 * CAP_SYMS
names:      resb CAP_NAMES
scratch:    resq CAP_SCRATCH
tmp:        resq CAP_TMP
spool:      resq CAP_SPOOL
todo:       resq CAP_SDESC
seen:       resq CAP_SDESC
stacks:     resq CAP_SDESC
old:        resq CAP_SDESC
cur:        resq CAP_SDESC
nxt:        resq CAP_SDESC
opq:        resq CAP_SDESC
piece:      resb 65536
%define CAP_VOCAB   (1 << 18)
%define CAP_VTEXT   (8 << 20)
%define CAP_MA      (8 << 20)
%define CAP_MCP     (4 << 20)
vt:         resq 4                              ; n, offsets, flags, text
voffs:      resd CAP_VOCAB + 1
vflags:     resb CAP_VOCAB
vtext:      resb CAP_VTEXT
refused:    resb CAP_VOCAB
ma:         resd CAP_MA
md:         resq CAP_SDESC
ml:         resb 64 * 4096
mc:         resb 16 * CAP_VOCAB
mcp:        resd CAP_MCP
toks:       resd 65536
ntoks:      resq 1
mstep:      resq 1
input:      resq 1
text:       resb CAP_TEXT + 1
obuf:       resb 65536
olen:       resq 1
rootid:     resd 1
tokid:      resd 1
pstate:     resq 1
doinit:     resb 1

section .text
global _start

; rdi = pieces.bin (u32 n; per token u8 end-of-generation, u32 length, the bytes) -> vt, voffs, vflags, vtext; eax = 0
load_pieces:
    push    rbx
    mov     eax, 2
    xor     esi, esi
    syscall
    test    eax, eax
    js      .bad
    mov     ebx, eax
    lea     r8, [vtext]                         ; read the whole file into vtext's far end first
    mov     r9, CAP_VTEXT / 2
    lea     r10, [r8 + r9]                      ; (the file there, the pieces packed from the start)
    xor     r11d, r11d
.rd:
    xor     eax, eax
    mov     edi, ebx
    lea     rsi, [r10 + r11]
    mov     rdx, r9
    sub     rdx, r11
    jz      .bad
    syscall
    test    rax, rax
    jl      .bad
    jz      .rdd
    add     r11, rax
    jmp     .rd
.rdd:
    mov     eax, 3
    mov     edi, ebx
    syscall
    mov     ecx, [r10]                          ; n
    cmp     ecx, CAP_VOCAB
    ja      .bad
    mov     [vt], rcx
    lea     rax, [voffs]
    mov     [vt + 8], rax
    lea     rax, [vflags]
    mov     [vt + 16], rax
    lea     rax, [vtext]
    mov     [vt + 24], rax
    lea     rsi, [r10 + 4]
    xor     edx, edx                            ; token
    xor     edi, edi                            ; text written
.p:
    cmp     edx, ecx
    jae     .pd
    lea     rax, [voffs]
    mov     [rax + rdx * 4], edi
    movzx   eax, byte [rsi]
    lea     r8, [vflags]
    mov     [r8 + rdx], al
    mov     r9d, [rsi + 1]
    add     rsi, 5
    lea     r8, [vtext]
.pc:
    test    r9d, r9d
    jz      .pn
    mov     al, [rsi]
    mov     [r8 + rdi], al
    inc     rsi
    inc     edi
    dec     r9d
    jmp     .pc
.pn:
    inc     edx
    jmp     .p
.pd:
    lea     rax, [voffs]
    mov     [rax + rdx * 4], edi
    xor     eax, eax
    pop     rbx
    ret
.bad:
    mov     eax, 1
    pop     rbx
    ret

; al = a hex digit -> eax = its value
hexval:
    movzx   eax, al
    cmp     eax, '9'
    jbe     .d
    or      eax, 0x20
    sub     eax, 'a' - 10
    ret
.d:
    sub     eax, '0'
    ret

flush:
    mov     rdx, [olen]
    test    rdx, rdx
    jz      .r
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [obuf]
    syscall
    mov     qword [olen], 0
.r:
    ret

; al -> one byte out
out_ch:
    mov     rcx, [olen]
    lea     rdx, [obuf]
    mov     [rdx + rcx], al
    inc     rcx
    mov     [olen], rcx
    cmp     rcx, 65000
    jb      .r
    push    rax
    call    flush
    pop     rax
.r:
    ret

; rdi -> a NUL-terminated string out
out_str:
    mov     al, [rdi]
    test    al, al
    jz      .r
    push    rdi
    call    out_ch
    pop     rdi
    inc     rdi
    jmp     out_str
.r:
    ret

; rax -> its decimal digits out
out_u64:
    sub     rsp, 32
    lea     r8, [rsp + 32]
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .d
.o:
    lea     rax, [rsp + 32]
    cmp     r8, rax
    jae     .e
    mov     al, [r8]
    push    r8
    call    out_ch
    pop     r8
    inc     r8
    jmp     .o
.e:
    add     rsp, 32
    ret

_start:
    lea     rbx, [g]
    lea     rax, [elems]
    mov     [rbx + 0], rax
    mov     qword [rbx + 8], CAP_ELEMS
    lea     rax, [rules]
    mov     [rbx + 24], rax
    mov     qword [rbx + 32], CAP_RULES
    lea     rax, [syms]
    mov     [rbx + 48], rax
    mov     qword [rbx + 56], CAP_SYMS
    lea     rax, [names]
    mov     [rbx + 72], rax
    mov     qword [rbx + 80], CAP_NAMES
    lea     rax, [scratch]
    mov     [rbx + 96], rax
    mov     qword [rbx + 104], CAP_SCRATCH
    lea     rax, [tmp]
    mov     [rbx + 112], rax
    mov     qword [rbx + 120], CAP_TMP
    lea     rax, [spool]
    mov     [rbx + 144], rax
    mov     qword [rbx + 152], CAP_SPOOL
    lea     rax, [todo]
    mov     [rbx + 168], rax
    mov     qword [rbx + 176], CAP_SDESC
    lea     rax, [seen]
    mov     [rbx + 184], rax
    mov     qword [rbx + 192], CAP_SDESC
    lea     rax, [stacks]
    mov     [rbx + 200], rax
    mov     qword [rbx + 208], CAP_SDESC
    lea     rax, [old]
    mov     [rbx + 224], rax
    mov     qword [rbx + 232], CAP_SDESC
    lea     rax, [cur]
    mov     [rbx + 248], rax
    mov     qword [rbx + 256], CAP_SDESC
    lea     rax, [nxt]
    mov     [rbx + 264], rax
    mov     qword [rbx + 272], CAP_SDESC
    lea     rax, [opq]
    mov     [rbx + 280], rax
    mov     qword [rbx + 288], CAP_SDESC
    lea     rax, [ma]
    mov     [rbx + 304], rax
    mov     qword [rbx + 312], CAP_MA
    lea     rax, [md]
    mov     [rbx + 320], rax
    mov     qword [rbx + 328], CAP_SDESC
    lea     rax, [ml]
    mov     [rbx + 336], rax
    mov     qword [rbx + 344], 4096
    lea     rax, [mc]
    mov     [rbx + 352], rax
    mov     qword [rbx + 360], CAP_VOCAB
    lea     rax, [mcp]
    mov     [rbx + 368], rax
    mov     qword [rbx + 376], CAP_MCP
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    and     rsp, -16
    mov     r14d, 1
    mov     byte [doinit], 0
    cmp     r12, 2
    jb      .file
    mov     rax, [r13 + 8]
    cmp     dword [rax], '--in'
    jne     .st
    cmp     word [rax + 4], 'it'
    jne     .st
    mov     byte [doinit], 1
    inc     r14
    jmp     .file
.st:
    cmp     dword [rax], '--st'
    jne     .ac
    mov     byte [doinit], 2
    inc     r14
    jmp     .file
.ac:
    cmp     dword [rax], '--ac'
    jne     .tk
    mov     byte [doinit], 3
    inc     r14
    jmp     .file
.tk:
    cmp     dword [rax], '--to'
    jne     .pa
    mov     byte [doinit], 4
    inc     r14
    jmp     .file
.pa:
    cmp     dword [rax], '--pa'
    jne     .mk
    mov     byte [doinit], 5
    inc     r14
    jmp     .file
.mk:
    cmp     dword [rax], '--ma'
    jne     .file
    mov     byte [doinit], 6
    inc     r14
    mov     rdi, [r13 + r14 * 8]                ; the pieces file
    inc     r14
    call    load_pieces
    test    eax, eax
    jnz     .end
.file:
    cmp     r14, r12
    jae     .end
    mov     eax, 2                              ; open(path, O_RDONLY)
    mov     rdi, [r13 + r14 * 8]
    xor     esi, esi
    syscall
    test    eax, eax
    js      .bad
    mov     ebp, eax
    xor     r15d, r15d
.rd:
    xor     eax, eax
    mov     edi, ebp
    lea     rsi, [text]
    add     rsi, r15
    mov     edx, CAP_TEXT
    sub     rdx, r15
    jz      .rdd
    syscall
    test    rax, rax
    jle     .rdd
    add     r15, rax
    jmp     .rd
.rdd:
    lea     rax, [text]
    mov     byte [rax + r15], 0
    mov     eax, 3
    mov     edi, ebp
    syscall
    lea     rax, [text]                         ; --accept: the text after "\n%%%%\n"
    lea     rdx, [rax + r15]
    mov     [input], rdx                        ; (none: the empty string at the end)
    cmp     byte [doinit], 3
    jb      .split_done
    cmp     byte [doinit], 5
    je      .split_done
.split:
    cmp     rax, rdx
    jae     .split_done
    cmp     byte [rax], 10
    jne     .split_n
    cmp     dword [rax + 1], '%%%%'
    jne     .split_n
    cmp     byte [rax + 5], 10
    jne     .split_n
    mov     byte [rax], 0
    add     rax, 6
    mov     [input], rax
    jmp     .split_done
.split_n:
    inc     rax
    jmp     .split
.split_done:
    lea     rdi, [text]
    lea     rsi, [g]
    call    gbnf_parse
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    cmp     qword [g + 40], 0
    je      .err
    cmp     byte [doinit], 0
    je      .print
    mov     eax, [g + 128]
    mov     [rootid], eax
    lea     rdi, [g]
    call    gbnf_init
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    mov     eax, [rootid]
    mov     [g + 128], eax
    cmp     byte [doinit], 6
    je      .masks
    cmp     byte [doinit], 5
    je      .partial
    cmp     byte [doinit], 2
    jb      .print
    lea     rdi, [g]
    call    gbnf_stacks
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    cmp     byte [doinit], 4
    je      .tokens
    cmp     byte [doinit], 3
    jne     .print
.piece:                                         ; pieces cut at byte 1, one after another
    mov     rax, [input]
.pc:
    cmp     byte [rax], 0
    je      .plast
    cmp     byte [rax], 1
    je      .pcut
    inc     rax
    jmp     .pc
.pcut:
    mov     byte [rax], 0
    inc     rax
    push    rax
    lea     rdi, [g]
    mov     rsi, [input]
    mov     [input], rax
    call    gbnf_accept_str
    pop     rdx
    cmp     eax, 2
    je      .cap
    cmp     eax, 7
    je      .rej
    test    eax, eax
    jnz     .err
    jmp     .piece
.plast:
    lea     rdi, [g]
    mov     rsi, [input]
    call    gbnf_accept_str
    cmp     eax, 2
    je      .cap
    cmp     eax, 7
    je      .rej
    test    eax, eax
    jnz     .err
.accepted:
    lea     rdi, [s_ok]                         ; ok <stacks> partial <value> <n_remain>
    call    out_str
    mov     rax, [g + 216]
    call    out_u64
    lea     rdi, [s_partial]
    call    out_str
    mov     eax, [g + 240]
    call    out_u64
    mov     al, ' '
    call    out_ch
    mov     eax, [g + 244]
    test    eax, eax
    jns     .pr
    mov     al, '-'
    call    out_ch
    mov     eax, [g + 244]
    neg     eax
.pr:
    call    out_u64
    mov     al, 10
    call    out_ch
    jmp     .stk
.tokens:                                        ; lines: <id> <hex>
    mov     rsi, [input]
.tline:
    cmp     byte [rsi], 0
    je      .accepted
    xor     eax, eax                            ; the id
.tid:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .tide
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    jmp     .tid
.tide:
    mov     [tokid], eax
    cmp     byte [rsi], ' '
    jne     .thex
    inc     rsi
.thex:                                          ; the text, two hex digits a byte, up to the newline
    lea     rdi, [piece]
.th:
    movzx   eax, byte [rsi]
    cmp     al, 10
    je      .thd
    test    al, al
    jz      .thd
    call    hexval
    mov     edx, eax
    shl     edx, 4
    movzx   eax, byte [rsi + 1]
    call    hexval
    or      eax, edx
    mov     [rdi], al
    inc     rdi
    add     rsi, 2
    jmp     .th
.thd:
    mov     byte [rdi], 0
    cmp     byte [rsi], 10
    jne     .tcall
    inc     rsi
.tcall:
    push    rsi
    push    rsi
    lea     rdi, [g]
    mov     esi, [tokid]
    lea     rdx, [piece]
    call    gbnf_accept_token
    pop     rsi
    pop     rsi
    cmp     eax, 2
    je      .cap
    cmp     eax, 7
    je      .rej
    test    eax, eax
    jnz     .err
    jmp     .tline
.masks:                                         ; "ok", then per step the mask and the token
    lea     rdi, [g]
    call    gbnf_stacks
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    mov     rsi, [input]                        ; the token ids
    xor     ecx, ecx
.mt:
    cmp     byte [rsi], 0
    je      .mtd
    mov     r8, rsi
    xor     eax, eax
.mtn:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .mte
    imul    eax, eax, 10
    add     eax, edx
    inc     rsi
    jmp     .mtn
.mte:
    cmp     rsi, r8
    jne     .mtk
    inc     rsi                                 ; not a digit: skipped
    jmp     .mt
.mtk:
    lea     rdx, [toks]
    mov     [rdx + rcx * 4], eax
    inc     ecx
.mts:
    cmp     byte [rsi], 10
    jne     .mt
    inc     rsi
    jmp     .mt
.mtd:
    mov     [ntoks], rcx
    lea     rdi, [s_okp]
    call    out_str
    mov     qword [mstep], 0
.ms:
    lea     rdi, [g]
    lea     rsi, [vt]
    lea     rdx, [refused]
    call    gbnf_mask
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .err
    mov     al, 'm'                             ; m <step> <refused> <hash>
    call    out_ch
    mov     al, ' '
    call    out_ch
    mov     rax, [mstep]
    call    out_u64
    mov     al, ' '
    call    out_ch
    xor     ecx, ecx                            ; count and FNV-1a over the refused ids' bytes
    xor     ebp, ebp
    mov     r15d, 2166136261
    lea     rsi, [refused]
.mh:
    cmp     rcx, [vt]
    jae     .mhd
    cmp     byte [rsi + rcx], 0
    je      .mhn
    inc     ebp
    mov     eax, ecx
    mov     edx, 4
.mhb:
    movzx   r8d, al
    xor     r15d, r8d
    imul    r15d, r15d, 16777619
    shr     eax, 8
    dec     edx
    jnz     .mhb
.mhn:
    inc     rcx
    jmp     .mh
.mhd:
    mov     eax, ebp
    call    out_u64
    mov     al, ' '
    call    out_ch
    mov     eax, r15d
    call    out_u64
    mov     al, 10
    call    out_ch
    mov     rax, [mstep]
    cmp     rax, [ntoks]
    jae     .next
    lea     rdx, [toks]
    mov     ebx, [rdx + rax * 4]                ; the step's token
    lea     rdx, [refused]
    cmp     byte [rdx + rbx], 0
    jne     .mstop
    lea     rdx, [vflags]
    test    byte [rdx + rbx], 1
    jnz     .next                               ; an end of generation ends it
    lea     rdx, [voffs]                        ; its text, NUL-terminated
    mov     esi, [rdx + rbx * 4]
    mov     ecx, [rdx + rbx * 4 + 4]
    sub     ecx, esi
    lea     rax, [vtext]
    add     rsi, rax
    lea     rdi, [piece]
    rep     movsb
    mov     byte [rdi], 0
    lea     rdi, [g]
    mov     esi, ebx
    lea     rdx, [piece]
    call    gbnf_accept_token
    cmp     eax, 2
    je      .cap
    test    eax, eax
    jnz     .mthrow
    inc     qword [mstep]
    jmp     .ms
.mstop:
    lea     rdi, [s_stop]
    call    out_str
    mov     rax, [mstep]
    call    out_u64
    mov     al, 10
    call    out_ch
    jmp     .next
.mthrow:
    lea     rdi, [s_throw]
    call    out_str
    mov     rax, [mstep]
    call    out_u64
    mov     al, 10
    call    out_ch
    jmp     .next
.partial:                                       ; "ok", then per class start "p <rule>:<offset> <digits>"
    lea     rdi, [s_okp]
    call    out_str
    xor     ebx, ebx                            ; rule
.pr_r:
    cmp     rbx, [g + 40]
    jae     .next
    mov     rdx, [g + 24]
    mov     r15d, [rdx + rbx * 8 + 4]           ; count
    xor     ebp, ebp                            ; offset
.pr_e:
    cmp     ebp, r15d
    jae     .pr_rn
    mov     rdx, [g + 24]
    mov     eax, [rdx + rbx * 8]
    add     eax, ebp
    mov     rdx, [g + 0]
    mov     eax, [rdx + rax * 8]                ; type
    cmp     eax, 3
    je      .pr_go
    cmp     eax, 4
    je      .pr_go
    cmp     eax, 7
    jne     .pr_en
.pr_go:
    mov     al, 'p'
    call    out_ch
    mov     al, ' '
    call    out_ch
    mov     rax, rbx
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     eax, ebp
    call    out_u64
    mov     al, ' '
    call    out_ch
    mov     qword [pstate], 0                   ; state (r12 holds the argument count)
.pr_s:
    mov     rax, [pstate]
    cmp     eax, NSTATES
    jae     .pr_sd
    lea     rcx, [states]
    mov     edx, [rcx + rax * 8]
    mov     ecx, [rcx + rax * 8 + 4]
    mov     rsi, rbp
    shl     rsi, 32
    or      rsi, rbx
    lea     rdi, [g]
    call    gbnf_match_partial
    add     al, '0'
    call    out_ch
    inc     qword [pstate]
    jmp     .pr_s
.pr_sd:
    mov     al, 10
    call    out_ch
.pr_en:
    inc     ebp
    jmp     .pr_e
.pr_rn:
    inc     rbx
    jmp     .pr_r
.rej:
    lea     rdi, [s_reject]
    call    out_str
    jmp     .next
.print:
    lea     rdi, [s_ok]
    call    out_str
    mov     rax, [g + 40]
    call    out_u64
    lea     rdi, [s_root]
    call    out_str
    mov     eax, [g + 128]
    cmp     eax, -1
    jne     .rootn
    mov     al, '-'
    call    out_ch
    mov     eax, 1
.rootn:
    call    out_u64
    mov     al, 10
    call    out_ch
    xor     ebx, ebx                            ; rule
.rule:
    cmp     rbx, [g + 40]
    jae     .stk
    mov     rax, rbx
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     rdx, [g + 24]
    mov     eax, [rdx + rbx * 8]
    mov     ecx, [rdx + rbx * 8 + 4]
    mov     rdx, [g + 0]
    lea     rbp, [rdx + rax * 8]
    mov     r15d, ecx
.el:
    test    r15d, r15d
    jz      .eol
    mov     al, ' '
    call    out_ch
    mov     eax, [rbp]
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     eax, [rbp + 4]
    call    out_u64
    add     rbp, 8
    dec     r15d
    jmp     .el
.eol:
    mov     al, 10
    call    out_ch
    inc     rbx
    jmp     .rule
.stk:                                           ; the stacks, one line each
    cmp     byte [doinit], 2
    jb      .next2
    xor     ebx, ebx
.sl:
    cmp     rbx, [g + 216]
    jae     .next2
    mov     al, 's'
    call    out_ch
    mov     rdx, [g + 200]
    mov     eax, [rdx + rbx * 8]
    mov     r15d, [rdx + rbx * 8 + 4]
    mov     rdx, [g + 144]
    lea     rbp, [rdx + rax * 8]
.se:
    test    r15d, r15d
    jz      .sen
    mov     al, ' '
    call    out_ch
    mov     eax, [rbp]
    call    out_u64
    mov     al, ':'
    call    out_ch
    mov     eax, [rbp + 4]
    call    out_u64
    add     rbp, 8
    dec     r15d
    jmp     .se
.sen:
    mov     al, 10
    call    out_ch
    inc     rbx
    jmp     .sl
.next2:
    jmp     .next
.cap:
    lea     rdi, [s_cap]
    call    out_str
    jmp     .next
.bad:
.err:
%ifdef DEBUG
    push    rax
    mov     al, '#'
    call    out_ch
    pop     rax
    call    out_u64
    mov     al, '@'
    call    out_ch
    mov     rax, [g + 136]
    lea     rdx, [text]
    sub     rax, rdx
    call    out_u64
%endif
    lea     rdi, [s_error]
    call    out_str
.next:
    inc     r14
    jmp     .file
.end:
    call    flush
    mov     eax, 60
    xor     edi, edi
    syscall
