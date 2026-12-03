; ============================================================================
; gp10x_gbnf.asm - GBNF grammars (llama.cpp's format) parsed into llama-grammar's rules, as Miner Llama's parser does
; it (src/llama-grammar.cpp, llama_grammar_parser::parse, at the v5 build's commit): the same rule ids (rules in the
; order their names first appear, then the rules synthesized for groups and repetitions, named <rule>_<id>), the same
; elements in each rule (type, value: END 0, ALT 1, RULE_REF 2, CHAR 3, CHAR_NOT 4, CHAR_RNG_UPPER 5, CHAR_ALT 6,
; CHAR_ANY 7, TOKEN 8, TOKEN_NOT 9, TOKEN_RNG_UPPER 10, TOKEN_ALT 11), the same rewrite of S*, S+, S?, S{m,n} into
; recursive rules, the same limits (2,000 repetitions, 256 nested groups) and the same texts refused. For LA27, the
; tool-call grammar the server builds per request ([p106/docs/grammar.md]).
;
; Not here: tokens written as text (<name>, which needs the vocabulary; refused, as the fork refuses them with no
; vocabulary); token references by id (<[id,id-id]>, !<[...]>) are. Symbol lookup is a linear scan (the agent check's
; grammar has 55 rules; json-schema grammars a few hundred).
;
; gbnf_parse(rdi = the text, NUL-terminated; rsi = struct GBNF below) -> rax = 0, or 1 a syntax error, 2 a table
; full, 3 an undefined rule, 4 a limit passed (n_rules is then 0; G_ERRPOS the position). The caller gives the
; tables and their capacities (struct GBNF, 384 bytes).
; ============================================================================
bits 64
default rel

%define T_END       0
%define T_ALT       1
%define T_REF       2
%define T_CHAR      3
%define T_CHAR_NOT  4
%define T_RNG       5
%define T_CHAR_ALT  6
%define T_ANY       7
%define T_TOK       8
%define T_TOK_NOT   9
%define T_TOK_RNG   10
%define T_TOK_ALT   11

%define MAX_REP     2000
%define REC_LIMIT   256

; struct GBNF
%define G_ELEMS         0       ; element pool: per element u32 type, u32 value
%define G_ELEMS_CAP     8
%define G_N_ELEMS       16
%define G_RULES         24      ; per rule: u32 first element, u32 element count (0: not defined)
%define G_RULES_CAP     32
%define G_N_RULES       40
%define G_SYMS          48      ; per symbol, 16 bytes: u32 name offset, u32 name length, u32 id, u32 0
%define G_SYMS_CAP      56
%define G_N_SYMS        64
%define G_NAMES         72      ; name bytes
%define G_NAMES_CAP     80
%define G_N_NAMES       88
%define G_SCRATCH       96      ; rules under construction (elements)
%define G_SCRATCH_CAP   104
%define G_TMP           112     ; a repetition's element copies (elements)
%define G_TMP_CAP       120
%define G_ROOT          128     ; u32: the rule named root, or -1
%define G_ERRPOS        136     ; on a refusal: the text position it was found at
%define G_SPOOL         144     ; stack entries: per entry u32 rule, u32 element offset in it (gbnf_stacks)
%define G_SPOOL_CAP     152
%define G_N_SPOOL       160
%define G_TODO          168     ; stacks still to expand: per stack u32 first entry, u32 length
%define G_TODO_CAP      176
%define G_SEEN          184     ; stacks expanded in this advance (the same form)
%define G_SEEN_CAP      192
%define G_STACKS        200     ; the grammar's stacks (the same form)
%define G_STACKS_CAP    208
%define G_N_STACKS      216
%define G_OLD           224     ; the stacks before a character (the same form)
%define G_OLD_CAP       232
%define G_PVALUE        240     ; u32: a character split across pieces: its bits so far (llama_partial_utf8.value)
%define G_PREMAIN       244     ; i32: its bytes still to come (n_remain; -1 after an invalid byte)
%define G_CUR           248     ; one stack's stacks while a token's characters are taken (the same form)
%define G_CUR_CAP       256
%define G_NXT           264     ; and after the next character
%define G_NXT_CAP       272
%define G_OPQ           280     ; the token ids the grammar names, as sorted merged ranges: u32 low, u32 high
%define G_OPQ_CAP       288
%define G_N_OPQ         296
%define G_MA            304     ; the mask's candidate lists (u32 indexes into the candidates)
%define G_MA_CAP        312
%define G_MD            320     ; the mask's stack lists (descriptors, as G_STACKS)
%define G_MD_CAP        328
%define G_ML            336     ; the mask's levels (64 bytes each)
%define G_ML_CAP        344
%define G_MC            352     ; the mask's candidates (16 bytes each: id | opaque << 31, first code point, split state)
%define G_MC_CAP        360
%define G_MCP           368     ; the candidates' code points (u32, each candidate's ending with 0)
%define G_MCP_CAP       376

section .rodata
s_root:     db "root"

section .bss
alignb 8
sc_top:     resq 1                              ; elements in use in the scratch area
err_rsp:    resq 1

section .text
global gbnf_parse

gbnf_parse:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rsi                            ; r15 = the struct, for the whole parse
    xor     eax, eax
    mov     [r15 + G_N_ELEMS], rax
    mov     [r15 + G_N_RULES], rax
    mov     [r15 + G_N_SYMS], rax
    mov     [r15 + G_N_NAMES], rax
    mov     [sc_top], rax
    mov     dword [r15 + G_ROOT], -1
    mov     rsi, rdi
    mov     edx, 1
    call    parse_space
.rule:
    cmp     byte [rsi], 0
    je      .validate
    call    parse_rule
    jmp     .rule
.validate:                                      ; every rule defined, every reference to a defined rule
    mov     r12, [r15 + G_N_RULES]
    mov     r13, [r15 + G_RULES]
    xor     ebx, ebx
.vr:
    cmp     rbx, r12
    jae     .root
    mov     eax, [r13 + rbx * 8]
    mov     r14d, [r13 + rbx * 8 + 4]
    test    r14d, r14d
    jz      undefined_error
    mov     rbp, [r15 + G_ELEMS]
    lea     rbp, [rbp + rax * 8]
.ve:
    cmp     dword [rbp], T_REF
    jne     .vn
    mov     eax, [rbp + 4]
    cmp     rax, r12
    jae     .missing
    cmp     dword [r13 + rax * 8 + 4], 0
    jne     .vn
.missing:                                       ; refused when a name has that id (the fork looks the name up)
    mov     rcx, [r15 + G_N_SYMS]
    mov     rdx, [r15 + G_SYMS]
.vs:
    test    rcx, rcx
    jz      .vn
    cmp     [rdx + 8], eax
    je      undefined_error
    add     rdx, 16
    dec     rcx
    jmp     .vs
.vn:
    add     rbp, 8
    dec     r14d
    jnz     .ve
    inc     rbx
    jmp     .vr
.root:
    lea     rdi, [s_root]
    mov     ecx, 4
    call    sym_find
    cmp     rax, -1
    je      .ok
    shl     rax, 4
    add     rax, [r15 + G_SYMS]
    mov     eax, [rax + 8]
    mov     [r15 + G_ROOT], eax
.ok:
    xor     eax, eax
gbnf_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

syntax_error:
    mov     eax, 1
    jmp     gbnf_fail
capacity_error:
    mov     eax, 2
    jmp     gbnf_fail
undefined_error:
    mov     eax, 3
    jmp     gbnf_fail
limit_error:
    mov     eax, 4
gbnf_fail:                                      ; from any depth: the stack as gbnf_parse set it
    mov     [r15 + G_ERRPOS], rsi
    mov     rsp, [err_rsp]
    mov     qword [r15 + G_N_RULES], 0
    jmp     gbnf_ret

; ---------------------------------------------------------------------------- lexical helpers

; rsi = position, edx = newlines allowed -> rsi past spaces, tabs, comments (and newlines); uses al
parse_space:
    mov     al, [rsi]
    cmp     al, ' '
    je      .adv
    cmp     al, 9
    je      .adv
    cmp     al, '#'
    je      .comment
    test    edx, edx
    jz      .done
    cmp     al, 13
    je      .adv
    cmp     al, 10
    je      .adv
.done:
    ret
.adv:
    inc     rsi
    jmp     parse_space
.comment:
    inc     rsi
.cl:
    mov     al, [rsi]
    test    al, al
    jz      parse_space
    cmp     al, 13
    je      parse_space
    cmp     al, 10
    je      parse_space
    inc     rsi
    jmp     .cl

; al -> carry set for a name character (a-z, A-Z, 0-9, -); flags only
is_word:
    cmp     al, '-'
    je      .y
    cmp     al, '0'
    jb      .n
    cmp     al, '9'
    jbe     .y
    cmp     al, 'A'
    jb      .n
    cmp     al, 'Z'
    jbe     .y
    cmp     al, 'a'
    jb      .n
    cmp     al, 'z'
    jbe     .y
.n:
    clc
    ret
.y:
    stc
    ret

; rsi = position -> rax = the name's end (a name is required); rsi kept; uses rcx
parse_name:
    mov     rcx, rsi
.l:
    mov     al, [rcx]
    call    is_word
    jnc     .e
    inc     rcx
    jmp     .l
.e:
    cmp     rcx, rsi
    je      syntax_error
    mov     rax, rcx
    ret

; rsi = position of digits -> rax = their value, rcx = their end (std::stoull: at least one digit, no overflow)
parse_uint:
    xor     eax, eax
    mov     rcx, rsi
.l:
    movzx   r8d, byte [rcx]
    sub     r8d, '0'
    cmp     r8d, 9
    ja      .e
    mov     r9d, 10
    mul     r9
    jc      syntax_error
    add     rax, r8
    jc      syntax_error
    inc     rcx
    jmp     .l
.e:
    cmp     rcx, rsi
    je      syntax_error
    ret

; rsi -> eax = the code point, rsi past it (decode_utf8: length from the first byte's high nibble, stops at NUL)
decode_utf8:
    movzx   eax, byte [rsi]
    mov     ecx, eax
    shr     ecx, 4
    mov     edx, 1
    cmp     ecx, 12
    jb      .have
    mov     edx, 2
    cmp     ecx, 14
    jb      .have
    mov     edx, 3
    je      .have
    mov     edx, 4
.have:
    mov     ecx, 8
    sub     ecx, edx
    mov     r8d, 1
    shl     r8d, cl
    dec     r8d
    and     eax, r8d
    lea     r9, [rsi + rdx]
    inc     rsi
.l:
    cmp     rsi, r9
    jae     .d
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .d
    shl     eax, 6
    and     ecx, 0x3f
    add     eax, ecx
    inc     rsi
    jmp     .l
.d:
    ret

; rsi = first hex digit, ecx = how many -> eax = the value, rsi past them (exactly that many, or refused)
parse_hex:
    lea     r9, [rsi + rcx]
    xor     eax, eax
.l:
    cmp     rsi, r9
    jae     .d
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .d
    shl     eax, 4
    lea     edx, [rcx - 'a']
    cmp     edx, 5
    jbe     .lo
    lea     edx, [rcx - 'A']
    cmp     edx, 5
    jbe     .lo
    lea     edx, [rcx - '0']
    cmp     edx, 9
    jbe     .dig
    jmp     .d
.lo:
    add     edx, 10
.dig:
    add     eax, edx
    inc     rsi
    jmp     .l
.d:
    cmp     rsi, r9
    jne     syntax_error
    ret

; rsi -> eax = one character of a literal or class (escapes \x \u \U \t \r \n \\ \" \[ \] \-), rsi past it
parse_char:
    movzx   eax, byte [rsi]
    cmp     al, '\'
    jne     .plain
    movzx   eax, byte [rsi + 1]
    add     rsi, 2
    mov     ecx, 2
    cmp     al, 'x'
    je      parse_hex
    mov     ecx, 4
    cmp     al, 'u'
    je      parse_hex
    mov     ecx, 8
    cmp     al, 'U'
    je      parse_hex
    cmp     al, 't'
    je      .tab
    cmp     al, 'r'
    je      .cr
    cmp     al, 'n'
    je      .lf
    cmp     al, '\'
    je      .self
    cmp     al, '"'
    je      .self
    cmp     al, '['
    je      .self
    cmp     al, ']'
    je      .self
    cmp     al, '-'
    je      .self
    jmp     syntax_error
.tab:
    mov     eax, 9
    ret
.cr:
    mov     eax, 13
    ret
.lf:
    mov     eax, 10
.self:
    ret
.plain:
    test    eax, eax
    jz      syntax_error
    jmp     decode_utf8

; ---------------------------------------------------------------------------- symbols and rules

; rdi = name, rcx = length -> rax = its symbol's index, or -1; keeps rsi, rdi, rcx
sym_find:
    push    rsi
    push    rdi
    push    rcx
    mov     r8, [r15 + G_SYMS]
    mov     r9, [r15 + G_N_SYMS]
    mov     r10, [r15 + G_NAMES]
    xor     eax, eax
.l:
    cmp     rax, r9
    jae     .no
    mov     rdx, rax
    shl     rdx, 4
    mov     r11d, [r8 + rdx + 4]
    cmp     r11, [rsp]
    jne     .n
    mov     r11d, [r8 + rdx]
    lea     rsi, [r10 + r11]
    mov     rdi, [rsp + 8]
    mov     rcx, [rsp]
    repe    cmpsb
    je      .yes
.n:
    inc     rax
    jmp     .l
.no:
    mov     rax, -1
.yes:
    pop     rcx
    pop     rdi
    pop     rsi
    ret

; rdi = name, rcx = length -> eax = its id (a new name gets the next id); keeps rsi
get_symbol_id:
    call    sym_find
    cmp     rax, -1
    je      .new
    shl     rax, 4
    add     rax, [r15 + G_SYMS]
    mov     eax, [rax + 8]
    ret
.new:
    mov     rdx, [r15 + G_N_SYMS]
    cmp     rdx, [r15 + G_SYMS_CAP]
    jae     capacity_error
    mov     r8, [r15 + G_N_NAMES]
    lea     rax, [r8 + rcx]
    cmp     rax, [r15 + G_NAMES_CAP]
    ja      capacity_error
    push    rsi
    push    rcx
    mov     rsi, rdi
    mov     rdi, [r15 + G_NAMES]
    add     rdi, r8
    rep     movsb
    pop     rcx
    pop     rsi
    mov     rax, rdx
    shl     rax, 4
    add     rax, [r15 + G_SYMS]
    mov     [rax], r8d
    mov     [rax + 4], ecx
    mov     [rax + 8], edx
    mov     dword [rax + 12], 0
    add     r8, rcx
    mov     [r15 + G_N_NAMES], r8
    lea     rax, [rdx + 1]
    mov     [r15 + G_N_SYMS], rax
    mov     eax, edx
    ret

; rdi = the rule's name, rcx = its length -> eax = a new id, named <name>_<id>; keeps rsi, rbx, r12-r14
generate_symbol_id:
    push    rsi
    mov     r8, [r15 + G_N_NAMES]
    lea     rax, [r8 + rcx + 21]
    cmp     rax, [r15 + G_NAMES_CAP]
    ja      capacity_error
    mov     r10, [r15 + G_NAMES]
    add     r10, r8                             ; the new name, written where the next name goes
    mov     rsi, rdi
    mov     rdi, r10
    rep     movsb
    mov     byte [rdi], '_'
    inc     rdi
    mov     rax, [r15 + G_N_SYMS]
    call    put_dec
    mov     rcx, rdi
    sub     rcx, r10
    mov     rdi, r10
    call    sym_find
    mov     rdx, [r15 + G_N_SYMS]
    cmp     rax, -1
    je      .new
    shl     rax, 4                              ; the name exists: it now names the new id (std::map's [])
    add     rax, [r15 + G_SYMS]
    mov     [rax + 8], edx
    mov     eax, edx
    pop     rsi
    ret
.new:
    cmp     rdx, [r15 + G_SYMS_CAP]
    jae     capacity_error
    mov     rax, rdx
    shl     rax, 4
    add     rax, [r15 + G_SYMS]
    mov     r8, rdi                             ; (sym_find keeps rdi, the new name; it uses r10)
    sub     r8, [r15 + G_NAMES]
    mov     [rax], r8d
    mov     [rax + 4], ecx
    mov     [rax + 8], edx
    mov     dword [rax + 12], 0
    add     r8, rcx
    mov     [r15 + G_N_NAMES], r8
    lea     rax, [rdx + 1]
    mov     [r15 + G_N_SYMS], rax
    mov     eax, edx
    pop     rsi
    ret

; rdi = destination, rax = value -> its decimal digits written, rdi past them; uses rcx, rdx, r11
put_dec:
    sub     rsp, 24
    lea     r11, [rsp + 24]
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r11
    mov     [r11], dl
    test    rax, rax
    jnz     .d
    lea     rax, [rsp + 24]
.c:
    cmp     r11, rax
    jae     .e
    mov     dl, [r11]
    mov     [rdi], dl
    inc     rdi
    inc     r11
    jmp     .c
.e:
    add     rsp, 24
    ret

; eax = rule id, r8 = its elements, ecx = how many -> the rule set (the table grows to the id; new slots undefined);
; keeps rsi, rdi
add_rule:
    mov     eax, eax
    mov     r9, [r15 + G_N_RULES]
    cmp     rax, r9
    jb      .have
    cmp     rax, [r15 + G_RULES_CAP]
    jae     capacity_error
    mov     r10, [r15 + G_RULES]
.z:
    cmp     r9, rax
    ja      .grown
    mov     qword [r10 + r9 * 8], 0
    inc     r9
    jmp     .z
.grown:
    mov     [r15 + G_N_RULES], r9
.have:
    mov     r9, [r15 + G_N_ELEMS]
    lea     r10, [r9 + rcx]
    cmp     r10, [r15 + G_ELEMS_CAP]
    ja      capacity_error
    mov     r11, [r15 + G_RULES]
    mov     [r11 + rax * 8], r9d
    mov     [r11 + rax * 8 + 4], ecx
    mov     [r15 + G_N_ELEMS], r10
    push    rsi
    push    rdi
    mov     rdi, [r15 + G_ELEMS]
    lea     rdi, [rdi + r9 * 8]
    mov     rsi, r8
    rep     movsq
    pop     rdi
    pop     rsi
    ret

; edx = type, eax = value -> appended to the rule under construction; uses r8, r9
push_elem:
    mov     r8, [sc_top]
    cmp     r8, [r15 + G_SCRATCH_CAP]
    jae     capacity_error
    mov     r9, [r15 + G_SCRATCH]
    mov     [r9 + r8 * 8], edx
    mov     [r9 + r8 * 8 + 4], eax
    inc     r8
    mov     [sc_top], r8
    ret

; ---------------------------------------------------------------------------- the grammar

; rsi = position -> rsi past one rule (name ::= alternates, then a newline or the end)
parse_rule:
    call    parse_name
    mov     rdi, rsi
    mov     rcx, rax
    sub     rcx, rsi
    push    rdi
    push    rcx
    mov     rsi, rax
    xor     edx, edx
    call    parse_space
    mov     rdi, [rsp + 8]
    mov     rcx, [rsp]
    call    get_symbol_id
    cmp     byte [rsi], ':'
    jne     syntax_error
    cmp     byte [rsi + 1], ':'
    jne     syntax_error
    cmp     byte [rsi + 2], '='
    jne     syntax_error
    push    rax
    add     rsi, 3
    mov     edx, 1
    call    parse_space
    pop     rax
    pop     rcx
    pop     rdi
    xor     edx, edx
    xor     r8d, r8d
    call    parse_alternates
    movzx   eax, byte [rsi]
    cmp     al, 13
    jne     .n
    inc     rsi
    cmp     byte [rsi], 10
    jne     .sp
    inc     rsi
    jmp     .sp
.n:
    cmp     al, 10
    jne     .z
    inc     rsi
    jmp     .sp
.z:
    test    eax, eax
    jnz     syntax_error
.sp:
    mov     edx, 1
    jmp     parse_space

; rsi = position, rdi/rcx = the rule's name, eax = the id to define, edx = nested, r8 = depth -> rsi past
; sequence ( '|' sequence )*; the rule (its sequences, ALT between, END) added under that id
parse_alternates:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 48
    mov     [rbp - 8], rdi
    mov     [rbp - 16], rcx
    mov     [rbp - 24], rax
    mov     [rbp - 32], rdx
    mov     [rbp - 40], r8
    mov     r9, [sc_top]
    mov     [rbp - 48], r9                      ; where this rule starts in the scratch area
    call    parse_sequence
.alt:
    cmp     byte [rsi], '|'
    jne     .end
    mov     edx, T_ALT
    xor     eax, eax
    call    push_elem
    inc     rsi
    mov     edx, 1
    call    parse_space
    mov     rdi, [rbp - 8]
    mov     rcx, [rbp - 16]
    mov     rdx, [rbp - 32]
    mov     r8, [rbp - 40]
    call    parse_sequence
    jmp     .alt
.end:
    mov     edx, T_END
    xor     eax, eax
    call    push_elem
    mov     rax, [rbp - 24]
    mov     r8, [rbp - 48]
    mov     rcx, [sc_top]
    sub     rcx, r8
    mov     r9, [r15 + G_SCRATCH]
    lea     r8, [r9 + r8 * 8]
    call    add_rule
    mov     r9, [rbp - 48]
    mov     [sc_top], r9
    leave
    ret

; the frame of parse_sequence
%define PS_NAME     (rbp - 8)
%define PS_LEN      (rbp - 16)
%define PS_NESTED   (rbp - 24)
%define PS_DEPTH    (rbp - 32)
%define PS_LAST     (rbp - 40)                  ; last_sym_start: where the last item began
%define PS_NPREV    (rbp - 48)                  ; n_prev_rules
%define PS_A        (rbp - 56)
%define PS_B        (rbp - 64)
%define PS_C        (rbp - 72)
%define PS_TOTAL    (rbp - 80)
%define PS_NOPT     (rbp - 88)
%define PS_LASTREC  (rbp - 96)
%define PS_I        (rbp - 104)

%macro BEGIN_ITEM 0
    mov     r9, [sc_top]
    mov     [PS_LAST], r9
    mov     qword [PS_NPREV], 1
%endmacro
%macro SPACE_AFTER 0
    mov     rdx, [PS_NESTED]
    call    parse_space
%endmacro

; rsi = position, rdi/rcx = the rule's name, edx = nested, r8 = depth -> rsi past one sequence of items, appended
parse_sequence:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 112
    mov     [PS_NAME], rdi
    mov     [PS_LEN], rcx
    mov     [PS_NESTED], rdx
    mov     [PS_DEPTH], r8
    mov     r9, [sc_top]
    mov     [PS_LAST], r9
    mov     qword [PS_NPREV], 1
.loop:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .done
    cmp     al, '"'
    je      .lit
    cmp     al, '['
    je      .cls
    cmp     al, '<'
    je      .tok
    cmp     al, '!'
    je      .tok
    call    is_word
    jc      .ref
    cmp     al, '('
    je      .grp
    cmp     al, '.'
    je      .any
    cmp     al, '*'
    je      .star
    cmp     al, '+'
    je      .plus
    cmp     al, '?'
    je      .opt
    cmp     al, '{'
    je      .brace
.done:
    leave
    ret

.lit:                                           ; "..."
    inc     rsi
    BEGIN_ITEM
.lc:
    movzx   eax, byte [rsi]
    cmp     al, '"'
    je      .le
    test    eax, eax
    jz      syntax_error
    call    parse_char
    mov     edx, T_CHAR
    call    push_elem
    jmp     .lc
.le:
    inc     rsi
    SPACE_AFTER
    jmp     .loop

.cls:                                           ; [...] or [^...]
    inc     rsi
    mov     qword [PS_A], T_CHAR
    cmp     byte [rsi], '^'
    jne     .c0
    inc     rsi
    mov     qword [PS_A], T_CHAR_NOT
.c0:
    BEGIN_ITEM
.cc:
    movzx   eax, byte [rsi]
    cmp     al, ']'
    je      .ce
    test    eax, eax
    jz      syntax_error
    call    parse_char
    mov     edx, T_CHAR_ALT
    mov     r9, [sc_top]
    cmp     [PS_LAST], r9
    jb      .ct
    mov     edx, [PS_A]
.ct:
    call    push_elem
    cmp     byte [rsi], '-'
    jne     .cc
    movzx   eax, byte [rsi + 1]
    cmp     al, ']'
    je      .cc
    test    eax, eax
    jz      syntax_error
    inc     rsi
    call    parse_char
    mov     edx, T_RNG
    call    push_elem
    jmp     .cc
.ce:
    inc     rsi
    SPACE_AFTER
    jmp     .loop

.tok:                                           ; <[id,id-id,...]> or !<[...]>
    mov     qword [PS_A], T_TOK
    cmp     al, '!'
    jne     .t0
    mov     qword [PS_A], T_TOK_NOT
    inc     rsi
.t0:
    BEGIN_ITEM
    cmp     byte [rsi], '<'
    jne     syntax_error
    inc     rsi
    cmp     byte [rsi], '['
    jne     syntax_error                        ; <text> needs the vocabulary
    inc     rsi
    mov     r9, [sc_top]
    mov     [PS_B], r9
.tl:
    call    parse_uint
    mov     r10d, 0xffffffff
    cmp     rax, r10
    ja      syntax_error
    mov     rsi, rcx
    mov     [PS_C], rax
    mov     edx, T_TOK_ALT
    mov     r9, [sc_top]
    cmp     r9, [PS_B]
    jne     .tt
    mov     edx, [PS_A]
.tt:
    call    push_elem
    cmp     byte [rsi], '-'
    jne     .tc
    inc     rsi
    call    parse_uint
    mov     r10d, 0xffffffff
    cmp     rax, r10
    ja      syntax_error
    cmp     rax, [PS_C]
    jb      syntax_error
    mov     rsi, rcx
    mov     edx, T_TOK_RNG
    call    push_elem
.tc:
    cmp     byte [rsi], ','
    jne     .tend
    inc     rsi
    jmp     .tl
.tend:
    cmp     byte [rsi], ']'
    jne     syntax_error
    inc     rsi
    cmp     byte [rsi], '>'
    jne     syntax_error
    inc     rsi
    SPACE_AFTER
    jmp     .loop

.ref:                                           ; a rule's name
    call    parse_name
    mov     rdi, rsi
    mov     rcx, rax
    sub     rcx, rsi
    mov     rsi, rax
    call    get_symbol_id
    mov     [PS_A], rax
    SPACE_AFTER
    BEGIN_ITEM
    mov     eax, [PS_A]
    mov     edx, T_REF
    call    push_elem
    jmp     .loop

.grp:                                           ; ( alternates ): a rule of its own
    cmp     qword [PS_DEPTH], REC_LIMIT
    jae     limit_error
    inc     rsi
    mov     edx, 1
    call    parse_space
    mov     r9, [r15 + G_N_SYMS]
    mov     [PS_B], r9
    mov     rdi, [PS_NAME]
    mov     rcx, [PS_LEN]
    call    generate_symbol_id
    mov     [PS_A], rax
    mov     rdi, [PS_NAME]
    mov     rcx, [PS_LEN]
    mov     edx, 1
    mov     r8, [PS_DEPTH]
    inc     r8
    mov     rax, [PS_A]
    call    parse_alternates
    mov     r9, [r15 + G_N_SYMS]
    sub     r9d, [PS_B]
    mov     eax, 1
    test    r9d, r9d
    cmovnz  eax, r9d
    mov     [PS_NPREV], rax
    mov     r9, [sc_top]
    mov     [PS_LAST], r9
    mov     eax, [PS_A]
    mov     edx, T_REF
    call    push_elem
    cmp     byte [rsi], ')'
    jne     syntax_error
    inc     rsi
    SPACE_AFTER
    jmp     .loop

.any:
    BEGIN_ITEM
    mov     edx, T_ANY
    xor     eax, eax
    call    push_elem
    inc     rsi
    SPACE_AFTER
    jmp     .loop

.star:
    inc     rsi
    SPACE_AFTER
    xor     eax, eax
    mov     rdx, -1
    call    handle_rep
    jmp     .loop
.plus:
    inc     rsi
    SPACE_AFTER
    mov     eax, 1
    mov     rdx, -1
    call    handle_rep
    jmp     .loop
.opt:
    inc     rsi
    SPACE_AFTER
    xor     eax, eax
    mov     edx, 1
    call    handle_rep
    jmp     .loop

.brace:                                         ; {m}, {m,}, {m,n}
    inc     rsi
    SPACE_AFTER
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      syntax_error
    call    parse_uint
    mov     [PS_A], rax
    mov     rsi, rcx
    SPACE_AFTER
    mov     qword [PS_B], -1
    cmp     byte [rsi], '}'
    jne     .b1
    mov     rax, [PS_A]
    mov     [PS_B], rax
    inc     rsi
    SPACE_AFTER
    jmp     .b3
.b1:
    cmp     byte [rsi], ','
    jne     syntax_error
    inc     rsi
    SPACE_AFTER
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .b2
    call    parse_uint
    mov     [PS_B], rax
    mov     rsi, rcx
    SPACE_AFTER
.b2:
    cmp     byte [rsi], '}'
    jne     syntax_error
    inc     rsi
    SPACE_AFTER
.b3:
    cmp     qword [PS_A], MAX_REP
    ja      limit_error
    mov     rax, [PS_B]
    cmp     rax, -1
    je      .b4
    cmp     rax, MAX_REP
    jbe     .b4
    mov     qword [PS_B], -1                    ; a maximum past the limit means no maximum
.b4:
    mov     rax, [PS_B]
    cmp     rax, [PS_A]
    jb      syntax_error
    mov     rax, [PS_A]
    mov     rdx, [PS_B]
    call    handle_rep
    jmp     .loop

; in parse_sequence's frame: rax = min, rdx = max (-1: none) -> the last item rewritten:
;   S{m,n} -> S (m times) S'(n-m), S'(x) ::= S S'(x-1) |, ..., S'(1) ::= S |;  S{m,} -> S (m times) S', S' ::= S S' |
; uses rbx, r12-r14
handle_rep:
    mov     r12, rax                            ; min
    mov     r13, rdx                            ; max
    mov     rbx, [sc_top]
    mov     r14, [PS_LAST]
    cmp     r14, rbx
    je      syntax_error                        ; nothing before */+/?/{
    sub     rbx, r14                            ; the item's length
    lea     rcx, [rbx + 3]
    cmp     rcx, [r15 + G_TMP_CAP]
    ja      capacity_error
    push    rsi
    mov     rsi, [r15 + G_SCRATCH]
    lea     rsi, [rsi + r14 * 8]
    mov     rdi, [r15 + G_TMP]
    mov     rcx, rbx
    rep     movsq
    pop     rsi
    mov     eax, 1                              ; total_rules
    cmp     r13, -1
    je      .t1
    test    r13, r13
    jz      .t1
    mov     rax, r13
    jmp     .t2
.t1:
    test    r12, r12
    jz      .t2
    mov     rax, r12
.t2:
    mul     qword [PS_NPREV]
    test    rdx, rdx
    jnz     limit_error
    cmp     rax, MAX_REP
    ja      limit_error
    mov     [PS_TOTAL], rax
    test    r12, r12
    jnz     .copies
    mov     [sc_top], r14                       ; min 0: the item goes
    jmp     .recs
.copies:                                        ; min - 1 more copies of the item
    mov     qword [PS_I], 1
.cl:
    cmp     [PS_I], r12
    jae     .recs
    mov     rax, [sc_top]
    lea     rdx, [rax + rbx]
    cmp     rdx, [r15 + G_SCRATCH_CAP]
    ja      capacity_error
    push    rsi
    mov     rsi, [r15 + G_TMP]
    mov     rdi, [r15 + G_SCRATCH]
    lea     rdi, [rdi + rax * 8]
    mov     rcx, rbx
    rep     movsq
    pop     rsi
    mov     [sc_top], rdx
    inc     qword [PS_I]
    jmp     .cl
.recs:
    mov     eax, 1                              ; n_opt
    cmp     r13, -1
    je      .n1
    mov     rax, r13
    sub     rax, r12
.n1:
    mov     [PS_NOPT], rax
    mov     qword [PS_LASTREC], 0
    mov     qword [PS_I], 0
.rl:
    mov     rax, [PS_I]
    cmp     rax, [PS_NOPT]
    jae     .rdone
    mov     rdi, [PS_NAME]
    mov     rcx, [PS_LEN]
    call    generate_symbol_id
    mov     r11d, eax                           ; this S' rule's id
    mov     r9, [r15 + G_TMP]
    lea     r10, [r9 + rbx * 8]
    cmp     qword [PS_I], 0
    jne     .withref
    cmp     r13, -1
    jne     .noref
.withref:
    mov     dword [r10], T_REF
    mov     edx, [PS_LASTREC]
    cmp     r13, -1
    cmove   edx, r11d
    mov     [r10 + 4], edx
    add     r10, 8
.noref:
    mov     dword [r10], T_ALT
    mov     dword [r10 + 4], 0
    mov     dword [r10 + 8], T_END
    mov     dword [r10 + 12], 0
    add     r10, 16
    mov     rcx, r10
    sub     rcx, r9
    shr     rcx, 3
    mov     r8, r9
    mov     eax, r11d
    mov     [PS_LASTREC], r11
    call    add_rule
    inc     qword [PS_I]
    jmp     .rl
.rdone:
    cmp     qword [PS_NOPT], 0
    je      .fin
    mov     eax, [PS_LASTREC]
    mov     edx, T_REF
    call    push_elem
.fin:
    mov     rax, [PS_TOTAL]
    mov     [PS_NPREV], rax
    ret

; ============================================================================ start-up
; gbnf_init(rdi = struct GBNF holding a parsed grammar) -> rax = 0, or 2 a table full, 3 no rule named root, 4 rules
; chained more than 256 deep, 5 left recursion (n_rules is then 0). As the fork's llama_grammar_init_impl before its
; first stacks: the rules left-factored (llama_grammar_left_factor: a rule of 4 or more alternates that share a first
; part, directly or through single-alternate rules they name, becomes that part and a new rule of the rests; repeated
; until nothing changes; new rules go after the others), then refused if a rule can reach itself before any character
; (llama_grammar_detect_left_recursion). Uses the scratch and tmp areas.
global gbnf_init

section .bss
alignb 8
lf_norig:   resq 1
lf_n:       resq 1
lf_sid:     resq 1
lf_soff:    resq 1
lf_noff:    resq 1
lf_changed: resb 1
lf_single:  resb 1

section .text
gbnf_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rdi
    xor     esi, esi
    cmp     dword [r15 + G_ROOT], -1
    je      undefined_error
    call    left_factor
    call    left_recursion
    xor     eax, eax
    jmp     gbnf_ret

; edi = rule, edx = index -> rax = that element (type in the low half, value in the high); keeps the rest
elem_at:
    mov     rax, [r15 + G_RULES]
    mov     eax, [rax + rdi * 8]
    add     rax, rdx
    shl     rax, 3
    add     rax, [r15 + G_ELEMS]
    mov     rax, [rax]
    ret

; rax = an element -> appended to the pool; uses rdi only
pool_push:
    mov     rdi, [r15 + G_N_ELEMS]
    cmp     rdi, [r15 + G_ELEMS_CAP]
    jae     capacity_error
    push    rdi
    shl     rdi, 3
    add     rdi, [r15 + G_ELEMS]
    mov     [rdi], rax
    pop     rdi
    inc     rdi
    mov     [r15 + G_N_ELEMS], rdi
    ret

left_factor:
    mov     rax, [r15 + G_N_RULES]
    mov     [lf_norig], rax
.pass:
    mov     byte [lf_changed], 0
    mov     rax, [r15 + G_N_RULES]
    mov     [lf_n], rax
    xor     r12d, r12d                          ; ri
.ri:
    cmp     r12, [lf_n]
    jae     .passend
    mov     rax, [r15 + G_RULES]
    mov     ecx, [rax + r12 * 8]
    mov     r13d, [rax + r12 * 8 + 4]
    mov     rbx, [r15 + G_ELEMS]
    lea     rbx, [rbx + rcx * 8]                ; rule ri's elements
    mov     rdi, [r15 + G_TMP]                  ; its alternates: (start, end) pairs
    xor     ecx, ecx
    xor     edx, edx
    xor     r14d, r14d
.sp:
    cmp     ecx, r13d
    jae     .spd
    mov     eax, [rbx + rcx * 8]
    cmp     eax, T_ALT
    je      .cut
    cmp     eax, T_END
    jne     .spn
.cut:
    cmp     r14, [r15 + G_TMP_CAP]
    jae     capacity_error
    mov     [rdi + r14 * 8], edx
    mov     [rdi + r14 * 8 + 4], ecx
    inc     r14
    lea     edx, [rcx + 1]
.spn:
    inc     ecx
    jmp     .sp
.spd:
    cmp     r14, 4
    jb      .next
    lea     rax, [r14 * 2]
    cmp     rax, [r15 + G_SCRATCH_CAP]
    ja      capacity_error
    mov     rsi, [r15 + G_SCRATCH]              ; resolved: (rule, start, end, 0) per alternate
    mov     byte [lf_single], 1
    xor     ecx, ecx
.rs:
    cmp     rcx, r14
    jae     .rsd
    mov     rdi, [r15 + G_TMP]
    mov     r8d, [rdi + rcx * 8]
    mov     r9d, [rdi + rcx * 8 + 4]
    cmp     r12, [lf_norig]                     ; generated rules do not follow references
    jae     .unres
    mov     eax, r9d
    sub     eax, r8d
    cmp     eax, 1
    jne     .unres
    cmp     dword [rbx + r8 * 8], T_REF
    jne     .unres
    mov     r10d, [rbx + r8 * 8 + 4]
    cmp     r10, [r15 + G_N_RULES]
    jae     .unres
    mov     rax, [r15 + G_RULES]
    mov     edi, [rax + r10 * 8 + 4]
    mov     eax, [rax + r10 * 8]
    mov     rdx, [r15 + G_ELEMS]
    lea     rdx, [rdx + rax * 8]
    xor     r11d, r11d
.fk:
    cmp     r11d, edi
    jae     .fk0
    mov     eax, [rdx + r11 * 8]
    cmp     eax, T_ALT
    je      .fkd
    cmp     eax, T_END
    je      .fkd
    inc     r11d
    jmp     .fk
.fk0:
    xor     r11d, r11d
.fkd:
    cmp     dword [rdx + r11 * 8], T_END        ; the named rule has one alternate: its elements stand in
    jne     .unres
    mov     rax, rcx
    shl     rax, 4
    mov     [rsi + rax], r10d
    mov     dword [rsi + rax + 4], 0
    mov     [rsi + rax + 8], r11d
    inc     rcx
    jmp     .rs
.unres:
    mov     byte [lf_single], 0
    mov     rax, rcx
    shl     rax, 4
    mov     [rsi + rax], r12d
    mov     [rsi + rax + 4], r8d
    mov     [rsi + rax + 8], r9d
    inc     rcx
    jmp     .rs
.rsd:
    cmp     byte [lf_single], 0
    jne     .prefix
    xor     ecx, ecx                            ; not all single references: the alternates as they are
.ru:
    cmp     rcx, r14
    jae     .prefix
    mov     rdi, [r15 + G_TMP]
    mov     rax, rcx
    shl     rax, 4
    mov     [rsi + rax], r12d
    mov     r8d, [rdi + rcx * 8]
    mov     [rsi + rax + 4], r8d
    mov     r8d, [rdi + rcx * 8 + 4]
    mov     [rsi + rax + 8], r8d
    inc     rcx
    jmp     .ru
.prefix:
    xor     r9d, r9d                            ; the common first part's length
.pl:
    mov     edx, [rsi + 4]
    add     edx, r9d
    cmp     edx, [rsi + 8]
    jae     .pld
    mov     edi, [rsi]
    call    elem_at
    mov     r10, rax
    mov     r8d, 1
.pa:
    cmp     r8, r14
    jae     .pm
    mov     rax, r8
    shl     rax, 4
    mov     edx, [rsi + rax + 4]
    add     edx, r9d
    cmp     edx, [rsi + rax + 8]
    jae     .pld
    mov     edi, [rsi + rax]
    call    elem_at
    cmp     rax, r10
    jne     .pld
    inc     r8
    jmp     .pa
.pm:
    inc     r9d
    jmp     .pl
.pld:
    xor     r8d, r8d                            ; never end the part inside a character class
.tr:
    cmp     r8, r14
    jae     .trd
    mov     rax, r8
    shl     rax, 4
    mov     edi, [rsi + rax]
    mov     r11d, [rsi + rax + 4]
.tl:
    test    r9d, r9d
    jz      .tn
    lea     edx, [r11 + r9]
    call    elem_at
    cmp     eax, T_CHAR_ALT
    je      .td
    cmp     eax, T_RNG
    jne     .tn
.td:
    dec     r9d
    jmp     .tl
.tn:
    inc     r8
    jmp     .tr
.trd:
    test    r9d, r9d
    jz      .next
    mov     rax, [r15 + G_N_RULES]              ; the rests: a new rule, the next id
    cmp     rax, [r15 + G_RULES_CAP]
    jae     capacity_error
    mov     [lf_sid], rax
    mov     rax, [r15 + G_N_ELEMS]
    mov     [lf_soff], rax
    xor     r8d, r8d
.sb:
    cmp     r8, r14
    jae     .sbd
    test    r8, r8
    jz      .s0
    mov     eax, T_ALT
    call    pool_push
.s0:
    mov     rax, r8
    shl     rax, 4
    mov     ecx, [rsi + rax + 4]
    add     ecx, r9d
    mov     r10d, [rsi + rax + 8]
    mov     r11d, [rsi + rax]
.sj:
    cmp     ecx, r10d
    jae     .sn
    mov     edi, r11d
    mov     edx, ecx
    call    elem_at
    call    pool_push
    inc     ecx
    jmp     .sj
.sn:
    inc     r8
    jmp     .sb
.sbd:
    xor     eax, eax                            ; END
    call    pool_push
    mov     rax, [r15 + G_N_ELEMS]              ; rule ri: the first part, then the new rule
    mov     [lf_noff], rax
    mov     r11d, [rsi]
    mov     ecx, [rsi + 4]
    lea     r10d, [rcx + r9]
.nb:
    cmp     ecx, r10d
    jae     .nr
    mov     edi, r11d
    mov     edx, ecx
    call    elem_at
    call    pool_push
    inc     ecx
    jmp     .nb
.nr:
    mov     rax, [lf_sid]
    shl     rax, 32
    or      rax, T_REF
    call    pool_push
    xor     eax, eax
    call    pool_push
    mov     rdx, [r15 + G_RULES]
    mov     rax, [lf_sid]
    mov     ecx, [lf_soff]
    mov     [rdx + rax * 8], ecx
    mov     ecx, [lf_noff]
    sub     ecx, [lf_soff]
    mov     [rdx + rax * 8 + 4], ecx
    inc     rax
    mov     [r15 + G_N_RULES], rax
    mov     ecx, [lf_noff]
    mov     [rdx + r12 * 8], ecx
    mov     rax, [r15 + G_N_ELEMS]
    sub     eax, ecx
    mov     [rdx + r12 * 8 + 4], eax
    mov     byte [lf_changed], 1
.next:
    inc     r12
    jmp     .ri
.passend:
    cmp     byte [lf_changed], 0
    jne     .pass
    ret

; refused (5) if a rule reaches itself before a character; three byte arrays in the tmp area: visited,
; in progress, may be empty
left_recursion:
    mov     rcx, [r15 + G_N_RULES]
    lea     rax, [rcx * 3]
    mov     rdx, [r15 + G_TMP_CAP]
    shl     rdx, 3
    cmp     rax, rdx
    ja      capacity_error
    mov     rdi, [r15 + G_TMP]
    mov     rcx, rax
    xor     eax, eax
    rep     stosb
    xor     ebx, ebx
.i:
    cmp     rbx, [r15 + G_N_RULES]
    jae     .ok
    mov     rax, [r15 + G_TMP]
    cmp     byte [rax + rbx], 0
    jne     .n
    mov     edi, ebx
    xor     esi, esi
    call    lr_rule
    test    eax, eax
    jnz     .found
.n:
    inc     rbx
    jmp     .i
.found:
    mov     eax, 5
    jmp     gbnf_fail
.ok:
    ret

; edi = rule, esi = depth -> eax = 1 if left recursion was found
lr_rule:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 48
    mov     [rbp - 8], rdi                      ; rule
    mov     [rbp - 16], rsi                     ; depth
    mov     r8, [r15 + G_N_RULES]               ; in progress at tmp + n, may be empty at tmp + 2n
    mov     r9, [r15 + G_TMP]
    lea     r10, [r9 + r8]
    cmp     byte [r10 + rdi], 0
    jne     .yes
    cmp     esi, REC_LIMIT
    ja      limit_error
    mov     byte [r10 + rdi], 1
    mov     rax, [r15 + G_RULES]
    mov     ecx, [rax + rdi * 8 + 4]
    mov     eax, [rax + rdi * 8]
    mov     rdx, [r15 + G_ELEMS]
    lea     rdx, [rdx + rax * 8]
    mov     [rbp - 24], rdx                     ; the rule's elements
    mov     [rbp - 32], rcx                     ; their count
    lea     r11, [r10 + r8]                     ; may be empty
    mov     r9d, 1                              ; at the start of an alternate
    xor     eax, eax
.e:
    cmp     eax, ecx
    jae     .ed
    mov     r10d, [rdx + rax * 8]
    cmp     r10d, T_ALT
    ja      .ne
    test    r9d, r9d
    jz      .ns
    mov     byte [r11 + rdi], 1
    jmp     .ed
.ns:
    mov     r9d, 1
    jmp     .en
.ne:
    xor     r9d, r9d
.en:
    inc     eax
    jmp     .e
.ed:
    mov     qword [rbp - 40], 1                 ; recurse into the next reference
    mov     qword [rbp - 48], 0                 ; k
.k:
    mov     rax, [rbp - 48]
    cmp     rax, [rbp - 32]
    jae     .done
    mov     rdx, [rbp - 24]
    mov     r10d, [rdx + rax * 8]
    cmp     r10d, T_REF
    jne     .notref
    cmp     qword [rbp - 40], 0
    je      .stop
    mov     edi, [rdx + rax * 8 + 4]
    mov     rsi, [rbp - 16]
    inc     esi
    call    lr_rule
    test    eax, eax
    jnz     .yes
    mov     rax, [rbp - 48]
    mov     rdx, [rbp - 24]
    mov     edi, [rdx + rax * 8 + 4]
    mov     r8, [r15 + G_N_RULES]
    mov     r9, [r15 + G_TMP]
    lea     r9, [r9 + r8 * 2]
    cmp     byte [r9 + rdi], 0
    jne     .kn
.stop:
    mov     qword [rbp - 40], 0
    jmp     .kn
.notref:
    cmp     r10d, T_ALT
    ja      .stop
    mov     qword [rbp - 40], 1
.kn:
    inc     qword [rbp - 48]
    jmp     .k
.done:
    mov     rdi, [rbp - 8]
    mov     r8, [r15 + G_N_RULES]
    mov     r9, [r15 + G_TMP]
    mov     byte [r9 + rdi], 1                  ; visited
    add     r9, r8
    mov     byte [r9 + rdi], 0                  ; no longer in progress
    xor     eax, eax
    leave
    ret
.yes:
    mov     eax, 1
    leave
    ret

; ============================================================================ the first stacks
; gbnf_stacks(rdi = struct GBNF after gbnf_init) -> rax = 0 or 2 (a table full), 6 (a stack left on a non-terminal):
; the grammar's stacks before the first character, as llama_grammar_init_impl builds them: for each alternate of
; root, a stack holding its first element (none if empty), expanded by llama_grammar_advance_stack (each rule
; reference replaced by each of its alternates, the element after the reference kept below it) until every stack
; ends at a character or token element (or is empty); each stack once.
global gbnf_stacks

section .bss
alignb 8
as_ntodo:   resq 1
as_nseen:   resq 1
dst_list:   resq 1                              ; where advance_stack puts its stacks: the list,
dst_np:     resq 1                              ; the address of its count,
dst_cap:    resq 1                              ; its capacity

%macro DST_STACKS 0                             ; advance_stack into the grammar's stacks
    mov     rax, [r15 + G_STACKS]
    mov     [dst_list], rax
    lea     rax, [r15 + G_N_STACKS]
    mov     [dst_np], rax
    mov     rax, [r15 + G_STACKS_CAP]
    mov     [dst_cap], rax
%endmacro

section .text
gbnf_stacks:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rdi
    xor     eax, eax
    mov     [r15 + G_N_SPOOL], rax
    mov     [r15 + G_N_STACKS], rax
    mov     [r15 + G_PVALUE], rax               ; (and G_PREMAIN: no character split)
    DST_STACKS
    mov     r12d, [r15 + G_ROOT]                ; the root rule's alternates
    xor     r13d, r13d                          ; offset in it
.alt:
    mov     edi, r12d
    mov     edx, r13d
    call    elem_at
    mov     rbx, [r15 + G_N_SPOOL]              ; the stack: [] or [(root, offset)]
    xor     r14d, r14d
    cmp     eax, T_ALT
    jbe     .empty
    mov     rax, r13
    shl     rax, 32
    or      rax, r12
    call    spool_push
    mov     r14d, 1
.empty:
    mov     eax, ebx
    mov     edx, r14d
    call    advance_stack
.scan:                                          ; to the end of this alternate
    mov     edi, r12d
    mov     edx, r13d
    call    elem_at
    cmp     eax, T_ALT
    jbe     .scanned
    inc     r13d
    jmp     .scan
.scanned:
    cmp     eax, T_ALT
    jne     .done
    inc     r13d
    jmp     .alt
.done:
    call    compute_opaque
    xor     eax, eax
    jmp     gbnf_ret

; the token ids any token element names, sorted and merged into ranges (llama_grammar_opaque_tokens)
compute_opaque:
    mov     qword [r15 + G_N_OPQ], 0
    xor     r12d, r12d                          ; rule
.r:
    cmp     r12, [r15 + G_N_RULES]
    jae     .sort
    mov     rax, [r15 + G_RULES]
    mov     ecx, [rax + r12 * 8]
    mov     r13d, [rax + r12 * 8 + 4]
    mov     rbx, [r15 + G_ELEMS]
    lea     rbx, [rbx + rcx * 8]
    xor     ecx, ecx
.e:
    cmp     ecx, r13d
    jae     .rn
    mov     eax, [rbx + rcx * 8]
    cmp     eax, T_TOK
    je      .t
    cmp     eax, T_TOK_NOT
    je      .t
    cmp     eax, T_TOK_ALT
    jne     .en
.t:
    mov     edx, [rbx + rcx * 8 + 4]            ; low
    mov     r8d, edx                            ; high
    lea     eax, [rcx + 1]
    cmp     eax, r13d
    jae     .put
    cmp     dword [rbx + rcx * 8 + 8], T_TOK_RNG
    jne     .put
    mov     r8d, [rbx + rcx * 8 + 12]
.put:
    mov     rax, [r15 + G_N_OPQ]
    cmp     rax, [r15 + G_OPQ_CAP]
    jae     capacity_error
    mov     rdi, [r15 + G_OPQ]
    shl     rdx, 32                             ; key: low << 32 | high, so that sorting keys sorts the pairs
    or      rdx, r8
    mov     [rdi + rax * 8], rdx
    inc     qword [r15 + G_N_OPQ]
.en:
    inc     ecx
    jmp     .e
.rn:
    inc     r12
    jmp     .r
.sort:                                          ; insertion sort of the keys
    mov     rdi, [r15 + G_OPQ]
    mov     rcx, [r15 + G_N_OPQ]
    mov     r8d, 1
.i:
    cmp     r8, rcx
    jae     .merge
    mov     rax, [rdi + r8 * 8]
    mov     r9, r8
.j:
    test    r9, r9
    jz      .ins
    mov     rdx, [rdi + r9 * 8 - 8]
    cmp     rdx, rax
    jbe     .ins
    mov     [rdi + r9 * 8], rdx
    dec     r9
    jmp     .j
.ins:
    mov     [rdi + r9 * 8], rax
    inc     r8
    jmp     .i
.merge:                                         ; into (low, high) pairs, joining overlapping and adjacent ranges
    xor     r8d, r8d                            ; read
    xor     r9d, r9d                            ; written
.m:
    cmp     r8, rcx
    jae     .md
    mov     rax, [rdi + r8 * 8]
    mov     rdx, rax
    shr     rdx, 32                             ; low
    mov     eax, eax                            ; high
    test    r9, r9
    jz      .new
    mov     r10d, [rdi + r9 * 8 - 4]            ; the last range's high
    lea     r11, [r10 + 1]
    cmp     rdx, r11
    ja      .new
    cmp     eax, r10d
    jbe     .mn
    mov     [rdi + r9 * 8 - 4], eax
    jmp     .mn
.new:
    mov     [rdi + r9 * 8], edx
    mov     [rdi + r9 * 8 + 4], eax
    inc     r9
.mn:
    inc     r8
    jmp     .m
.md:
    mov     [r15 + G_N_OPQ], r9
    ret

; rax = an entry (rule | offset << 32) -> appended to the stack pool; uses rdi
spool_push:
    mov     rdi, [r15 + G_N_SPOOL]
    cmp     rdi, [r15 + G_SPOOL_CAP]
    jae     capacity_error
    push    rdi
    shl     rdi, 3
    add     rdi, [r15 + G_SPOOL]
    mov     [rdi], rax
    pop     rdi
    inc     rdi
    mov     [r15 + G_N_SPOOL], rdi
    ret

; rsi = a list of stacks (descriptors), rcx = how many, eax = first entry, edx = length -> rax = 1 if the list holds
; a stack equal to it; keeps rsi, rcx, rdx, rbx, r12-r14
stack_in:
    push    rcx
    push    r8
    push    r9
    push    r10
    push    r11
    mov     r8, [r15 + G_SPOOL]
    lea     r9, [r8 + rax * 8]                  ; the stack's entries
    xor     r10d, r10d
.l:
    cmp     r10, rcx
    jae     .no
    cmp     [rsi + r10 * 8 + 4], edx
    jne     .n
    mov     r11d, [rsi + r10 * 8]
    lea     r11, [r8 + r11 * 8]
    push    rcx
    push    rsi
    push    rdi
    mov     rsi, r9
    mov     rdi, r11
    mov     ecx, edx
    repe    cmpsq                               ; (equal lengths; zero entries compare equal)
    pop     rdi
    pop     rsi
    pop     rcx
    je      .yes
.n:
    inc     r10
    jmp     .l
.yes:
    mov     eax, 1
    jmp     .r
.no:
    xor     eax, eax
.r:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    ret

; the stack at eax (first entry), edx (length) -> every stack it expands to added to the grammar's stacks (each once)
advance_stack:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     qword [as_nseen], 0
    mov     rdi, [r15 + G_TODO]
    mov     [rdi], eax
    mov     [rdi + 4], edx
    mov     qword [as_ntodo], 1
.next:
    mov     rcx, [as_ntodo]
    test    rcx, rcx
    jz      .out
    dec     rcx
    mov     [as_ntodo], rcx
    mov     rdi, [r15 + G_TODO]
    mov     r12d, [rdi + rcx * 8]               ; the stack: first entry
    mov     r13d, [rdi + rcx * 8 + 4]           ;            length
    mov     rsi, [r15 + G_SEEN]
    mov     rcx, [as_nseen]
    mov     eax, r12d
    mov     edx, r13d
    call    stack_in
    test    eax, eax
    jnz     .next
    mov     rcx, [as_nseen]
    cmp     rcx, [r15 + G_SEEN_CAP]
    jae     capacity_error
    mov     rsi, [r15 + G_SEEN]
    mov     [rsi + rcx * 8], r12d
    mov     [rsi + rcx * 8 + 4], r13d
    inc     qword [as_nseen]
    test    r13d, r13d
    jz      .keep
    mov     rax, [r15 + G_SPOOL]                ; its top
    lea     rdx, [r12 + r13 - 1]
    mov     r14, [rax + rdx * 8]                ; (rule | offset << 32)
    mov     edi, r14d
    mov     rdx, r14
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_REF
    je      .ref
    cmp     eax, T_CHAR
    je      .keep
    cmp     eax, T_CHAR_NOT
    je      .keep
    cmp     eax, T_ANY
    je      .keep
    cmp     eax, T_TOK
    je      .keep
    cmp     eax, T_TOK_NOT
    je      .keep
    mov     eax, 6                              ; the fork aborts here
    jmp     gbnf_fail
.keep:                                          ; a stack at a terminal (or empty): kept in the chosen list, once
    mov     rsi, [dst_list]
    mov     rcx, [dst_np]
    mov     rcx, [rcx]
    mov     eax, r12d
    mov     edx, r13d
    call    stack_in
    test    eax, eax
    jnz     .next
    mov     rdi, [dst_np]
    mov     rcx, [rdi]
    cmp     rcx, [dst_cap]
    jae     capacity_error
    mov     rsi, [dst_list]
    mov     [rsi + rcx * 8], r12d
    mov     [rsi + rcx * 8 + 4], r13d
    inc     qword [rdi]
    jmp     .next
.ref:                                           ; rax's high half: the rule named
    shr     rax, 32
    mov     rbx, rax                            ; sub: (rule rbx, offset in [sp+..]) walked over its alternates
    push    0                                   ; the alternate's offset
.ralt:
    mov     rax, [r15 + G_N_SPOOL]              ; next stack: this one without its top ...
    push    rax
    xor     ecx, ecx
.copy:
    lea     edx, [r13 - 1]
    cmp     ecx, edx
    jae     .copied
    mov     rdi, [r15 + G_SPOOL]
    lea     rax, [r12 + rcx]
    mov     rax, [rdi + rax * 8]
    push    rcx
    call    spool_push
    pop     rcx
    inc     ecx
    jmp     .copy
.copied:
    mov     edi, r14d                           ; ... the element after the reference, unless the sequence ends there
    mov     rdx, r14
    shr     rdx, 32
    inc     edx
    call    elem_at
    cmp     eax, T_ALT
    jbe     .noafter
    mov     rax, r14
    mov     rdx, 1
    shl     rdx, 32
    add     rax, rdx
    call    spool_push
.noafter:
    mov     edi, ebx                            ; ... the alternate's first element, unless it is empty
    mov     edx, [rsp + 8]
    call    elem_at
    cmp     eax, T_ALT
    jbe     .nosub
    mov     rax, [rsp + 8]
    shl     rax, 32
    or      rax, rbx
    call    spool_push
.nosub:
    pop     rax                                 ; the new stack's first entry
    mov     rdx, [r15 + G_N_SPOOL]
    sub     rdx, rax
    mov     rcx, [as_ntodo]
    cmp     rcx, [r15 + G_TODO_CAP]
    jae     capacity_error
    mov     rdi, [r15 + G_TODO]
    mov     [rdi + rcx * 8], eax
    mov     [rdi + rcx * 8 + 4], edx
    inc     qword [as_ntodo]
.rscan:                                         ; to the end of the alternate
    mov     edi, ebx
    mov     edx, [rsp]
    call    elem_at
    cmp     eax, T_ALT
    jbe     .rend
    inc     qword [rsp]
    jmp     .rscan
.rend:
    cmp     eax, T_ALT
    jne     .rdone
    inc     qword [rsp]
    jmp     .ralt
.rdone:
    add     rsp, 8
    jmp     .next
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================ accepting text
; gbnf_accept_str(rdi = struct GBNF with stacks, rsi = text, NUL-terminated) -> rax = 0, or 7 if no stack is left (the
; fork throws), 2 a table full, 6 a stack left on a non-terminal. As llama_grammar_accept_str: the text decoded as
; llama_grammar_decode_utf8 does it (continuing a character split across pieces; an invalid byte anywhere means no
; character of this text is taken, and the split state becomes "invalid"), then each character taken in turn
; (llama_grammar_accept: every stack whose top character element matches it loses that element, keeps the element
; after it, and is advanced; stacks topped by a token element are dropped).
global gbnf_accept_str

section .rodata
utf8_len:   db 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4

section .bss
alignb 8
ac_cps:     resq 1                              ; where the decoded characters are (the scratch area)
ac_ncp:     resq 1

section .text
gbnf_accept_str:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rdi
    call    decode_utf8_piece                   ; rsi = text -> characters in the scratch area
    xor     r12d, r12d
.c:
    cmp     r12, [ac_ncp]
    jae     .done
    mov     rax, [ac_cps]
    mov     ebx, [rax + r12 * 4]
    call    accept_chr_all
    inc     r12
    jmp     .c
.done:
    xor     eax, eax
    cmp     qword [r15 + G_N_STACKS], 0
    jne     gbnf_ret
    mov     eax, 7
    jmp     gbnf_ret

; rsi = text -> [ac_cps] / [ac_ncp] the characters to take, G_PVALUE / G_PREMAIN the split state after it
decode_utf8_piece:
    mov     rdi, [r15 + G_SCRATCH]
    mov     [ac_cps], rdi
    xor     r8d, r8d                            ; characters
    mov     r9d, [r15 + G_PVALUE]               ; value
    mov     r10d, [r15 + G_PREMAIN]             ; n_remain
    mov     r11d, r10d                          ; as it came in
.cont:                                          ; the rest of a split character
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .contd
    test    r10d, r10d
    jle     .contd
    mov     ecx, eax
    shr     ecx, 6
    cmp     ecx, 2
    jne     .invalid
    shl     r9d, 6
    and     eax, 0x3f
    add     r9d, eax
    inc     rsi
    dec     r10d
    jmp     .cont
.contd:
    test    r11d, r11d
    jle     .main
    test    r10d, r10d
    jnz     .main
    call    .put
.main:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .end
    mov     ecx, eax
    shr     ecx, 4
    lea     rdx, [utf8_len]
    movzx   r10d, byte [rdx + rcx]
    dec     r10d                                ; n_remain
    js      .invalid
    mov     ecx, 7
    sub     ecx, r10d
    mov     edx, 1
    shl     edx, cl
    dec     edx
    and     eax, edx
    mov     r9d, eax
    inc     rsi
.more:
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .md
    test    r10d, r10d
    jle     .md
    shl     r9d, 6
    and     eax, 0x3f
    add     r9d, eax
    inc     rsi
    dec     r10d
    jmp     .more
.md:
    test    r10d, r10d
    jnz     .main
    call    .put
    jmp     .main
.end:
    mov     [ac_ncp], r8
    mov     [r15 + G_PVALUE], r9d
    mov     [r15 + G_PREMAIN], r10d
    ret
.invalid:                                       ; nothing of this text is taken
    mov     qword [ac_ncp], 0
    mov     dword [r15 + G_PVALUE], 0
    mov     dword [r15 + G_PREMAIN], -1
    ret
.put:
    mov     rax, r8
    shl     rax, 2
    add     rax, 4
    mov     rcx, [r15 + G_SCRATCH_CAP]
    shl     rcx, 3
    cmp     rax, rcx
    ja      capacity_error
    mov     rax, [ac_cps]
    mov     [rax + r8 * 4], r9d
    inc     r8
    ret

; ebx = a character -> the grammar's stacks after it (llama_grammar_accept)
accept_chr_all:
    mov     rcx, [r15 + G_N_STACKS]             ; the stacks so far to the old list; the new list starts empty
    cmp     rcx, [r15 + G_OLD_CAP]
    ja      capacity_error
    push    rcx
    mov     rsi, [r15 + G_STACKS]
    mov     rdi, [r15 + G_OLD]
    rep     movsq
    pop     rbp                                 ; how many
    mov     qword [r15 + G_N_STACKS], 0
    DST_STACKS
    xor     r13d, r13d
.s:
    cmp     r13, rbp
    jae     .r
    mov     rax, [r15 + G_OLD]
    mov     r14d, [rax + r13 * 8]               ; first entry
    mov     ecx, [rax + r13 * 8 + 4]            ; length
    call    accept_chr_one
    inc     r13
    jmp     .s
.r:
    ret

; the stack at r14d (first entry), ecx (length), ebx = a character -> what it becomes, advanced into the chosen list
; (llama_grammar_accept_chr); keeps rbx, rbp, r12, r13
accept_chr_one:
    test    ecx, ecx
    jz      .n                                  ; an empty stack takes no character
    lea     rdx, [r14 + rcx - 1]
    mov     rax, [r15 + G_SPOOL]
    mov     rdx, [rax + rdx * 8]                ; the top (rule | offset << 32)
    push    rcx
    push    rdx
    mov     edi, edx
    shr     rdx, 32
    call    elem_at
    pop     rdx
    pop     rcx
    cmp     eax, T_TOK
    je      .n
    cmp     eax, T_TOK_NOT
    je      .n
    call    match_char                          ; rdx = the top, ebx = the character -> eax = match, rdx = after
    test    eax, eax
    jz      .n
    mov     r8, [r15 + G_N_SPOOL]               ; the new stack: without the top, then the element after it
    push    r8
    push    rdx
    xor     r9d, r9d
.cp:
    lea     eax, [rcx - 1]
    cmp     r9d, eax
    jae     .cpd
    mov     rax, [r15 + G_SPOOL]
    lea     r10, [r14 + r9]
    mov     rax, [rax + r10 * 8]
    push    rcx
    call    spool_push
    pop     rcx
    inc     r9d
    jmp     .cp
.cpd:
    pop     rdx
    mov     edi, edx
    mov     r10, rdx
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_ALT
    jbe     .noafter
    mov     rax, r10
    call    spool_push
.noafter:
    pop     rax                                 ; its first entry
    mov     rdx, [r15 + G_N_SPOOL]
    sub     rdx, rax
    call    advance_stack
.n:
    ret

; rdx = a character element (rule | offset << 32), ebx = a character -> eax = 1 if it matches, rdx = the element after
; the class (llama_grammar_match_char); keeps rcx, rbx
match_char:
    push    rcx
    mov     r8, rdx
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    xor     r11d, r11d                          ; positive: CHAR or CHAR_ANY
    cmp     eax, T_CHAR
    je      .pos
    cmp     eax, T_ANY
    jne     .neg
.pos:
    mov     r11d, 1
.neg:
    xor     r10d, r10d                          ; found
.l:
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at                             ; this element
    mov     r9, rax
    inc     edx
    call    elem_at                             ; the next
    cmp     eax, T_RNG
    jne     .notrng
    mov     rcx, r9
    shr     rcx, 32                             ; low end
    shr     rax, 32                             ; high end
    cmp     ebx, ecx
    jb      .adv2
    cmp     ebx, eax
    ja      .adv2
    mov     r10d, 1
.adv2:
    mov     rax, 2
    jmp     .adv
.notrng:
    cmp     r9d, T_ANY
    jne     .exact
    mov     r10d, 1
    mov     rax, 1
    jmp     .adv
.exact:
    mov     rcx, r9
    shr     rcx, 32
    cmp     ebx, ecx
    jne     .adv1
    mov     r10d, 1
.adv1:
    mov     rax, 1
.adv:
    shl     rax, 32
    add     r8, rax
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_CHAR_ALT
    je      .l
    xor     eax, eax
    cmp     r10d, r11d
    sete    al
    mov     rdx, r8
    pop     rcx
    ret

; ============================================================================ accepting a token
; gbnf_accept_token(rdi = struct GBNF with stacks, esi = the token's id, rdx = its text, NUL-terminated) -> rax = 0,
; or 7 the token refused (the fork throws: its text breaks a split character, or no stack is left), 2, 6. As
; llama_grammar_accept_token: a stack topped by a token element takes the token if its id matches (TOKEN, a range, a
; list; TOKEN_NOT the reverse); any other stack takes the token's characters one by one, unless the token is one the
; grammar names somewhere (opaque: never taken as text); the results, each once, are the new stacks.
global gbnf_accept_token

section .bss
alignb 8
tk_id:      resq 1
tk_opq:     resq 1
tk_nold:    resq 1
tk_ci:      resq 1
tk_ncur:    resq 1
tk_nnxt:    resq 1

section .text
gbnf_accept_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rdi
    mov     [tk_id], rsi
    mov     rsi, rdx
    call    decode_utf8_piece
    cmp     dword [r15 + G_PREMAIN], 0
    jl      .reject
    mov     qword [tk_opq], 0                   ; opaque?
    mov     eax, [tk_id]
    mov     rdi, [r15 + G_OPQ]
    mov     rcx, [r15 + G_N_OPQ]
.o:
    test    rcx, rcx
    jz      .od
    cmp     eax, [rdi]
    jb      .on
    cmp     eax, [rdi + 4]
    ja      .on
    mov     qword [tk_opq], 1
    jmp     .od
.on:
    add     rdi, 8
    dec     rcx
    jmp     .o
.od:
    mov     rcx, [r15 + G_N_STACKS]             ; the stacks so far to the old list
    cmp     rcx, [r15 + G_OLD_CAP]
    ja      capacity_error
    mov     [tk_nold], rcx
    mov     rsi, [r15 + G_STACKS]
    mov     rdi, [r15 + G_OLD]
    rep     movsq
    mov     qword [r15 + G_N_STACKS], 0
    xor     r13d, r13d
.s:
    cmp     r13, [tk_nold]
    jae     .end
    mov     rax, [r15 + G_OLD]
    mov     r14d, [rax + r13 * 8]
    mov     ecx, [rax + r13 * 8 + 4]
    test    ecx, ecx
    jz      .sn                                 ; an empty stack takes nothing
    lea     rdx, [r14 + rcx - 1]
    mov     rax, [r15 + G_SPOOL]
    mov     rdx, [rax + rdx * 8]                ; the top
    push    rcx
    push    rdx
    mov     edi, edx
    shr     rdx, 32
    call    elem_at
    pop     rdx
    pop     rcx
    cmp     eax, T_TOK
    je      .tok
    cmp     eax, T_TOK_NOT
    je      .tok
    cmp     qword [tk_opq], 0
    jne     .sn
    mov     rdi, [r15 + G_CUR]                  ; the characters, one by one, from this stack alone
    mov     [rdi], r14d
    mov     [rdi + 4], ecx
    mov     qword [tk_ncur], 1
    xor     r12d, r12d
.ch:
    cmp     r12, [ac_ncp]
    jae     .chd
    mov     rax, [ac_cps]
    mov     ebx, [rax + r12 * 4]
    mov     qword [tk_nnxt], 0
    mov     rax, [r15 + G_NXT]
    mov     [dst_list], rax
    lea     rax, [tk_nnxt]
    mov     [dst_np], rax
    mov     rax, [r15 + G_NXT_CAP]
    mov     [dst_cap], rax
    mov     qword [tk_ci], 0
.cs:
    mov     rax, [tk_ci]
    cmp     rax, [tk_ncur]
    jae     .csd
    mov     rdx, [r15 + G_CUR]
    mov     r14d, [rdx + rax * 8]
    mov     ecx, [rdx + rax * 8 + 4]
    call    accept_chr_one
    inc     qword [tk_ci]
    jmp     .cs
.csd:
    mov     rcx, [tk_nnxt]                      ; next becomes current
    cmp     rcx, [r15 + G_CUR_CAP]
    ja      capacity_error
    mov     [tk_ncur], rcx
    mov     rsi, [r15 + G_NXT]
    mov     rdi, [r15 + G_CUR]
    rep     movsq
    cmp     qword [tk_ncur], 0
    je      .chd
    inc     r12
    jmp     .ch
.chd:                                           ; the survivors into the new stacks, each once
    mov     qword [tk_ci], 0
.sv:
    mov     rax, [tk_ci]
    cmp     rax, [tk_ncur]
    jae     .sn
    mov     rdx, [r15 + G_CUR]
    mov     r8d, [rdx + rax * 8]
    mov     r9d, [rdx + rax * 8 + 4]
    mov     rsi, [r15 + G_STACKS]
    mov     rcx, [r15 + G_N_STACKS]
    mov     eax, r8d
    mov     edx, r9d
    call    stack_in
    test    eax, eax
    jnz     .svn
    mov     rcx, [r15 + G_N_STACKS]
    cmp     rcx, [r15 + G_STACKS_CAP]
    jae     capacity_error
    mov     rsi, [r15 + G_STACKS]
    mov     [rsi + rcx * 8], r8d
    mov     [rsi + rcx * 8 + 4], r9d
    inc     qword [r15 + G_N_STACKS]
.svn:
    inc     qword [tk_ci]
    jmp     .sv
.tok:                                           ; a token element: the id decides
    call    match_token
    test    eax, eax
    jz      .sn
    DST_STACKS
    mov     r8, [r15 + G_N_SPOOL]
    push    r8
    push    rdx
    xor     r9d, r9d
.cp:
    lea     eax, [rcx - 1]
    cmp     r9d, eax
    jae     .cpd
    mov     rax, [r15 + G_SPOOL]
    lea     r10, [r14 + r9]
    mov     rax, [rax + r10 * 8]
    push    rcx
    call    spool_push
    pop     rcx
    inc     r9d
    jmp     .cp
.cpd:
    pop     rdx
    mov     edi, edx
    mov     r10, rdx
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_ALT
    jbe     .noafter
    mov     rax, r10
    call    spool_push
.noafter:
    pop     rax
    mov     rdx, [r15 + G_N_SPOOL]
    sub     rdx, rax
    call    advance_stack
.sn:
    inc     r13
    jmp     .s
.end:
    xor     eax, eax
    cmp     qword [r15 + G_N_STACKS], 0
    jne     gbnf_ret
.reject:
    mov     eax, 7
    jmp     gbnf_ret

; rdx = a token element (rule | offset << 32), [tk_id] = the token -> eax = 1 if it matches, rdx = the element after
; the set (llama_grammar_match_token); keeps rcx, rbx
match_token:
    push    rcx
    push    rbx
    mov     r8, rdx
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    xor     r11d, r11d
    cmp     eax, T_TOK
    jne     .neg
    mov     r11d, 1
.neg:
    xor     r10d, r10d
    mov     ebx, [tk_id]
.l:
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    mov     r9, rax
    inc     edx
    call    elem_at
    cmp     eax, T_TOK_RNG
    jne     .one
    mov     rcx, r9
    shr     rcx, 32
    shr     rax, 32
    cmp     ebx, ecx
    jb      .a2
    cmp     ebx, eax
    ja      .a2
    mov     r10d, 1
.a2:
    mov     eax, 2
    jmp     .adv
.one:
    mov     rcx, r9
    shr     rcx, 32
    cmp     ebx, ecx
    jne     .a1
    mov     r10d, 1
.a1:
    mov     eax, 1
.adv:
    shl     rax, 32
    add     r8, rax
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_TOK_ALT
    je      .l
    xor     eax, eax
    cmp     r10d, r11d
    sete    al
    mov     rdx, r8
    pop     rbx
    pop     rcx
    ret

; ============================================================================ a split character against a class
; gbnf_match_partial(rdi = struct GBNF, rsi = a character element (rule | offset << 32), edx = the split character's
; bits so far, ecx = its bytes still to come (signed)) -> rax = 1 if some way of finishing it matches the class
; (llama_grammar_match_partial_char: invalid or overlong starts never match; the code points it could become,
; low..high, against each character or range of the class; '.' matches anything)
global gbnf_match_partial

gbnf_match_partial:
    push    rbx
    push    r12
    push    r13
    push    r15
    mov     r15, rdi
    mov     r8, rsi
    xor     eax, eax
    test    ecx, ecx
    js      .ret
    cmp     ecx, 1
    jne     .ok
    cmp     edx, 2
    jb      .ret                                ; a 2-byte start below 0xC2: overlong
.ok:
    imul    ecx, ecx, 6
    mov     r12d, edx
    shl     r12d, cl                            ; low
    mov     r13d, 1
    shl     r13d, cl
    dec     r13d
    or      r13d, r12d                          ; high
    test    r12d, r12d
    jnz     .lowd
    cmp     ecx, 12
    jne     .l3
    mov     r12d, 1 << 11
    jmp     .lowd
.l3:
    cmp     ecx, 18
    jne     .lowd
    mov     r12d, 1 << 16
.lowd:
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    xor     ebx, ebx                            ; positive: CHAR or CHAR_ANY
    cmp     eax, T_CHAR
    je      .pos
    cmp     eax, T_ANY
    jne     .l
.pos:
    mov     ebx, 1
.l:
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    mov     r9, rax
    inc     edx
    call    elem_at
    cmp     eax, T_RNG
    jne     .one
    mov     rcx, r9
    shr     rcx, 32                             ; the range's low end
    shr     rax, 32                             ; its high end
    cmp     ecx, r13d
    ja      .a2
    cmp     r12d, eax
    ja      .a2
    mov     eax, ebx
    jmp     .ret
.a2:
    mov     eax, 2
    jmp     .adv
.one:
    cmp     r9d, T_ANY
    jne     .exact
    mov     eax, 1
    jmp     .ret
.exact:
    mov     rcx, r9
    shr     rcx, 32
    cmp     r12d, ecx
    ja      .a1
    cmp     ecx, r13d
    ja      .a1
    mov     eax, ebx
    jmp     .ret
.a1:
    mov     eax, 1
.adv:
    shl     rax, 32
    add     r8, rax
    mov     edi, r8d
    mov     rdx, r8
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_CHAR_ALT
    je      .l
    xor     eax, eax
    test    ebx, ebx
    sete    al
.ret:
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================ the mask
; gbnf_mask(rdi = struct GBNF with stacks, rsi = a vocabulary: u64 n, u32 offsets[n + 1] into the text, u8 flags[n]
; (bit 0: ends a generation), the text; as four qwords: n, offsets, flags, text; rdx = u8 refused[n], written)
; -> rax = 0, or 2 a table full, 6 a stack left on a non-terminal. As llama_grammar_apply_impl over the whole row: an
; end-of-generation token is refused unless some stack is empty; a token with no text, or whose text starts with a NUL
; byte, is refused; every other token's text is decoded from the grammar's split-character state, and
; llama_grammar_reject_candidates decides: each stack narrows the refusals of the one before, a level per code point
; (a token stack takes a token by id, or after characters only if they used it up; an opaque token is never taken as
; text; a token ending inside a character passes if finishing it could match).
global gbnf_mask

%define VT_N        0
%define VT_OFFS     8
%define VT_FLAGS    16
%define VT_TEXT     24

%define LV_STK      0               ; first descriptor in G_MD
%define LV_NSTK     8
%define LV_I        16
%define LV_CUR      24              ; first index in G_MA
%define LV_NCUR     32
%define LV_REJ      40
%define LV_NREJ     48
%define LV_SPOOL    56              ; the stack pool's size when the level began (given back at its end)
%define LV_SIZE     64

section .bss
alignb 8
mk_vt:      resq 1
mk_out:     resq 1
mk_ncand:   resq 1
mk_atop:    resq 1                  ; G_MA in use
mk_dtop:    resq 1                  ; G_MD in use
mk_nlev:    resq 1
mk_spool0:  resq 1
mk_nstk:    resq 1                  ; advance_stack's count for a new level's stacks
mk_step_r:  resq 1                  ; reject_step: refusals written
mk_step_n:  resq 1                  ;              next written
mk_top:     resq 1                  ;              the stack's top entry
mk_toptype: resq 1

section .text
gbnf_mask:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [err_rsp], rsp
    mov     r15, rdi
    mov     [mk_vt], rsi
    mov     [mk_out], rdx
    mov     rax, [r15 + G_N_SPOOL]
    mov     [mk_spool0], rax
    ; allow end-of-generation if some stack is empty
    xor     ebp, ebp
    mov     rcx, [r15 + G_N_STACKS]
    mov     rdx, [r15 + G_STACKS]
.ae:
    test    rcx, rcx
    jz      .aed
    cmp     dword [rdx + 4], 0
    jne     .aen
    mov     ebp, 1
    jmp     .aed
.aen:
    add     rdx, 8
    dec     rcx
    jmp     .ae
.aed:
    ; the candidates
    xor     r12d, r12d                          ; token id
    xor     r13d, r13d                          ; candidates
    xor     r14d, r14d                          ; code points written
.tok:
    mov     rsi, [mk_vt]
    cmp     r12, [rsi + VT_N]
    jae     .cands_done
    mov     rdi, [mk_out]
    mov     byte [rdi + r12], 0
    mov     rax, [rsi + VT_FLAGS]
    test    byte [rax + r12], 1
    jz      .notend
    test    ebp, ebp
    jnz     .tn                                 ; allowed, and not a grammar candidate
    mov     byte [rdi + r12], 1
    jmp     .tn
.notend:
    mov     rax, [rsi + VT_OFFS]
    mov     ecx, [rax + r12 * 4 + 4]
    mov     edx, [rax + r12 * 4]
    sub     ecx, edx                            ; length
    jz      .refuse
    mov     rax, [rsi + VT_TEXT]
    lea     rsi, [rax + rdx]                    ; the text
    cmp     byte [rsi], 0
    je      .refuse
    ; decode into the code points area
    lea     rax, [r14 + rcx + 1]
    cmp     rax, [r15 + G_MCP_CAP]
    ja      capacity_error
    cmp     r13, [r15 + G_MC_CAP]
    jae     capacity_error
    mov     rdi, [r15 + G_MCP]
    lea     rdi, [rdi + r14 * 4]
    mov     r8d, [r15 + G_PVALUE]
    mov     r9d, [r15 + G_PREMAIN]
    call    decode_cand                         ; -> eax value, edx n_remain, rdi past the 0
    mov     r10, [r15 + G_MC]
    mov     r11, r13
    shl     r11, 4
    add     r10, r11
    mov     r11d, r12d
    push    rax
    push    rdx
    call    is_opaque_id                        ; r12d -> eax 0/1 (keeps r10, r11)
    shl     eax, 31
    or      r11d, eax
    pop     rdx
    pop     rax
    mov     [r10], r11d
    mov     [r10 + 4], r14d
    mov     [r10 + 8], eax
    mov     [r10 + 12], edx
    mov     rax, rdi
    sub     rax, [r15 + G_MCP]
    shr     rax, 2
    mov     r14, rax
    inc     r13
    jmp     .tn
.refuse:
    mov     rdi, [mk_out]
    mov     byte [rdi + r12], 1
.tn:
    inc     r12
    jmp     .tok
.cands_done:
    mov     [mk_ncand], r13
    call    reject_candidates
    ; the refused candidates (level 0's list) into the output
    mov     rax, [r15 + G_ML]
    mov     rcx, [rax + LV_NCUR]
    mov     rdx, [rax + LV_CUR]
    mov     rsi, [r15 + G_MA]
    lea     rsi, [rsi + rdx * 4]
    mov     rdi, [mk_out]
.out:
    test    rcx, rcx
    jz      .done
    mov     eax, [rsi]
    shl     rax, 4
    add     rax, [r15 + G_MC]
    mov     eax, [rax]
    and     eax, 0x7fffffff
    mov     byte [rdi + rax], 1
    add     rsi, 4
    dec     rcx
    jmp     .out
.done:
    mov     rax, [mk_spool0]                    ; the mask's stacks are given back
    mov     [r15 + G_N_SPOOL], rax
    xor     eax, eax
    jmp     gbnf_ret

; r12d = a token id -> eax = 1 if the grammar names it (opaque); keeps everything else but rcx, rdx
is_opaque_id:
    xor     eax, eax
    mov     rdx, [r15 + G_OPQ]
    mov     rcx, [r15 + G_N_OPQ]
.l:
    test    rcx, rcx
    jz      .r
    cmp     r12d, [rdx]
    jb      .n
    cmp     r12d, [rdx + 4]
    ja      .n
    mov     eax, 1
    ret
.n:
    add     rdx, 8
    dec     rcx
    jmp     .l
.r:
    ret

; rsi = text, ecx = its length (it also ends at a NUL byte), r8d / r9d = the split state before it, rdi = where the
; code points go -> they and a 0 written, rdi past the 0, eax / edx = the split state after (llama_grammar_decode_utf8)
decode_cand:
    push    rbx
    push    rdi                                 ; [rsp]: where this candidate's code points start
    lea     r11, [rsi + rcx]                    ; the end
    mov     ebx, r9d                            ; n_remain as it came in
    mov     eax, r8d                            ; value
    mov     edx, r9d                            ; n_remain
.cont:
    cmp     rsi, r11
    jae     .contd
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .contd
    test    edx, edx
    jle     .contd
    mov     r10d, ecx
    shr     r10d, 6
    cmp     r10d, 2
    jne     .invalid
    shl     eax, 6
    and     ecx, 0x3f
    add     eax, ecx
    inc     rsi
    dec     edx
    jmp     .cont
.contd:
    test    ebx, ebx
    jle     .main
    test    edx, edx
    jnz     .main
    mov     [rdi], eax
    add     rdi, 4
.main:
    cmp     rsi, r11
    jae     .end
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .end
    mov     r10d, ecx
    shr     r10d, 4
    lea     rdx, [utf8_len]
    movzx   edx, byte [rdx + r10]
    dec     edx                                 ; n_remain
    js      .invalid
    push    rcx
    mov     ecx, 7
    sub     ecx, edx
    mov     r10d, 1
    shl     r10d, cl
    dec     r10d
    pop     rcx
    and     ecx, r10d
    mov     eax, ecx
    inc     rsi
.more:
    cmp     rsi, r11
    jae     .md
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .md
    test    edx, edx
    jle     .md
    shl     eax, 6
    and     ecx, 0x3f
    add     eax, ecx
    inc     rsi
    dec     edx
    jmp     .more
.md:
    test    edx, edx
    jnz     .main
    mov     [rdi], eax
    add     rdi, 4
    jmp     .main
.end:
    mov     dword [rdi], 0
    add     rdi, 4
    add     rsp, 8
    pop     rbx
    ret
.invalid:                                       ; nothing but the 0, the state "invalid"
    pop     rdi
    mov     dword [rdi], 0
    add     rdi, 4
    xor     eax, eax
    mov     edx, -1
    pop     rbx
    ret

section .bss
alignb 8
mk_roff:    resq 1                  ; reject_step: where its refusals start in G_MA
mk_noff:    resq 1                  ;              where its next list is written first
mk_smark:   resq 1                  ;              the stack pool before the stack after
mk_depth:   resq 1

section .text
; rdi = destination index, rsi = source index (destination <= source), rcx = how many: u32s moved within G_MA
ma_move:
    push    rsi
    push    rdi
    mov     rax, [r15 + G_MA]
    lea     rdi, [rax + rdi * 4]
    lea     rsi, [rax + rsi * 4]
    rep     movsd
    pop     rdi
    pop     rsi
    ret

; the candidates in [mk_ncand] against the grammar's stacks -> level 0's list (G_ML + LV_CUR / LV_NCUR): the refused
reject_candidates:
    mov     rcx, [r15 + G_N_STACKS]             ; level 0's stacks: the grammar's
    cmp     rcx, [r15 + G_MD_CAP]
    ja      capacity_error
    mov     [mk_dtop], rcx
    mov     rsi, [r15 + G_STACKS]
    mov     rdi, [r15 + G_MD]
    rep     movsq
    mov     rcx, [mk_ncand]                     ; its candidates: all
    lea     rax, [rcx * 3]
    cmp     rax, [r15 + G_MA_CAP]
    ja      capacity_error
    mov     rdi, [r15 + G_MA]
    xor     eax, eax
.all:
    cmp     rax, rcx
    jae     .alld
    mov     [rdi + rax * 4], eax
    inc     rax
    jmp     .all
.alld:
    mov     [mk_atop], rcx
    mov     r12, [r15 + G_ML]
    cmp     qword [r15 + G_ML_CAP], 1
    jb      capacity_error
    mov     qword [r12 + LV_STK], 0
    mov     rax, [r15 + G_N_STACKS]
    mov     [r12 + LV_NSTK], rax
    mov     qword [r12 + LV_I], 0
    mov     qword [r12 + LV_CUR], 0
    mov     [r12 + LV_NCUR], rcx
    mov     qword [r12 + LV_NREJ], 0
    mov     rax, [r15 + G_N_SPOOL]
    mov     [r12 + LV_SPOOL], rax
    mov     qword [mk_nlev], 1
.loop:
    mov     rax, [mk_nlev]
    dec     rax
    shl     rax, 6
    mov     r12, [r15 + G_ML]
    add     r12, rax                            ; the level in progress
    mov     rax, [r12 + LV_I]
    cmp     rax, [r12 + LV_NSTK]
    jae     .finish
    cmp     qword [r12 + LV_NCUR], 0
    je      .finish
    call    reject_step
    test    eax, eax
    jnz     .deeper
    mov     rdi, [r12 + LV_CUR]                 ; this stack is done: its refusals are the list for the next one
    mov     rsi, [mk_roff]
    mov     rcx, [mk_step_r]
    call    ma_move
    mov     rcx, [mk_step_r]
    mov     [r12 + LV_NCUR], rcx
    add     rdi, rcx
    mov     [mk_atop], rdi
    inc     qword [r12 + LV_I]
    jmp     .loop
.deeper:                                        ; the next code point: a level of its own
    mov     rax, [mk_roff]
    mov     [r12 + LV_REJ], rax
    mov     rax, [mk_step_r]
    mov     [r12 + LV_NREJ], rax
    mov     rax, [mk_nlev]
    cmp     rax, [r15 + G_ML_CAP]
    jae     capacity_error
    inc     qword [mk_nlev]
    lea     r13, [r12 + LV_SIZE]
    mov     rax, [mk_dtop]
    mov     [r13 + LV_STK], rax
    mov     rcx, [mk_nstk]
    mov     [r13 + LV_NSTK], rcx
    add     rax, rcx
    mov     [mk_dtop], rax
    mov     qword [r13 + LV_I], 0
    mov     rax, [mk_roff]
    add     rax, [mk_step_r]
    mov     [r13 + LV_CUR], rax
    mov     rcx, [mk_step_n]
    mov     [r13 + LV_NCUR], rcx
    add     rax, rcx
    mov     [mk_atop], rax
    mov     qword [r13 + LV_NREJ], 0
    mov     rax, [mk_smark]
    mov     [r13 + LV_SPOOL], rax
    jmp     .loop
.finish:
    cmp     qword [mk_nlev], 1
    je      .ret
    lea     r13, [r12 - LV_SIZE]                ; the parent: its refusals for this stack and the child's, in its list
    mov     rdi, [r13 + LV_CUR]
    mov     rsi, [r13 + LV_REJ]
    mov     rcx, [r13 + LV_NREJ]
    call    ma_move
    add     rdi, [r13 + LV_NREJ]
    mov     rsi, [r12 + LV_CUR]
    mov     rcx, [r12 + LV_NCUR]
    call    ma_move
    mov     rax, [r13 + LV_NREJ]
    add     rax, [r12 + LV_NCUR]
    mov     [r13 + LV_NCUR], rax
    add     rax, [r13 + LV_CUR]
    mov     [mk_atop], rax
    mov     qword [r13 + LV_NREJ], 0
    mov     rax, [r12 + LV_STK]                 ; the child's stacks given back
    mov     [mk_dtop], rax
    mov     rax, [r12 + LV_SPOOL]
    mov     [r15 + G_N_SPOOL], rax
    dec     qword [mk_nlev]
    inc     qword [r13 + LV_I]
    jmp     .loop
.ret:
    ret

; r12 = the level: its stack LV_I against its candidates at code point depth (nlev - 1) -> refusals at [mk_roff]
; ([mk_step_r] of them) and, when eax = 1, the candidates that go on ([mk_step_n], right after) and the next
; level's stacks (G_MD from [mk_dtop], [mk_nstk] of them); as llama_grammar_reject_step
reject_step:
    mov     rax, [mk_nlev]
    dec     rax
    mov     [mk_depth], rax
    mov     rax, [mk_atop]
    mov     [mk_roff], rax
    add     rax, [r12 + LV_NCUR]
    mov     [mk_noff], rax
    add     rax, [r12 + LV_NCUR]
    cmp     rax, [r15 + G_MA_CAP]
    ja      capacity_error
    mov     qword [mk_step_r], 0
    mov     qword [mk_step_n], 0
    mov     rax, [r12 + LV_STK]
    add     rax, [r12 + LV_I]
    mov     rdx, [r15 + G_MD]
    mov     r14d, [rdx + rax * 8]               ; the stack's first entry
    mov     ebp, [rdx + rax * 8 + 4]            ; its length
    mov     qword [mk_toptype], -1
    test    ebp, ebp
    jz      .scan
    lea     rax, [r14 + rbp - 1]
    mov     rdx, [r15 + G_SPOOL]
    mov     rdx, [rdx + rax * 8]
    mov     [mk_top], rdx
    mov     edi, edx
    shr     rdx, 32
    call    elem_at
    mov     eax, eax
    mov     [mk_toptype], rax
.scan:
    xor     r13d, r13d
.c:
    cmp     r13, [r12 + LV_NCUR]
    jae     .cd
    mov     rax, [r12 + LV_CUR]
    add     rax, r13
    mov     rdx, [r15 + G_MA]
    mov     r8d, [rdx + rax * 4]                ; the candidate's index
    mov     r9, r8
    shl     r9, 4
    add     r9, [r15 + G_MC]                    ; its record
    mov     eax, [r9 + 4]
    add     rax, [mk_depth]
    mov     rdx, [r15 + G_MCP]
    mov     ebx, [rdx + rax * 4]                ; its code point at this depth (0: none left)
    mov     r10d, [r9 + 12]                     ; its split state's n_remain
    mov     rax, [mk_toptype]
    cmp     rax, -1
    je      .empty
    cmp     eax, T_TOK
    je      .tok
    cmp     eax, T_TOK_NOT
    je      .tok
    test    dword [r9], 0x80000000              ; a character element: an opaque token never
    jnz     .rej
    test    ebx, ebx
    jnz     .chr
    test    r10d, r10d
    jz      .cn                                 ; used up, nothing split: taken here
    push    r8
    push    r9
    mov     rdi, r15
    mov     rsi, [mk_top]
    mov     edx, [r9 + 8]
    mov     ecx, r10d
    call    gbnf_match_partial
    pop     r9
    pop     r8
    test    eax, eax
    jz      .rej
    jmp     .cn
.chr:
    push    r8
    mov     rdx, [mk_top]
    call    match_char
    pop     r8
    test    eax, eax
    jz      .rej
    mov     rax, [mk_noff]                      ; goes on to the next code point
    add     rax, [mk_step_n]
    mov     rdx, [r15 + G_MA]
    mov     [rdx + rax * 4], r8d
    inc     qword [mk_step_n]
    jmp     .cn
.empty:                                         ; an empty stack: only a token used up, nothing split
    test    ebx, ebx
    jnz     .rej
    test    r10d, r10d
    jnz     .rej
    jmp     .cn
.tok:
    cmp     qword [mk_depth], 0
    je      .tok0
    test    ebx, ebx                            ; characters took part of it: only if they took all of it
    jnz     .rej
    test    r10d, r10d
    jnz     .rej
    jmp     .cn
.tok0:
    test    r10d, r10d
    js      .rej
    mov     eax, [r9]
    and     eax, 0x7fffffff
    mov     [tk_id], rax
    push    r8
    mov     rdx, [mk_top]
    call    match_token
    pop     r8
    test    eax, eax
    jz      .rej
    jmp     .cn
.rej:
    mov     rax, [mk_roff]
    add     rax, [mk_step_r]
    mov     rdx, [r15 + G_MA]
    mov     [rdx + rax * 4], r8d
    inc     qword [mk_step_r]
.cn:
    inc     r13
    jmp     .c
.cd:
    mov     rax, [mk_toptype]
    cmp     rax, -1
    je      .no
    cmp     eax, T_TOK
    je      .no
    cmp     eax, T_TOK_NOT
    je      .no
    mov     rdi, [mk_roff]                      ; the next list right after the refusals
    add     rdi, [mk_step_r]
    mov     rsi, [mk_noff]
    mov     rcx, [mk_step_n]
    call    ma_move
    mov     rax, [r15 + G_N_SPOOL]              ; the stack after the class: without the top, then the element after
    mov     [mk_smark], rax
    xor     ebx, ebx
    mov     rdx, [mk_top]
    call    match_char                          ; rdx = the element after the class
    mov     r10, rdx
    mov     r8, [r15 + G_N_SPOOL]
    xor     r9d, r9d
.cp:
    lea     eax, [rbp - 1]
    cmp     r9d, eax
    jae     .cpd
    mov     rax, [r15 + G_SPOOL]
    lea     rcx, [r14 + r9]
    mov     rax, [rax + rcx * 8]
    call    spool_push
    inc     r9d
    jmp     .cp
.cpd:
    push    r8
    mov     edi, r10d
    mov     rdx, r10
    shr     rdx, 32
    call    elem_at
    cmp     eax, T_ALT
    jbe     .noafter
    mov     rax, r10
    call    spool_push
.noafter:
    pop     rax                                 ; its first entry
    mov     rdx, [r15 + G_N_SPOOL]
    sub     rdx, rax
    mov     rcx, [mk_dtop]                      ; advanced into the next level's stacks
    mov     rdi, [r15 + G_MD]
    lea     rdi, [rdi + rcx * 8]
    mov     [dst_list], rdi
    mov     qword [mk_nstk], 0
    lea     rdi, [mk_nstk]
    mov     [dst_np], rdi
    mov     rdi, [r15 + G_MD_CAP]
    sub     rdi, rcx
    mov     [dst_cap], rdi
    call    advance_stack
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret
