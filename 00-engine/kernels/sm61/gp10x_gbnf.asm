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
; tables and their capacities (struct GBNF, 144 bytes).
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
