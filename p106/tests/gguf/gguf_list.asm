; gguf_list.asm - open a GGUF model (argv[1], its first shard) with gguf_p106.asm and print what it read, for
; gguf_test.py to compare with gguf-py's reader:
;   SHARDS n
;   T name type ndims ne0 ne1 ne2 ne3 shard offset bytes          (every tensor, in file order)
;   K key type value                                              (the first shard's metadata; value: the integer,
;                                                                  the raw bits of a float, the string, or
;                                                                  "A elemtype count" for an array)
; Exit status: 0, or gguf_open's error negated.
bits 64
default rel
extern gguf_open, g_gguf, g_gguf_tensors, g_gguf_kvs

%define GM_NSHARDS 0
%define GM_NTENSORS 4
%define GM_NKVS 8
%define GT_SIZE 80
%define GK_SIZE 24

section .bss
alignb 16
out:    resb 64 << 20
cur:    resq 1

section .text
; put_c(al)
put_c:
    mov     rdx, [rel cur]
    mov     [rdx], al
    inc     qword [rel cur]
    ret
; put_u(rdi = value): decimal
put_u:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    test    rax, rax
    jnz     .d
.o:
    inc     rsi
    lea     rdx, [rsp + 32]
    cmp     rsi, rdx
    jae     .e
    mov     al, [rsi]
    push    rsi
    call    put_c
    pop     rsi
    jmp     .o
.e:
    add     rsp, 32
    ret
; put_s(rdi = GGUF string)
put_s:
    mov     rcx, [rdi]
    lea     rsi, [rdi + 8]
    mov     rdi, [rel cur]
    rep     movsb
    mov     [rel cur], rdi
    ret
; put_z(rdi = NUL-terminated)
put_z:
    mov     al, [rdi]
    test    al, al
    jz      .e
    push    rdi
    call    put_c
    pop     rdi
    inc     rdi
    jmp     put_z
.e:
    ret
%macro SP 0
    mov     al, ' '
    call    put_c
%endmacro
%macro NL 0
    mov     al, 10
    call    put_c
%endmacro

global _start
_start:
    lea     rax, [out]
    mov     [cur], rax
    mov     rdi, [rsp + 16]             ; argv[1]
    call    gguf_open
    test    rax, rax
    jnz     .fail
    lea     rdi, [s_shards]
    call    put_z
    lea     rbx, [g_gguf]
    mov     edi, [rbx + GM_NSHARDS]
    call    put_u
    NL
    xor     r12d, r12d
.t:
    cmp     r12d, [rbx + GM_NTENSORS]
    jae     .kvs
    imul    r13, r12, GT_SIZE
    lea     rax, [g_gguf_tensors]
    add     r13, rax
    mov     al, 'T'
    call    put_c
    SP
    mov     rdi, [r13]
    call    put_s
    SP
    mov     edi, [r13 + 12]
    call    put_u
    SP
    mov     edi, [r13 + 8]
    call    put_u
    xor     r14d, r14d
.ne:
    SP
    mov     rdi, [r13 + 16 + r14 * 8]
    call    put_u
    inc     r14d
    cmp     r14d, 4
    jb      .ne
    SP
    mov     edi, [r13 + 48]
    call    put_u
    SP
    mov     rdi, [r13 + 56]
    call    put_u
    SP
    mov     rdi, [r13 + 64]
    call    put_u
    NL
    inc     r12d
    jmp     .t
.kvs:
    xor     r12d, r12d
.k:
    cmp     r12d, [rbx + GM_NKVS]
    jae     .done
    imul    r13, r12, GK_SIZE
    lea     rax, [g_gguf_kvs]
    add     r13, rax
    mov     al, 'K'
    call    put_c
    SP
    mov     rdi, [r13]
    call    put_s
    SP
    mov     r14d, [r13 + 8]             ; type
    mov     edi, r14d
    call    put_u
    SP
    mov     r15, [r13 + 16]             ; value
    cmp     r14d, 8
    je      .str
    cmp     r14d, 9
    je      .arr
    ; scalars: u8 i8 u16 i16 u32 i32 f32 bool _ _ u64 i64 f64 (signed ones as two's-complement of their width)
    movzx   edi, byte [r15]
    cmp     r14d, 2
    jb      .num
    movzx   edi, word [r15]
    cmp     r14d, 4
    jb      .num
    mov     edi, [r15]
    cmp     r14d, 7
    jb      .num
    movzx   edi, byte [r15]
    je      .num
    mov     rdi, [r15]
.num:
    call    put_u
    NL
    jmp     .knext
.str:
    mov     rdi, r15
    call    put_s
    NL
    jmp     .knext
.arr:
    mov     al, 'A'
    call    put_c
    SP
    mov     edi, [r15]
    call    put_u
    SP
    mov     rdi, [r15 + 4]
    call    put_u
    NL
.knext:
    inc     r12d
    jmp     .k
.done:
    lea     rsi, [out]
    mov     rdx, [cur]
    sub     rdx, rsi
.w:
    test    rdx, rdx
    jz      .exit0
    mov     eax, 1
    mov     edi, 1
    push    rsi
    push    rdx
    syscall
    pop     rdx
    pop     rsi
    test    rax, rax
    jle     .exit0
    add     rsi, rax
    sub     rdx, rax
    jmp     .w
.exit0:
    xor     edi, edi
    jmp     .exit
.fail:
    neg     rax
    mov     rdi, rax
.exit:
    mov     eax, 60
    syscall

section .rodata
s_shards: db "SHARDS ", 0
