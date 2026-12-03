; ============================================================================
; gguf_p106.asm - read a GGUF model split over several files (Flash-Next's Swift file is three: "-00001-of-00003.gguf"
; ...), as Miner Llama's loader does: map every shard read-only, take the metadata from the first, list every tensor
; with its shard, file offset and byte size (from the fork's ggml type table, ggml_types.inc, which knows the Swift
; file's types: Q2_0, Q3_K-Q6_K, IQ4_NL, IQ4_XS, Q4_0, Q5_0, Q8_0, BF16, F16, F32 and the rest).
;
;   gguf_open(rdi = path of the first shard, NUL-terminated) -> rax = 0, or <0:
;       -1 open/map, -2 not GGUF v3, -3 truncated, -4 unknown tensor type or shape, -5 too many tensors/keys/shards,
;       -6 a shard's split.no or count disagrees
;   gguf_find_tensor(rdi = name, NUL-terminated) -> rax = tensor record (GT_*), 0 if none
;   gguf_find_kv(rdi = key, NUL-terminated) -> rax = metadata record (GK_*), 0 if none
;   g_gguf: the model record (GM_*); g_gguf_tensors, g_gguf_kvs: the tables
;
; Strings (names, keys, string values) point into the mapped files: a u64 length then the bytes, as GGUF stores them.
; Only Linux system calls; SSE2 at most. Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

%define SYS_close   3
%define SYS_fstat   5
%define SYS_mmap    9
%define SYS_openat  257
%define AT_FDCWD    -100

%define MAX_SHARDS      16
%define MAX_TENSORS     8192
%define MAX_KVS         1024

; ---- the model record
%define GM_NSHARDS      0       ; u32
%define GM_NTENSORS     4       ; u32
%define GM_NKVS         8       ; u32 (the first shard's)
%define GM_ALIGN        12      ; u32
%define GM_BASE         16      ; u64[MAX_SHARDS]: each shard's mapping
%define GM_SIZE_        (16 + 8 * MAX_SHARDS)   ; u64[MAX_SHARDS]: each shard's bytes
%define GM_DATA         (16 + 16 * MAX_SHARDS)  ; u64[MAX_SHARDS]: each shard's data section offset
%define GM_RECORD       (16 + 24 * MAX_SHARDS)

; ---- a tensor record (80 bytes)
%define GT_NAME         0       ; u64: pointer to the GGUF string (length, bytes)
%define GT_NDIMS        8       ; u32
%define GT_TYPE         12      ; u32
%define GT_NE           16      ; u64[4]
%define GT_SHARD        48      ; u32
%define GT_OFFSET       56      ; u64: from the start of its shard's file
%define GT_BYTES        64      ; u64
%define GT_SIZE         80

; ---- a metadata record (24 bytes)
%define GK_KEY          0       ; u64: pointer to the GGUF string
%define GK_TYPE         8       ; u32: GGUF value type (8 string, 9 array ...)
%define GK_VALUE        16      ; u64: pointer to the value in the mapping
%define GK_SIZE         24

global gguf_open, gguf_find_tensor, gguf_find_kv, g_gguf, g_gguf_tensors, g_gguf_kvs, gguf_willneed

section .rodata
%include "ggml_types.inc"
; bytes of a scalar GGUF value type (0..12; strings and arrays are walked)
gguf_scalar: db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
key_align:   db "general.alignment", 0
key_count:   db "split.count", 0
key_no:      db "split.no", 0

section .bss
alignb 64
g_gguf:         resb GM_RECORD
g_gguf_tensors: resb GT_SIZE * MAX_TENSORS
g_gguf_kvs:     resb GK_SIZE * MAX_KVS
g_path:         resb 4096
g_end:          resq 1                  ; the current shard's end, for bounds checks
g_shard_kvs:    resb GK_SIZE * 64       ; a later shard's own metadata (split.no, split.count ...)

section .text

; ---- bounds: rsi = cursor; NEED n jumps to .trunc (a local label of the caller) when fewer than n bytes remain
; (r11 is its scratch: n may be in any other register)
%macro NEED 1
    mov     r11, [rel g_end]
    sub     r11, rsi
    cmp     r11, %1
    jb      .trunc
%endmacro

; skip_value(rsi = cursor at a value, edx = type) -> rsi past it; rax < 0 if truncated or unknown
skip_value:
    cmp     edx, 12
    ja      .bad
    cmp     edx, 8
    je      .string
    cmp     edx, 9
    je      .array
    lea     rcx, [rel gguf_scalar]
    movzx   ecx, byte [rcx + rdx]
    NEED    rcx
    add     rsi, rcx
    xor     eax, eax
    ret
.string:
    NEED    8
    mov     rcx, [rsi]
    add     rsi, 8
    NEED    rcx
    add     rsi, rcx
    xor     eax, eax
    ret
.array:
    NEED    12
    mov     edx, [rsi]                  ; element type
    mov     r8, [rsi + 4]               ; count
    add     rsi, 12
    cmp     edx, 8
    je      .strings
    cmp     edx, 9
    je      .bad                        ; arrays of arrays: not used by GGUF models
    cmp     edx, 12
    ja      .bad
    lea     rcx, [rel gguf_scalar]
    movzx   ecx, byte [rcx + rdx]
    mov     rax, r8
    mul     rcx
    jc      .trunc
    mov     rcx, rax
    NEED    rcx
    add     rsi, rcx
    xor     eax, eax
    ret
.strings:
    test    r8, r8
    jz      .ok
    NEED    8
    mov     rcx, [rsi]
    add     rsi, 8
    NEED    rcx
    add     rsi, rcx
    dec     r8
    jmp     .strings
.ok:
    xor     eax, eax
    ret
.trunc:
    mov     rax, -3
    ret
.bad:
    mov     rax, -2
    ret

; str_eq(rdi = GGUF string, rsi = NUL-terminated) -> ZF set if equal
str_eq:
    mov     rcx, [rdi]
    lea     rdx, [rdi + 8]
.c:
    test    rcx, rcx
    jz      .end
    mov     al, [rsi]
    test    al, al
    jz      .ne
    cmp     al, [rdx]
    jne     .ne
    inc     rsi
    inc     rdx
    dec     rcx
    jmp     .c
.end:
    cmp     byte [rsi], 0
    ret
.ne:
    or      eax, 1                      ; clears ZF
    ret

; gguf_willneed(rdi = an address in a mapped shard, rsi = bytes): asks the kernel to read them ahead into the page
; cache (madvise MADV_WILLNEED, from the page the address is in). A memory-mapped file read by touching it otherwise
; fills each 4 KiB page fault with a read of its own: 14 MB/s from a rig's USB stick that reads 420 MB/s in large
; reads (rig 2, 2026-12-03). Uses rax, rcx, rdx, rdi, rsi, r11; the result is not checked (it is only a hint).
gguf_willneed:
    mov     rax, rdi
    and     rdi, -4096
    sub     rax, rdi
    add     rsi, rax
    mov     edx, 3                      ; MADV_WILLNEED
    mov     eax, 28                     ; SYS_madvise
    syscall
    ret

; map_shard(edi = shard index; g_path holds its name) -> rax = 0 or <0; fills GM_BASE/GM_SIZE_
map_shard:
    push    rbx
    push    r12
    sub     rsp, 152
    mov     r12d, edi
    mov     edi, AT_FDCWD
    lea     rsi, [rel g_path]
    xor     edx, edx                    ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .fail
    mov     ebx, eax
    mov     edi, eax
    mov     rsi, rsp
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .fail_close
    mov     rsi, [rsp + 48]             ; st_size
    test    rsi, rsi
    jz      .fail_close
    lea     rcx, [rel g_gguf]
    mov     [rcx + GM_SIZE_ + r12 * 8], rsi
    xor     edi, edi
    mov     edx, 1                      ; PROT_READ
    mov     r10d, 2                     ; MAP_PRIVATE
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    cmp     rax, -4096
    ja      .fail
    lea     rcx, [rel g_gguf]
    mov     [rcx + GM_BASE + r12 * 8], rax
    xor     eax, eax
    jmp     .ret
.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.ret:
    add     rsp, 152
    pop     r12
    pop     rbx
    ret

; parse_shard(edi = shard index, rsi = metadata table to fill, edx = its capacity) -> rax = 0 or <0
; records the shard's metadata (into the given table, count in r13d on return) and appends its tensors
parse_shard:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    mov     r12d, edi
    mov     rbp, rsi                    ; metadata table
    mov     r15d, edx                   ; its capacity
    lea     rbx, [rel g_gguf]
    mov     rsi, [rbx + GM_BASE + r12 * 8]
    mov     rax, rsi
    add     rax, [rbx + GM_SIZE_ + r12 * 8]
    mov     [rel g_end], rax
    NEED    24
    cmp     dword [rsi], 0x46554747     ; "GGUF"
    jne     .bad
    cmp     dword [rsi + 4], 3
    jne     .bad
    mov     r14, [rsi + 8]              ; tensors in this shard
    mov     r13, [rsi + 16]             ; metadata entries
    add     rsi, 24
    cmp     r13, r15
    ja      .many
    ; ---- metadata
    xor     ecx, ecx
.kv:
    cmp     rcx, r13
    jae     .kv_done
    push    rcx
    imul    rax, rcx, GK_SIZE
    lea     rdi, [rbp + rax]
    NEED    8
    mov     [rdi + GK_KEY], rsi
    mov     rax, [rsi]
    add     rsi, 8
    NEED    rax
    add     rsi, rax
    NEED    4
    mov     edx, [rsi]
    mov     [rdi + GK_TYPE], edx
    add     rsi, 4
    mov     [rdi + GK_VALUE], rsi
    call    skip_value
    pop     rcx
    test    rax, rax
    js      .ret
    inc     rcx
    jmp     .kv
.kv_done:
    ; alignment (general.alignment, u32; 32 by default), from this shard's own metadata
    mov     dword [rbx + GM_ALIGN], 32
    xor     ecx, ecx
.al:
    cmp     rcx, r13
    jae     .al_done
    imul    rax, rcx, GK_SIZE
    push    rsi
    push    rcx
    mov     rdi, [rbp + rax + GK_KEY]
    lea     rsi, [rel key_align]
    call    str_eq
    pop     rcx
    pop     rsi
    jne     .al_next
    imul    rax, rcx, GK_SIZE
    mov     rdx, [rbp + rax + GK_VALUE]
    mov     eax, [rdx]
    test    eax, eax
    jz      .al_next
    mov     [rbx + GM_ALIGN], eax
.al_next:
    inc     rcx
    jmp     .al
.al_done:
    ; ---- tensor infos
    mov     eax, [rbx + GM_NTENSORS]
    add     rax, r14
    cmp     rax, MAX_TENSORS
    ja      .many
    xor     r15d, r15d                  ; tensors read in this shard
.ti:
    cmp     r15, r14
    jae     .ti_done
    mov     eax, [rbx + GM_NTENSORS]
    imul    rdi, rax, GT_SIZE
    lea     rax, [rel g_gguf_tensors]
    add     rdi, rax
    NEED    8
    mov     [rdi + GT_NAME], rsi
    mov     rax, [rsi]
    add     rsi, 8
    NEED    rax
    add     rsi, rax
    NEED    4
    mov     ecx, [rsi]                  ; n_dims
    add     rsi, 4
    cmp     ecx, 4
    ja      .shape
    test    ecx, ecx
    jz      .shape
    mov     [rdi + GT_NDIMS], ecx
    mov     qword [rdi + GT_NE], 1
    mov     qword [rdi + GT_NE + 8], 1
    mov     qword [rdi + GT_NE + 16], 1
    mov     qword [rdi + GT_NE + 24], 1
    lea     rax, [rcx * 8]
    NEED    rax
    xor     edx, edx
.dims:
    mov     rax, [rsi + rdx * 8]
    mov     [rdi + GT_NE + rdx * 8], rax
    inc     edx
    cmp     edx, ecx
    jb      .dims
    lea     rsi, [rsi + rcx * 8]
    NEED    12
    mov     eax, [rsi]
    mov     [rdi + GT_TYPE], eax
    mov     rax, [rsi + 4]              ; offset from the data section (fixed up below)
    mov     [rdi + GT_OFFSET], rax
    add     rsi, 12
    mov     [rdi + GT_SHARD], r12d
    ; bytes = ne0 / block * type_size * ne1 * ne2 * ne3
    mov     eax, [rdi + GT_TYPE]
    cmp     eax, GGML_TYPE_LIMIT
    jae     .shape
    lea     rcx, [rel ggml_type_traits]
    movzx   r8d, word [rcx + rax * 4]       ; elements per block
    movzx   r9d, word [rcx + rax * 4 + 2]   ; bytes per block
    test    r8d, r8d
    jz      .shape
    mov     rax, [rdi + GT_NE]
    xor     edx, edx
    div     r8
    test    rdx, rdx
    jnz     .shape                      ; a row must be whole blocks
    mul     r9
    jc      .shape
    mul     qword [rdi + GT_NE + 8]
    jc      .shape
    mul     qword [rdi + GT_NE + 16]
    jc      .shape
    mul     qword [rdi + GT_NE + 24]
    jc      .shape
    mov     [rdi + GT_BYTES], rax
    inc     dword [rbx + GM_NTENSORS]
    inc     r15
    jmp     .ti
.ti_done:
    ; the data section starts at the next multiple of the alignment
    mov     rax, rsi
    sub     rax, [rbx + GM_BASE + r12 * 8]
    mov     ecx, [rbx + GM_ALIGN]
    dec     rcx
    add     rax, rcx
    not     rcx
    and     rax, rcx
    mov     [rbx + GM_DATA + r12 * 8], rax
    ; this shard's tensors: offsets from the file start, and inside the file
    mov     ecx, [rbx + GM_NTENSORS]
    sub     rcx, r14
.fix:
    cmp     ecx, [rbx + GM_NTENSORS]
    jae     .ok
    imul    rdi, rcx, GT_SIZE
    lea     rdx, [rel g_gguf_tensors]
    add     rdi, rdx
    mov     rdx, [rdi + GT_OFFSET]
    add     rdx, rax
    mov     [rdi + GT_OFFSET], rdx
    add     rdx, [rdi + GT_BYTES]
    cmp     rdx, [rbx + GM_SIZE_ + r12 * 8]
    ja      .trunc
    inc     ecx
    jmp     .fix
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -2
    jmp     .ret
.trunc:
    mov     rax, -3
    jmp     .ret
.shape:
    mov     rax, -4
    jmp     .ret
.many:
    mov     rax, -5
.ret:
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret

; kv_u32(rdi = metadata table, ecx = entries, rsi = key) -> eax = the value (u16/u32/i32), or -1 if absent
kv_u32:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, ecx
    mov     r13, rsi
    xor     ecx, ecx
.l:
    cmp     ecx, r12d
    jae     .none
    imul    rax, rcx, GK_SIZE
    push    rcx
    mov     rdi, [rbx + rax + GK_KEY]
    mov     rsi, r13
    call    str_eq
    pop     rcx
    je      .found
    inc     ecx
    jmp     .l
.found:
    imul    rax, rcx, GK_SIZE
    mov     rdx, [rbx + rax + GK_VALUE]
    cmp     dword [rbx + rax + GK_TYPE], 2      ; u16
    je      .u16
    mov     eax, [rdx]
    jmp     .ret
.u16:
    movzx   eax, word [rdx]
    jmp     .ret
.none:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

gguf_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    ; the path, and where its "-00001-of-" shard number sits (absent: a single file)
    lea     rbx, [rel g_path]
    xor     ecx, ecx
.cp:
    mov     al, [rdi + rcx]
    mov     [rbx + rcx], al
    test    al, al
    jz      .cp_done
    inc     ecx
    cmp     ecx, 4000
    jb      .cp
    mov     rax, -1
    jmp     .ret
.cp_done:
    mov     r14d, -1                    ; offset of the five digits
    xor     ecx, ecx
.scan:
    cmp     byte [rbx + rcx], 0
    je      .scanned
    cmp     dword [rbx + rcx], '-000'
    jne     .snext
    cmp     dword [rbx + rcx + 4], '01-o'
    jne     .snext
    cmp     byte [rbx + rcx + 8], 'f'
    jne     .snext
    lea     r14d, [rcx + 1]
.snext:
    inc     ecx
    jmp     .scan
.scanned:
    lea     rbp, [rel g_gguf]
    mov     rdi, rbp
    xor     eax, eax
    mov     ecx, GM_RECORD
    rep     stosb
    ; the first shard: all the metadata
    xor     edi, edi
    call    map_shard
    test    rax, rax
    js      .ret
    xor     edi, edi
    lea     rsi, [rel g_gguf_kvs]
    mov     edx, MAX_KVS
    call    parse_shard
    test    rax, rax
    js      .ret
    mov     [rbp + GM_NKVS], r13d
    mov     dword [rbp + GM_NSHARDS], 1
    lea     rdi, [rel g_gguf_kvs]
    mov     ecx, r13d
    lea     rsi, [rel key_count]
    call    kv_u32
    cmp     eax, -1
    je      .ok                         ; not split
    test    r14d, r14d
    js      .split_bad                  ; split, but the name has no shard number
    cmp     eax, MAX_SHARDS
    ja      .many
    mov     r15d, eax                   ; shards
    mov     [rbp + GM_NSHARDS], eax
    mov     r12d, 1
.shard:
    cmp     r12d, r15d
    jae     .ok
    ; the name of shard r12d + 1: five decimal digits at r14d
    lea     eax, [r12 + 1]
    mov     ecx, 4
.digit:
    xor     edx, edx
    mov     r8d, 10
    div     r8d
    add     dl, '0'
    lea     r9, [rel g_path]
    add     r9, r14
    mov     [r9 + rcx], dl
    dec     ecx
    jns     .digit
    mov     edi, r12d
    call    map_shard
    test    rax, rax
    js      .ret
    mov     edi, r12d
    lea     rsi, [rel g_shard_kvs]
    mov     edx, 64
    call    parse_shard
    test    rax, rax
    js      .ret
    lea     rdi, [rel g_shard_kvs]          ; its split.no must be its index, its split.count the same
    mov     ecx, r13d
    lea     rsi, [rel key_no]
    call    kv_u32
    cmp     eax, r12d
    jne     .split_bad
    lea     rdi, [rel g_shard_kvs]
    mov     ecx, r13d
    lea     rsi, [rel key_count]
    call    kv_u32
    cmp     eax, r15d
    jne     .split_bad
    inc     r12d
    jmp     .shard
.ok:
    xor     eax, eax
    jmp     .ret
.many:
    mov     rax, -5
    jmp     .ret
.split_bad:
    mov     rax, -6
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gguf_find_tensor:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    xor     ebx, ebx
.l:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NTENSORS]
    jae     .none
    imul    r13, rbx, GT_SIZE
    lea     rax, [rel g_gguf_tensors]
    add     r13, rax
    mov     rdi, [r13 + GT_NAME]
    mov     rsi, r12
    call    str_eq
    je      .found
    inc     ebx
    jmp     .l
.found:
    mov     rax, r13
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

gguf_find_kv:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    xor     ebx, ebx
.l:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NKVS]
    jae     .none
    imul    r13, rbx, GK_SIZE
    lea     rax, [rel g_gguf_kvs]
    add     r13, rax
    mov     rdi, [r13 + GK_KEY]
    mov     rsi, r12
    call    str_eq
    je      .found
    inc     ebx
    jmp     .l
.found:
    mov     rax, r13
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret
