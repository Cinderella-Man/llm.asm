; ============================================================================
; gp10x_inputs.asm - the host's inputs to a Flash-Next pass, computed on the Celeron exactly as Miner Llama computes
; them (LA58, toward M3; the desk reference is p106/tools/pass_inputs.py and pass_bookkeeping.py, each byte for byte
; Miner Llama's uploads in census r9 and r10; p106/docs/pass_inputs.md).
;
;   gp10x_q3k_rows(rdi = float out[256 * blocks], rsi = Q3_K blocks, edx = blocks) -> void
;       ggml's dequantize_row_q3_K: per 110-byte block hmask[32], qs[64], scales[12], d (half); each value
;       d * (scale - 32) * (q - (hmask bit ? 0 : 4)), two single-precision products as ggml rounds them.
;       A token's embedding: 10 blocks of token_embd's row.
;   gp10x_iq4nl_rows(rdi = float out[32 * blocks], rsi = IQ4_NL blocks, edx = blocks) -> void
;       ggml's dequantize_row_iq4_nl: per 18-byte block d (half), qs[16]; values d * kvalues[qs & 15] then
;       d * kvalues[qs >> 4]. A token's n-gram rows: 16 rows of 5 blocks (gp10x_ple_rows gives the rows).
;   gp10x_pass_small(rdi = PS state, esi = first position s, edx = tokens n, rcx = PO out record) -> rax = the
;       k-pool update's floats
;       One sequence fed in order (cells = positions): the M-RoPE positions (int32[4n]), the cache rows (int64[n]),
;       the pool ranges (int32[2n]) and kpool_upd (float): the pool tables' rows that changed since the last call,
;       padded, then k_idxs, tail_idxs, new_pool_idxs, new_pool_rep, new_pool_pos. The state holds the host's copy of
;       the device tables; zeroed, its first call sends every row (as Miner Llama's first pass, the warm-up).
; Needs MXCSR as at process start (no DAZ, no FTZ, round to nearest). No libc.
; ============================================================================
bits 64
default rel

%define KPOOL           4
%define POOL_MAX        32768                   ; the cache's 131,072 cells / kpool, one sequence

; ---- the state (PS), zeroed by the caller before the first pass
%define PS_CAP          0       ; u64: the tables' capacity in rows, kpool_pad(POOL_MAX) = 32,832 (set by the caller)
%define PS_NVALID       8       ; u64: rows the devices hold
%define PS_CELLS        16      ; ptr: int32[cap], each row's cell
%define PS_IDXS         24      ; ptr: int32[cap * 4], each row's members
%define PS_CHANGED      32      ; ptr: uint32[cap], scratch: the rows that changed
%define PS_SIZE         40

; ---- the out record (PO)
%define PO_POS          0       ; ptr: int32[4n]
%define PO_ROWS         8       ; ptr: int64[n]
%define PO_RANGES       16      ; ptr: int32[2n]
%define PO_KPOOL        24      ; ptr: float[(2 + 4) * n_g + 4n + 9 * n_new_g]

global gp10x_q3k_rows, gp10x_iq4nl_rows, gp10x_pass_small

section .rodata
align 16
iq4nl_kv:   dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0

section .text
%include "f16_sse2.inc"

; xmm4 = the half at [rsi + %1] as a float, in lane 0. Clobbers eax, xmm1-xmm3.
%macro HALF 1
    movzx   eax, word [rsi + %1]
    movd    xmm4, eax
    H2F4S   xmm4, xmm1, xmm2, xmm3
%endmacro

gp10x_q3k_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                             ; the block's 16 unpacked scales
    mov     r12d, edx
.blk:
    test    r12d, r12d
    jz      .done
    HALF    108                                 ; xmm4 = d
    mov     eax, [rsi + 96]                     ; the 12 scale bytes as aux[0..2]; tmp = aux[2]
    mov     ecx, [rsi + 100]
    mov     edx, [rsi + 104]
    mov     r8d, eax                            ; aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    shr     r8d, 4
    and     r8d, 0x0f0f0f0f
    mov     r9d, edx
    shr     r9d, 4
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r8d, r9d
    mov     r10d, ecx                           ; aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    shr     r10d, 4
    and     r10d, 0x0f0f0f0f
    mov     r9d, edx
    shr     r9d, 6
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r10d, r9d
    and     eax, 0x0f0f0f0f                     ; aux[0] = (aux[0] & k2) | ((tmp & k1) << 4)
    mov     r9d, edx
    and     r9d, 0x03030303
    shl     r9d, 4
    or      eax, r9d
    and     ecx, 0x0f0f0f0f                     ; aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
    mov     r9d, edx
    shr     r9d, 2
    and     r9d, 0x03030303
    shl     r9d, 4
    or      ecx, r9d
    mov     [rsp], eax
    mov     [rsp + 4], ecx
    mov     [rsp + 8], r8d
    mov     [rsp + 12], r10d
    xor     ebx, ebx                            ; the scale's index
    mov     r13d, 1                             ; the hmask bit
    lea     r14, [rsi + 32]                     ; qs of this 128-value half
    xor     r15d, r15d                          ; the half
.half:
    xor     ecx, ecx                            ; the shift
.j:
    xor     r11d, r11d                          ; values 0-15, then 16-31 of the 32
.grp:
    movsx   eax, byte [rsp + rbx]
    inc     ebx
    sub     eax, 32
    cvtsi2ss xmm5, eax
    mulss   xmm5, xmm4                          ; dl = d * (scale - 32)
    xor     r10d, r10d
.l:
    lea     r9, [r11 + r10]
    movzx   eax, byte [r14 + r9]
    shr     eax, cl
    and     eax, 3
    movzx   edx, byte [rsi + r9]
    test    edx, r13d
    jnz     .high
    sub     eax, 4
.high:
    cvtsi2ss xmm6, eax
    mulss   xmm6, xmm5                          ; dl * (q - h)
    movss   [rdi], xmm6
    add     rdi, 4
    inc     r10d
    cmp     r10d, 16
    jb      .l
    add     r11d, 16
    cmp     r11d, 32
    jb      .grp
    add     ecx, 2
    shl     r13d, 1
    cmp     ecx, 8
    jb      .j
    add     r14, 32
    inc     r15d
    cmp     r15d, 2
    jb      .half
    add     rsi, 110
    dec     r12d
    jmp     .blk
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

gp10x_iq4nl_rows:
    mov     r8d, edx
    lea     r9, [iq4nl_kv]
.blk:
    test    r8d, r8d
    jz      .done
    HALF    0                                   ; xmm4 = d
    xor     ecx, ecx
.lo:
    movzx   eax, byte [rsi + 2 + rcx]
    and     eax, 15
    movss   xmm5, [r9 + rax * 4]
    mulss   xmm5, xmm4
    movss   [rdi + rcx * 4], xmm5
    movzx   eax, byte [rsi + 2 + rcx]
    shr     eax, 4
    movss   xmm5, [r9 + rax * 4]
    mulss   xmm5, xmm4
    movss   [rdi + rcx * 4 + 64], xmm5
    inc     ecx
    cmp     ecx, 16
    jb      .lo
    add     rsi, 18
    add     rdi, 128
    dec     r8d
    jmp     .blk
.done:
    ret

; float out at [r15], advanced: the integer in rax
%macro PUTF 0
    cvtsi2ss xmm0, rax
    movss   [r15], xmm0
    add     r15, 4
%endmacro

gp10x_pass_small:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     rbx, rdi                            ; PS
    mov     r12d, esi                           ; s
    mov     r13d, edx                           ; n
    mov     rbp, rcx                            ; PO
    ; the positions, the cache rows, the pool ranges
    mov     rdi, [rbp + PO_POS]
    mov     r8, [rbp + PO_ROWS]
    mov     r9, [rbp + PO_RANGES]
    xor     ecx, ecx
.pos:
    lea     eax, [r12 + rcx]
    mov     [rdi + rcx * 4], eax
    lea     rdx, [rcx + r13]
    mov     [rdi + rdx * 4], eax
    add     rdx, r13
    mov     [rdi + rdx * 4], eax
    add     rdx, r13
    mov     dword [rdi + rdx * 4], 0
    mov     [r8 + rcx * 8], rax                 ; eax zero-extended: positions are below 2^31
    mov     dword [r9 + rcx * 8], 0
    inc     eax
    shr     eax, 2
    mov     [r9 + rcx * 8 + 4], eax
    inc     ecx
    cmp     ecx, r13d
    jb      .pos
    ; n_pool_real, the tables' rows (kpool_pad), the sentinel n_kv
    lea     eax, [r12 + r13]
    mov     r14d, eax
    shr     r14d, 2                             ; r14 = n_pool_real
    lea     eax, [r14 + 1 + 63]
    and     eax, -64
    mov     ecx, 64
    cmp     eax, ecx
    cmovb   eax, ecx
    mov     [rsp + 0], rax                      ; n_pool
    lea     eax, [r12 + r13 + 255]
    and     eax, -256
    mov     ecx, 256
    cmp     eax, ecx
    cmovb   eax, ecx
    mov     [rsp + 8], rax                      ; sentinel
    ; the rows that changed (kpool_dev_build's put)
    xor     r15d, r15d                          ; changed count
    xor     r10d, r10d                          ; ip
    mov     r11, [rbx + PS_CELLS]
.row:
    cmp     r10, [rsp + 0]
    jae     .rows_done
    cmp     r10d, r14d
    jae     .padrow
    lea     eax, [r10 * 4 + 3]                  ; a complete pool: its last cell, its 4 cells
    lea     ecx, [r10 * 4]
    jmp     .put
.padrow:
    mov     eax, r12d                           ; a padded row: the pass's first cell, the sentinel 4 times
    mov     ecx, [rsp + 8]
.put:
    ; members: m_k = ecx + k for a pool, ecx for a padded row (edx = the step: 1 or 0)
    xor     edx, edx
    cmp     r10d, r14d
    setb    dl
    mov     rsi, [rbx + PS_IDXS]
    lea     rsi, [rsi + r10 * 8]
    lea     rsi, [rsi + r10 * 8]                ; &idxs[ip * 4]
    cmp     r10, [rbx + PS_NVALID]
    jae     .write
    cmp     [r11 + r10 * 4], eax
    jne     .write
    mov     r8d, ecx
    cmp     [rsi], r8d
    jne     .write
    add     r8d, edx
    cmp     [rsi + 4], r8d
    jne     .write
    add     r8d, edx
    cmp     [rsi + 8], r8d
    jne     .write
    add     r8d, edx
    cmp     [rsi + 12], r8d
    jne     .write
    jmp     .row_next
.write:
    mov     [r11 + r10 * 4], eax
    mov     [rsi], ecx
    add     ecx, edx
    mov     [rsi + 4], ecx
    add     ecx, edx
    mov     [rsi + 8], ecx
    add     ecx, edx
    mov     [rsi + 12], ecx
    mov     rsi, [rbx + PS_CHANGED]
    mov     [rsi + r15 * 4], r10d
    inc     r15d
.row_next:
    inc     r10d
    jmp     .row
.rows_done:
    mov     rax, [rsp + 0]
    cmp     rax, [rbx + PS_NVALID]
    jbe     .nv
    mov     [rbx + PS_NVALID], rax
.nv:
    mov     [rsp + 16], r15                     ; n_upd
    mov     eax, r13d                           ; bound = pad(64 + n/4 + 2 + 8, 64)
    shr     eax, 2
    add     eax, 64 + 2 + 8 + 63
    and     eax, -64
    cmp     r15d, eax
    jbe     .ng
    lea     eax, [r15 + 63]
    and     eax, -64
.ng:
    mov     [rsp + 24], rax                     ; n_g
    ; the new pools: those whose last cell 4ip + 3 is at or after s, so ip >= s / 4 (rounded down)
    mov     eax, r12d
    shr     eax, 2
    mov     [rsp + 32], rax                     ; the first new pool
    mov     ecx, r14d
    sub     ecx, eax
    mov     [rsp + 40], rcx                     ; n_new
    mov     eax, r13d                           ; n_new_g = max(n_new, 1, min(n/4 + 1, n_pool - 1, POOL_MAX))
    shr     eax, 2
    inc     eax
    mov     rdx, [rsp + 0]
    dec     edx
    cmp     eax, edx
    cmova   eax, edx
    mov     edx, POOL_MAX
    cmp     eax, edx
    cmova   eax, edx
    mov     edx, 1
    cmp     eax, edx
    cmovb   eax, edx
    cmp     eax, ecx
    cmovb   eax, ecx
    mov     [rsp + 48], rax                     ; n_new_g
    ; kpool_upd: the rows' numbers, cells, members
    mov     r15, [rbp + PO_KPOOL]
    mov     r8, [rbx + PS_CHANGED]
    xor     r10d, r10d
.f_rows:
    cmp     r10, [rsp + 24]
    jae     .f_cells0
    cmp     r10, [rsp + 16]
    jae     .f_rows_pad
    mov     eax, [r8 + r10 * 4]
    jmp     .f_rows_put
.f_rows_pad:
    mov     rax, [rbx + PS_CAP]                 ; cap + (i - n_upd)
    add     rax, r10
    sub     rax, [rsp + 16]
.f_rows_put:
    PUTF
    inc     r10d
    jmp     .f_rows
.f_cells0:
    xor     r10d, r10d
    mov     r11, [rbx + PS_CELLS]
.f_cells:
    cmp     r10, [rsp + 24]
    jae     .f_idx0
    xor     eax, eax
    cmp     r10, [rsp + 16]
    jae     .f_cells_put
    mov     eax, [r8 + r10 * 4]
    mov     eax, [r11 + rax * 4]
.f_cells_put:
    PUTF
    inc     r10d
    jmp     .f_cells
.f_idx0:
    xor     r10d, r10d
    mov     r11, [rbx + PS_IDXS]
.f_idx:
    cmp     r10, [rsp + 24]
    jae     .f_k
    xor     r9d, r9d
.f_idx_k:
    xor     eax, eax
    cmp     r10, [rsp + 16]
    jae     .f_idx_put
    mov     eax, [r8 + r10 * 4]
    lea     rax, [rax * 4 + r9]
    mov     eax, [r11 + rax * 4]
.f_idx_put:
    PUTF
    inc     r9d
    cmp     r9d, KPOOL
    jb      .f_idx_k
    inc     r10d
    jmp     .f_idx
.f_k:
    ; k_idxs: the n cells
    xor     ecx, ecx
.f_k1:
    lea     eax, [r12 + rcx]
    PUTF
    inc     ecx
    cmp     ecx, r13d
    jb      .f_k1
    ; tail_idxs: per token its incomplete pool's cells, newest first, (p + 1) % 4 of them, then the sentinel
    xor     ecx, ecx
.f_t:
    lea     r9d, [r12 + rcx]                    ; p
    lea     r10d, [r9 + 1]
    and     r10d, 3                             ; n_tail
    xor     r11d, r11d
.f_t1:
    mov     rax, [rsp + 8]
    cmp     r11d, r10d
    jae     .f_t_put
    mov     eax, r9d
    sub     eax, r11d
.f_t_put:
    PUTF
    inc     r11d
    cmp     r11d, KPOOL - 1
    jb      .f_t1
    inc     ecx
    cmp     ecx, r13d
    jb      .f_t
    ; new_pool_idxs: each new pool's 4 cells, then the padded entries' cell 4 times
    mov     r9, [rsp + 32]
    xor     r10d, r10d
.f_np:
    cmp     r10, [rsp + 40]
    jae     .f_np_pad0
    lea     rax, [r9 + r10]
    shl     rax, 2
    mov     r11d, KPOOL
.f_np1:
    PUTF
    inc     rax
    dec     r11d
    jnz     .f_np1
    inc     r10d
    jmp     .f_np
.f_np_pad0:
    xor     edx, edx                            ; the padded entries' cells: the lowest that are no pool's last
    mov     [rsp + 56], r15                     ; where they start
.f_np_pad:
    cmp     r10, [rsp + 48]
    jae     .f_rep0
.f_np_skip:
    mov     eax, edx                            ; is edx a rep (4ip + 3, ip < n_pool_real)?
    and     eax, 3
    cmp     eax, 3
    jne     .f_np_take
    mov     eax, edx
    shr     eax, 2
    cmp     eax, r14d
    jae     .f_np_take
    inc     edx
    jmp     .f_np_skip
.f_np_take:
    mov     eax, edx
    mov     r11d, KPOOL
.f_np2:
    PUTF
    dec     r11d
    jnz     .f_np2
    inc     edx
    inc     r10d
    jmp     .f_np_pad
.f_rep0:
    ; new_pool_rep: each new pool's last cell, then the padded entries' cells (read back from their idxs)
    xor     r10d, r10d
.f_rep:
    cmp     r10, [rsp + 48]
    jae     .f_npos0
    cmp     r10, [rsp + 40]
    jae     .f_rep_pad
    lea     rax, [r9 + r10]
    lea     rax, [rax * 4 + 3]
    PUTF
    inc     r10d
    jmp     .f_rep
.f_rep_pad:
    mov     rax, r10
    sub     rax, [rsp + 40]
    shl     rax, 4                              ; 4 floats an entry
    mov     rcx, [rsp + 56]
    movss   xmm0, [rcx + rax]
    movss   [r15], xmm0
    add     r15, 4
    inc     r10d
    jmp     .f_rep
.f_npos0:
    ; new_pool_pos: 4 sections of the new pools' first positions, zeros for the padded entries
    xor     ecx, ecx
.f_npos_s:
    xor     r10d, r10d
.f_npos:
    cmp     r10, [rsp + 48]
    jae     .f_npos_next
    xor     eax, eax
    cmp     r10, [rsp + 40]
    jae     .f_npos_put
    lea     rax, [r9 + r10]
    shl     rax, 2
.f_npos_put:
    PUTF
    inc     r10d
    jmp     .f_npos
.f_npos_next:
    inc     ecx
    cmp     ecx, 4
    jb      .f_npos_s
    mov     rax, r15
    sub     rax, [rbp + PO_KPOOL]
    shr     rax, 2                              ; floats written
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
