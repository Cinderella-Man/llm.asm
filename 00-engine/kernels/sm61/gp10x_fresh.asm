; ============================================================================
; gp10x_fresh.asm - the port's own start state for Flash-Next (LA86): each card's buffers as Miner Llama's hold them
; just before a prompt's first pass, made with no file of Miner Llama's run (p106/docs/start_state.md).
;
; What the census found there (census r15, every window-1 "before" dump, p106/tools/launch_census/start_state.py):
; everything the prompt's first pass reads is zero but the sparse attention's pool tables, which hold the rows the
; server's two warm-up passes left (64 rows: cell 0, members 256 x 4); the rest of the dumps' non-zero bytes are the
; warm-up's leftovers, which the pass writes before it reads them (or never touches).
;
;   gp10x_fresh_tables(rdi = PS state, rsi = PO out record, rdx = warm-up passes (dd first position, tokens),
;                      ecx = passes) -> rax = the rows the devices hold
;       The pool tables as the warm-up leaves them on every card: its passes run through gp10x_pass_small on the
;       caller's zeroed state (PS_CAP set; PS_CELLS, PS_IDXS and PS_CHANGED zeroed), whose PS_CELLS (int32[cap]) and
;       PS_IDXS (int32[cap][4]) are then the device tables' first cap rows (gp10x_inputs.asm).
;   gp10x_fresh_fill(rdi = card address, rsi = bytes, rdx = FR record) -> rax = 0, or -1 (a record that cannot hold
;                    the tables)
;       One buffer of the card selected (gpu_select): zeroed by the copy engine, first a block of zeros from the
;       record's staging, then copies within the card's memory from its zeroed start (doubling, at most FR_MAXCOPY a
;       copy); if FR_ROWS is not 0 the buffer is the pool tables and gets PS_CELLS at its start and PS_IDXS at
;       rows * 4 (the devices' int32 [1, rows] and int32 [4, rows] tables: rows = cap + the update's padding rows,
;       which stay zero).
;
;   FR record:  +0 FR_STAGE   staging: card-visible host memory, the same address for the CPU (gpu_alloc with
;                             GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU)
;               +8 FR_SBYTES  its bytes (at least cap * 16 for the tables)
;               +16 FR_PS     the PS state gp10x_fresh_tables filled
;               +24 FR_ROWS   this buffer's table rows (0: not the pool tables)
; No libc. Clobbers the caller-saved registers.
; ============================================================================
bits 64
default rel

; gp10x_inputs.asm's PS state
%define PS_CAP          0
%define PS_NVALID       8
%define PS_CELLS        16
%define PS_IDXS         24

%define FR_STAGE        0
%define FR_SBYTES       8
%define FR_PS           16
%define FR_ROWS         24

%define FR_ZBLK         (1 << 20)               ; the zeros sent from the host
%define FR_MAXCOPY      (64 << 20)              ; one copy within the card at most

extern gp10x_pass_small, gpu_dma_copy
global gp10x_fresh_tables, gp10x_fresh_fill

section .text

gp10x_fresh_tables:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    xor     r15d, r15d
.pass:
    cmp     r15d, r14d
    jae     .done
    mov     rdi, rbx
    mov     esi, [r13 + r15 * 8]                ; first position
    mov     edx, [r13 + r15 * 8 + 4]            ; tokens
    mov     rcx, r12
    call    gp10x_pass_small
    inc     r15d
    jmp     .pass
.done:
    mov     rax, [rbx + PS_NVALID]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

gp10x_fresh_fill:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                            ; the buffer
    mov     r13, rsi                            ; its bytes
    mov     rbx, rdx                            ; the record
    mov     r14, r13                            ; the zeros from the host: min(bytes, staging, FR_ZBLK)
    cmp     r14, [rbx + FR_SBYTES]
    jbe     .z1
    mov     r14, [rbx + FR_SBYTES]
.z1:
    cmp     r14, FR_ZBLK
    jbe     .z2
    mov     r14d, FR_ZBLK
.z2:
    test    r14, r14
    jz      .tables
    mov     rdi, [rbx + FR_STAGE]
    mov     rcx, r14
    xor     eax, eax
    rep     stosb
    mov     rdi, r12
    mov     rsi, [rbx + FR_STAGE]
    mov     rdx, r14
    call    gpu_dma_copy
    mov     r15, r14                            ; zeroed so far
.grow:
    cmp     r15, r13
    jae     .tables
    mov     rdx, r13                            ; n = min(done, bytes - done, FR_MAXCOPY)
    sub     rdx, r15
    cmp     rdx, r15
    jbe     .g1
    mov     rdx, r15
.g1:
    cmp     rdx, FR_MAXCOPY
    jbe     .g2
    mov     edx, FR_MAXCOPY
.g2:
    push    rdx
    lea     rdi, [r12 + r15]
    mov     rsi, r12
    sub     rsp, 8
    call    gpu_dma_copy
    add     rsp, 8
    pop     rdx
    add     r15, rdx
    jmp     .grow
.tables:
    mov     r14, [rbx + FR_ROWS]
    test    r14, r14
    jz      .ok
    mov     r15, [rbx + FR_PS]
    mov     rcx, [r15 + PS_CAP]
    cmp     r14, rcx                            ; rows >= cap, rows * 20 within the buffer, cap * 16 staged
    jb      .bad
    lea     rax, [r14 + r14 * 4]
    shl     rax, 2
    cmp     rax, r13
    ja      .bad
    mov     rax, rcx
    shl     rax, 4
    cmp     rax, [rbx + FR_SBYTES]
    ja      .bad
    mov     rdi, [rbx + FR_STAGE]               ; the rows' cells at the start
    mov     rsi, [r15 + PS_CELLS]
    shl     rcx, 2
    mov     rdx, rcx
    rep     movsb
    mov     rdi, r12
    mov     rsi, [rbx + FR_STAGE]
    call    gpu_dma_copy
    mov     rcx, [r15 + PS_CAP]                 ; their members after the rows' cells
    shl     rcx, 4
    mov     rdx, rcx
    mov     rdi, [rbx + FR_STAGE]
    mov     rsi, [r15 + PS_IDXS]
    rep     movsb
    lea     rdi, [r12 + r14 * 4]
    mov     rsi, [rbx + FR_STAGE]
    call    gpu_dma_copy
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
