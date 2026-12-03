; ============================================================================
; gp10x_layer_test.asm - a window of Miner Llama's own launches replayed on one card by the port, against Miner Llama's
; own buffers (LA55's layer replay): the launch list layer_list.py made from a snapshot census (launch_log.c with
; SNAP_DIR: card 0's buffers before the window's first launch and after its last), and the model's weights for that
; card from the file at Miner Llama's offsets (gp10x_load.asm with LD_ONLY). The test allocates each dumped buffer on
; the card, fills it with its "before" dump, runs the window's operations in order (every launch with its census
; parameter block, only the pointers moved to this test's buffers, a wait for idle before each; the copies and fills
; the window made on the card; and before a launch with a peek, the bytes cuBLAS wrote outside the census, from the
; snapshot), then reads every buffer back and compares it with its "after" dump, byte for byte.
;
;   gp10x_layer_test <first GGUF shard> <snapshot folder> [-v]
;
; Prints per buffer "B <index> <bytes> same" or "B <index> <bytes> differs: <words> of its 4-byte words, the first at
; +<offset>: got <hex>, Miner Llama <hex>", then "layer replay: <launches> launches ... every buffer as Miner Llama's"
; (exit 0) or "... <n> buffers differ" (exit 1); exit 2 when a step fails (the step is printed).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%include "layer_list.inc"
%defstr LL_CARD_STR LL_CARD

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern gguf_open, gguf_find_kv, gp10x_load_model, g_ld_base

%define N_CARDS     9
%define STAGING     0x40000                     ; the loader's staging half
%define CHUNK       (16 << 20)                  ; file <-> VRAM chunks
%define GK_VALUE    16
%define MR_SIZE     64
%define MK_BANK0    48
%define SLOT        0x1000                      ; per launch: QMD at +0, bank 0 at +0x100, its release at +0xf00
%define PB_BYTES    0x10000
; the list's records (layer_list.py)
%define OP_KIND     0
%define OP_KIDX     4
%define OP_GX       8
%define OP_SMEM     32
%define OP_BYTES    36
%define OP_NREL     40
%define OP_BLOB     48
%define OP_REL      56
%define OP_VAL      4
%define OP_DREG     8
%define OP_SREG     12
%define OP_W        16                          ; (a 2-D copy: width, height, the source's and destination's pitch)
%define OP_H        20
%define OP_SP       24
%define OP_DP       28
%define OP_DDELTA   32
%define OP_SDELTA   40                          ; (a peek: its file's name)
%define OP_N        48
%define OP_SIZE     64
%define MAX_RUNS    64                          ; runs of differing words printed per buffer
%define MAX_DW      64                          ; differing words printed per buffer, with both values
%define SCRATCH     0x10000                     ; the router checks' output (512 experts x 4 tokens x 4 bytes: 8 KiB)

section .rodata
split:      dd 6.0, 6.0, 6.0, 6.0, 5.0, 6.0, 5.0, 6.0, 3.0, 1.0, 1.0, 1.0
k_blocks:   db "qwen4exp.block_count", 0
s_step:     db "layer replay failed at step ", 0
s_code:     db ", code ", 0
s_b:        db "B ", 0
s_sp:       db " ", 0
s_same:     db " same", 10, 0
s_differs:  db " differs: ", 0
s_words:    db " of its 4-byte words, the first at +", 0
s_got:      db ": got ", 0
s_want:     db ", Miner Llama ", 0
s_nl:       db 10, 0
s_run:      db "  run +", 0
s_to:       db " to +", 0
s_runs:     db "  and more runs (counted up to): ", 0
s_dw:       db "    word +", 0
s_sum1:     db "layer replay: ", 0
s_sum2:     db " launches, ", 0
s_sum3:     db " other operations on card ", LL_CARD_STR, " from Miner Llama's buffers; ", 0
s_allsame:  db "every buffer as Miner Llama's", 10, 0
s_ndiff:    db " buffers differ", 10, 0
s_load:     db "weights for card ", LL_CARD_STR, " loaded: ", 0
s_lbytes:   db " bytes (the census's buffer: ", 0
s_lms:      db " bytes), ", 0
s_ms:       db " ms", 10, 0

section .bss
alignb 16
ld:         resb 176
place:      resd 8192
vaddr:      resq 8192
lp:         resb LP_SIZE
mr:         resb MR_SIZE * LL_NMOD
kix:        resd LL_NKERN                       ; each list kernel's index in its module
reg_va:     resq LL_NREG
argv1:      resq 1
argv2:      resq 1
stage:      resq 1                              ; CHUNK bytes the card reads (file -> VRAM, VRAM -> CPU)
fbuf:       resq 1                              ; CHUNK bytes of the "after" file
cmd:        resq 1                              ; LL_NOPS slots of SLOT bytes
pb:         resq 1                              ; the push buffer, then its semaphore at +PB_BYTES - 0x100
pbcur:      resq 1                              ; where the next method goes
seq:        resq 1
nlaunch:    resq 1
nother:     resq 1
nodd:       resq 1                              ; copies realigned through the host
scratch:    resq 1                              ; the router checks' output on the card
nrouter:    resq 1
c2_spre:    resq 1                              ; a 2-D copy's source offset in its aligned span
c2_dpre:    resq 1                              ; and the destination's
c2_dlen:    resq 1
c2_dbase:   resq 1
ndiff:      resq 1
path:       resb 1024
t_ts:       resq 2
t0:         resq 1

section .text
global _start
_start:
    mov     rax, [rsp]
    cmp     rax, 3
    jb      .usage
    mov     rcx, [rsp + 16]
    mov     [argv1], rcx
    mov     rcx, [rsp + 24]
    mov     [argv2], rcx
    cmp     rax, 4
    jb      .quiet
    mov     rcx, [rsp + 32]
    cmp     word [rcx], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
    and     rsp, -16
    mov     r15d, 1                             ; 1: the model and the card
    mov     rdi, [argv1]
    call    gguf_open
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     edi, LL_CARD                        ; the window's card
    call    gpu_init
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 2: the card's weights, at Miner Llama's offsets
    call    now_ms
    mov     [t0], rax
    lea     rbx, [ld]
    lea     rax, [split]
    mov     [rbx + 0], rax
    mov     dword [rbx + 8], N_CARDS
    lea     rdi, [k_blocks]
    call    gguf_find_kv
    mov     rax, [rax + GK_VALUE]
    mov     eax, [rax]
    mov     [rbx + 12], eax
    mov     dword [rbx + 16], 99
    mov     dword [rbx + 20], STAGING
    lea     rax, [place]
    mov     [rbx + 24], rax
    lea     rax, [vaddr]
    mov     [rbx + 32], rax
    mov     dword [rbx + 168], LL_CARD + 1      ; LD_ONLY: the window's card
    mov     rdi, rbx
    call    gp10x_load_model
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    lea     rdi, [s_load]
    call    sys_write_str
    mov     rdi, [rbx + 40 + LL_CARD * 8]       ; LD_CARD_BYTES[card]: the layout's bytes
    call    sys_print_u64
    lea     rdi, [s_lbytes]
    call    sys_write_str
    mov     rdi, LL_WBYTES                      ; the census's buffer (ggml may round its end up)
    call    sys_print_u64
    lea     rdi, [s_lms]
    call    sys_write_str
    call    now_ms
    sub     rax, [t0]
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [s_ms]
    call    sys_write_str
    inc     r15d                                ; 3: the modules and their kernels
    xor     r12d, r12d
.mod:
    cmp     r12d, LL_NMOD
    jae     .kern
    lea     rax, [ll_mods]
    mov     rdi, [rax + r12 * 8]
    imul    esi, r12d, MR_SIZE
    lea     rax, [mr]
    add     rsi, rax
    call    gp10x_module_load
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    jmp     .mod
.kern:
    xor     r12d, r12d
.kn:
    cmp     r12d, LL_NKERN
    jae     .bufs
    mov     rax, r12
    shl     rax, 4
    lea     rcx, [ll_kern]
    add     rcx, rax
    imul    edi, [rcx], MR_SIZE
    lea     rax, [mr]
    add     rdi, rax
    mov     rsi, [rcx + 8]
    call    gp10x_module_find
    mov     r14, r12
    test    eax, eax
    js      .fail
    lea     rcx, [kix]
    mov     [rcx + r12 * 4], eax
    inc     r12d
    jmp     .kn
.bufs:
    inc     r15d                                ; 4: the buffers, filled with their "before" dumps
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [stage], rax
    mov     edi, CHUNK
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [fbuf], rax
    mov     edi, LL_NOPS * SLOT + SLOT
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [cmd], rax
    mov     edi, PB_BYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [pb], rax
    mov     [pbcur], rax
    push    rax
    mov     edi, SCRATCH
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [scratch], rax
    pop     rax
    mov     qword [rax + PB_BYTES - 0x100], 0
    mov     qword [seq], 0
    xor     r12d, r12d
.ba:
    cmp     r12d, LL_NREG
    jae     .ops
    mov     rax, r12
    shl     rax, 5
    lea     rbx, [ll_reg]
    add     rbx, rax
    mov     rdi, [rbx]
    add     rdi, 0xff                           ; whole 256-byte steps
    and     rdi, -0x100
    xor     esi, esi
    call    gpu_alloc
    mov     r14, r12
    test    rax, rax
    jz      .fail
    lea     rcx, [reg_va]
    mov     [rcx + r12 * 8], rax
    mov     rdi, [rbx + 8]                      ; the before dump
    mov     rsi, rax
    mov     rdx, [rbx]
    call    file_to_vram
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r12d
    jmp     .ba

.ops:
    inc     r15d                                ; 5: the window's operations, in order
    xor     r12d, r12d                          ; op
.op:
    cmp     r12d, LL_NOPS
    jae     .ops_done
    mov     rax, r12
    shl     rax, 6
    lea     rbx, [ll_ops]
    add     rbx, rax
    mov     eax, [rbx + OP_KIND]
    test    eax, eax
    jz      .launch
    cmp     eax, 5
    je      .launch                             ; a router check: a launch, then its output to a file
    call    flush                               ; the launches before it are done
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     qword [nother]
    mov     eax, [rbx + OP_KIND]
    cmp     eax, 1
    je      .copy
    cmp     eax, 2
    je      .peek
    cmp     eax, 4
    je      .copy2d
    ; 3: a fill: the byte value from host memory, by the copy engine
    mov     rdi, [stage]
    mov     eax, [rbx + OP_VAL]
    mov     rcx, [rbx + OP_N]
    cmp     rcx, CHUNK
    ja      .fail
    rep     stosb
    sfence
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     rdi, rax
    mov     rsi, [stage]
    mov     rdx, [rbx + OP_N]
    call    gpu_dma_copy
    jmp     .op_next
.copy:
    mov     edi, [rbx + OP_SREG]
    mov     rsi, [rbx + OP_SDELTA]
    call    reg_addr
    push    rax
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    pop     rsi
    mov     rdi, rax
    mov     rdx, [rbx + OP_N]
    mov     rax, rsi
    or      rax, rdi
    or      rax, rdx
    test    eax, 3
    jnz     .copy_odd
    call    gpu_dma_copy
    jmp     .op_next
.copy_odd:
    ; a source or size not on a 4-byte step (ggml_cpy of a view into an F16 tensor): read the 256-byte-aligned
    ; span around it into host memory, move it down on the CPU, then copy it to the destination from there
    test    edi, 3
    jnz     .fail                               ; (a destination off a 4-byte step is not handled)
    push    rdi                                 ; the destination
    push    rdx                                 ; the bytes
    mov     rax, rsi
    and     rax, -0x100
    push    rsi
    sub     [rsp], rax                          ; [rsp]: the source's offset in the span
    lea     rdx, [rdx + 0xff]
    add     rdx, [rsp]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     rsi, rax
    mov     rdi, [stage]
    call    gpu_dma_copy                        ; the span, card -> host
    pop     rsi
    add     rsi, [stage]
    mov     rdi, [stage]
    mov     rcx, [rsp]
    rep     movsb                               ; down to the buffer's start
    sfence
    pop     rdx
    pop     rdi
    mov     rsi, [stage]
    call    gpu_dma_copy                        ; host -> the destination
    inc     qword [nodd]
    jmp     .op_next
.copy2d:
    ; a 2-D copy (cudaMemcpy2DAsync: h rows of w bytes, the source's rows sp bytes apart, the destination's dp): the
    ; source's span and the destination's, each read 256-byte aligned into host memory (the staging buffer, fbuf), the
    ; rows moved on the CPU, the destination's span written back
    mov     edi, [rbx + OP_SREG]
    mov     rsi, [rbx + OP_SDELTA]
    call    reg_addr
    mov     r13, rax                            ; the source
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     r14, rax                            ; the destination
    mov     eax, [rbx + OP_H]
    dec     eax
    imul    eax, [rbx + OP_SP]
    add     eax, [rbx + OP_W]                   ; the source's span
    mov     rcx, r13
    and     rcx, 0xff
    lea     rdx, [rax + rcx + 0xff]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     [c2_spre], rcx
    mov     rsi, r13
    and     rsi, -0x100
    mov     rdi, [stage]
    call    gpu_dma_copy
    mov     eax, [rbx + OP_H]
    dec     eax
    imul    eax, [rbx + OP_DP]
    add     eax, [rbx + OP_W]                   ; the destination's span
    mov     rcx, r14
    and     rcx, 0xff
    lea     rdx, [rax + rcx + 0xff]
    and     rdx, -0x100
    cmp     rdx, CHUNK
    ja      .fail
    mov     [c2_dpre], rcx
    mov     [c2_dlen], rdx
    mov     rsi, r14
    and     rsi, -0x100
    mov     [c2_dbase], rsi
    mov     rdi, [fbuf]
    call    gpu_dma_copy
    mov     rsi, [stage]
    add     rsi, [c2_spre]
    mov     rdi, [fbuf]
    add     rdi, [c2_dpre]
    mov     r8d, [rbx + OP_H]
.c2row:
    test    r8d, r8d
    jz      .c2done
    push    rsi
    push    rdi
    mov     ecx, [rbx + OP_W]
    rep     movsb
    pop     rdi
    pop     rsi
    mov     eax, [rbx + OP_SP]
    add     rsi, rax
    mov     eax, [rbx + OP_DP]
    add     rdi, rax
    dec     r8d
    jmp     .c2row
.c2done:
    sfence
    mov     rdi, [c2_dbase]
    mov     rsi, [fbuf]
    mov     rdx, [c2_dlen]
    call    gpu_dma_copy
    inc     qword [nodd]
    jmp     .op_next
.peek:
    mov     edi, [rbx + OP_DREG]
    mov     rsi, [rbx + OP_DDELTA]
    call    reg_addr
    mov     rsi, rax
    mov     rdi, [rbx + OP_SDELTA]              ; the peek's file
    mov     rdx, [rbx + OP_N]
    call    file_to_vram
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    jmp     .op_next
.launch:
    inc     qword [nlaunch]
    mov     r13, r12
    shl     r13, 12
    add     r13, [cmd]                          ; the launch's slot
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     eax, [rbx + OP_GX]
    mov     [rsi + LP_GRID_X], eax
    mov     eax, [rbx + OP_GX + 4]
    mov     [rsi + LP_GRID_Y], eax
    mov     eax, [rbx + OP_GX + 8]
    mov     [rsi + LP_GRID_Z], eax
    mov     eax, [rbx + OP_GX + 12]
    mov     [rsi + LP_BLOCK_X], eax
    mov     eax, [rbx + OP_GX + 16]
    mov     [rsi + LP_BLOCK_Y], eax
    mov     eax, [rbx + OP_GX + 20]
    mov     [rsi + LP_BLOCK_Z], eax
    mov     eax, [rbx + OP_SMEM]
    mov     [rsi + LP_SMEM], eax
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [r13 + 0x100]
    mov     [rsi + LP_CB0_VA], rax
    lea     rax, [r13 + 0xf00]
    mov     [rsi + LP_RELEASE0_VA], rax
    mov     dword [rsi + LP_RELEASE0_PAYLOAD], 0x5106
    ; the kernel: its module record and index
    mov     eax, [rbx + OP_KIDX]
    mov     ecx, eax
    shl     rcx, 4
    lea     rdx, [ll_kern]
    imul    r9d, [rdx + rcx], MR_SIZE
    lea     rdx, [mr]
    add     r9, rdx                             ; the module record
    lea     rdx, [kix]
    mov     r10d, [rdx + rax * 4]               ; the kernel's index in it
    push    r9
    push    r10
    mov     rdi, r9
    mov     esi, r10d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    lea     rsi, [lp]
    mov     [rsi + LP_CB0_SIZE], eax
    pop     rdx                                 ; kernel index
    pop     rsi                                 ; module record
    mov     rdi, r13
    lea     rcx, [lp]
    call    gp10x_module_qmd
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    lea     rdi, [r13 + 0x100]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     rdi, [r13 + 0x100 + 0x140]          ; the census's block (pointers zeroed), then its pointers
    mov     rsi, [rbx + OP_BLOB]
    mov     ecx, [rbx + OP_BYTES]
    rep     movsb
    mov     ecx, [rbx + OP_NREL]
    mov     r8, [rbx + OP_REL]
.rel:
    test    ecx, ecx
    jz      .rel_done
    push    rcx
    push    r8
    mov     edi, [r8 + 4]                       ; region (-1: the weights)
    mov     rsi, [r8 + 8]                       ; delta
    call    reg_addr
    pop     r8
    pop     rcx
    mov     edx, [r8]                           ; offset in the block
    mov     [r13 + 0x100 + 0x140 + rdx], rax
    add     r8, 16
    dec     ecx
    jmp     .rel
.rel_done:
    ; wait for the previous launch, then this one
    mov     rdi, [pbcur]
    mov     dword [rdi], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rdi + 4], 0
    add     rdi, 8
    mov     rsi, r13
    call    gp10x_push_launch
    mov     [pbcur], rax
    cmp     dword [rbx + OP_KIND], 5
    je      .router_out
    mov     rcx, [pb]
    sub     rax, rcx
    cmp     rax, PB_BYTES - 0x400
    jb      .op_next
    call    flush                               ; a full push buffer
    mov     r14, rax
    test    rax, rax
    jnz     .fail
.op_next:
    inc     r12d
    jmp     .op
.router_out:
    ; the router check's product (QUEUES LA56) into router_<line>.bin in the snapshot folder
    dec     qword [nlaunch]
    call    flush
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    mov     rdi, [stage]
    mov     rsi, [scratch]
    mov     edx, SCRATCH
    call    gpu_dma_copy
    mov     rax, [nrouter]
    lea     rcx, [ll_rfiles]
    mov     rdi, [rcx + rax * 8]
    inc     qword [nrouter]
    mov     rsi, [stage]
    mov     edx, SCRATCH
    call    write_out
    mov     r14, rax
    test    rax, rax
    js      .fail
    jmp     .op_next
.ops_done:
    call    flush
    mov     r14, rax
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 6: every buffer against its "after" dump
    xor     r12d, r12d
.cmp:
    cmp     r12d, LL_NREG
    jae     .summary
    mov     rax, r12
    shl     rax, 5
    lea     rbx, [ll_reg]
    add     rbx, rax
    lea     rdi, [s_b]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_sp]
    call    sys_write_str
    mov     rdi, [rbx]
    call    sys_print_u64
    mov     rdi, [rbx + 16]                     ; the after dump
    lea     rcx, [reg_va]
    mov     rsi, [rcx + r12 * 8]
    mov     rdx, [rbx]
    call    compare_file
    test    rax, rax
    js      .cmp_fail
    jnz     .cmp_diff
    lea     rdi, [s_same]
    call    sys_write_str
    jmp     .cmp_next
.cmp_fail:
    mov     r14, rax
    jmp     .fail
.cmp_diff:
    inc     qword [ndiff]
    push    rax
    lea     rdi, [s_differs]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [s_words]
    call    sys_write_str
    mov     rdi, [cmp_first]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [cmp_got]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, [cmp_want]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    xor     r13d, r13d                          ; its runs
.runs:
    cmp     r13, [nruns]
    jae     .runs_end
    cmp     r13, MAX_RUNS
    jae     .runs_more
    lea     rdi, [s_run]
    call    sys_write_str
    mov     rax, r13
    shl     rax, 4
    lea     rcx, [runs]
    mov     rdi, [rcx + rax]
    call    sys_print_u64
    lea     rdi, [s_to]
    call    sys_write_str
    mov     rax, r13
    shl     rax, 4
    lea     rcx, [runs]
    mov     rdi, [rcx + rax + 8]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    inc     r13
    jmp     .runs
.runs_more:
    lea     rdi, [s_runs]
    call    sys_write_str
    mov     rdi, [nruns]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
.runs_end:
    xor     r13d, r13d                          ; the first differing words, both values
.dw:
    cmp     r13, [ndw]
    jae     .dw_end
    lea     rdi, [s_dw]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax + 8]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    imul    rax, r13, 24
    lea     rcx, [dws]
    mov     rdi, [rcx + rax + 16]
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    inc     r13
    jmp     .dw
.dw_end:
.cmp_next:
    inc     r12d
    jmp     .cmp
.summary:
    lea     rdi, [s_sum1]
    call    sys_write_str
    mov     rdi, [nlaunch]
    call    sys_print_u64
    lea     rdi, [s_sum2]
    call    sys_write_str
    mov     rdi, [nother]
    call    sys_print_u64
    lea     rdi, [s_sum3]
    call    sys_write_str
    cmp     qword [ndiff], 0
    jne     .some
    lea     rdi, [s_allsame]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.some:
    mov     rdi, [ndiff]
    call    sys_print_u64
    lea     rdi, [s_ndiff]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.usage:
    mov     edi, 2
    jmp     .exit
.fail:
    lea     rdi, [s_step]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [s_code]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 2
.exit:
    mov     eax, 60
    syscall

; flush() -> rax = 0: submit the push buffer's launches with a semaphore release after them, wait for it, start over
; (nothing to do when it is empty); clobbers rcx, rdx, rsi, rdi, r8-r11
flush:
    mov     rdi, [pbcur]
    mov     rax, [pb]
    cmp     rdi, rax
    je      .empty
    inc     qword [seq]
    lea     rsi, [rax + PB_BYTES - 0x100]
    mov     rdx, [seq]
    call    gp10x_push_sem_release
    mov     rdi, [pb]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    mov     rdi, [pb]
    add     rdi, PB_BYTES - 0x100
    mov     rsi, [seq]
    call    gpu_wait_u64
    mov     rax, [pb]
    mov     [pbcur], rax
.empty:
    xor     eax, eax
    ret

; reg_addr(edi = region, -1 the weights, -2 the scratch buffer; rsi = delta) -> rax = the address on the card
reg_addr:
    cmp     edi, -1
    je      .w
    cmp     edi, -2
    je      .s
    lea     rax, [reg_va]
    mov     rax, [rax + rdi * 8]
    add     rax, rsi
    ret
.w:
    lea     rax, [g_ld_base]
    mov     rax, [rax + LL_CARD * 8]
    add     rax, rsi
    ret
.s:
    mov     rax, [scratch]
    add     rax, rsi
    ret

; write_out(rdi = file name in the snapshot folder, rsi = bytes, edx = count) -> rax = 0, or < 0
write_out:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    mov     rbx, rdi
    lea     rdi, [path]
    mov     rsi, [argv2]
.c1:
    mov     al, [rsi]
    test    al, al
    jz      .slash
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .c1
.slash:
    mov     byte [rdi], '/'
    inc     rdi
.c2:
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    test    al, al
    jnz     .c2
    mov     eax, 2                              ; open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644)
    lea     rdi, [path]
    mov     esi, 0x241
    mov     edx, 0o644
    syscall
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     eax, 1                              ; write
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, r13d
    syscall
    push    rax
    mov     eax, 3
    mov     edi, ebx
    syscall
    pop     rax
    cmp     rax, r13
    jne     .short
    xor     eax, eax
    jmp     .ret
.short:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; open_in(rdi = file name in the snapshot folder) -> rax = fd, or < 0
open_in:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [path]
    mov     rsi, [argv2]
.c1:
    mov     al, [rsi]
    test    al, al
    jz      .slash
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .c1
.slash:
    mov     byte [rdi], '/'
    inc     rdi
.c2:
    mov     al, [rbx]
    mov     [rdi], al
    inc     rbx
    inc     rdi
    test    al, al
    jnz     .c2
    mov     eax, 2                              ; open(path, O_RDONLY)
    lea     rdi, [path]
    xor     esi, esi
    xor     edx, edx
    syscall
    pop     rbx
    ret

; read_full(edi = fd, rsi = buffer, rdx = bytes) -> rax = 0, or < 0 (a short file or an error)
read_full:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.r:
    test    r13, r13
    jz      .ok
    xor     eax, eax                            ; read
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    jle     .bad
    add     r12, rax
    sub     r13, rax
    jmp     .r
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; file_to_vram(rdi = file name, rsi = card address, rdx = bytes) -> rax = 0, or < 0; through the staging buffer
file_to_vram:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdx
    call    open_in
    test    rax, rax
    js      .ret
    mov     ebx, eax
.chunk:
    test    r13, r13
    jz      .done
    mov     r14, r13
    cmp     r14, CHUNK
    jbe     .sz
    mov     r14d, CHUNK
.sz:
    mov     edi, ebx
    mov     rsi, [stage]
    mov     rdx, r14
    call    read_full
    test    rax, rax
    js      .close
    mov     rdi, r12
    mov     rsi, [stage]
    mov     rdx, r14
    call    gpu_dma_copy
    add     r12, r14
    sub     r13, r14
    jmp     .chunk
.done:
    xor     eax, eax
.close:
    push    rax
    mov     eax, 3                              ; close
    mov     edi, ebx
    syscall
    pop     rax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; compare_file(rdi = file name, rsi = card address, rdx = bytes) -> rax = 4-byte words that differ (0: the same), or
; < 0 on an error; the first difference's offset and both words in cmp_first, cmp_got, cmp_want
compare_file:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, rsi
    mov     r13, rdx
    xor     r15d, r15d                          ; words that differ
    xor     ebp, ebp                            ; offset of this chunk
    mov     qword [cmp_first], -1
    mov     qword [nruns], 0
    mov     qword [ndw], 0
    call    open_in
    test    rax, rax
    js      .ret
    mov     ebx, eax
.chunk:
    test    r13, r13
    jz      .done
    mov     r14, r13
    cmp     r14, CHUNK
    jbe     .sz
    mov     r14d, CHUNK
.sz:
    mov     rdi, [stage]                        ; the card's bytes
    mov     rsi, r12
    mov     rdx, r14
    call    gpu_dma_copy
    mov     edi, ebx                            ; Miner Llama's
    mov     rsi, [fbuf]
    mov     rdx, r14
    call    read_full
    test    rax, rax
    js      .close
    mov     rsi, [stage]
    mov     rdi, [fbuf]
    xor     ecx, ecx
.w:
    lea     rax, [rcx + 4]
    cmp     rax, r14
    ja      .tail
    mov     eax, [rsi + rcx]
    cmp     eax, [rdi + rcx]
    je      .wn
    inc     r15
    cmp     qword [cmp_first], -1
    jne     .run
    lea     rdx, [rbp + rcx]
    mov     [cmp_first], rdx
    mov     [cmp_got], rax
    mov     edx, [rdi + rcx]
    mov     [cmp_want], rdx
.run:                                           ; the runs of differences (gaps under 256 bytes joined)
    mov     r8, [ndw]                           ; and the first MAX_DW differing words themselves
    cmp     r8, MAX_DW
    jae     .run_r
    imul    r8, r8, 24
    lea     r9, [dws]
    lea     rdx, [rbp + rcx]
    mov     [r9 + r8], rdx
    mov     eax, [rsi + rcx]
    mov     [r9 + r8 + 8], rax
    mov     eax, [rdi + rcx]
    mov     [r9 + r8 + 16], rax
    inc     qword [ndw]
.run_r:
    lea     rdx, [rbp + rcx]
    mov     r8, [nruns]
    test    r8, r8
    jz      .newrun
    cmp     r8, MAX_RUNS
    ja      .wn                                 ; (past the kept runs: counted in nruns only once)
    mov     r9, r8
    dec     r9
    shl     r9, 4
    lea     r10, [runs]
    mov     rax, [r10 + r9 + 8]
    add     rax, 256
    cmp     rdx, rax
    ja      .newrun
    lea     rax, [rdx + 4]
    mov     [r10 + r9 + 8], rax
    jmp     .wn
.newrun:
    inc     qword [nruns]
    cmp     r8, MAX_RUNS
    jae     .wn
    shl     r8, 4
    lea     r10, [runs]
    mov     [r10 + r8], rdx
    lea     rax, [rdx + 4]
    mov     [r10 + r8 + 8], rax
.wn:
    add     rcx, 4
    jmp     .w
.tail:                                          ; (dumps are whole 4-byte words)
    add     r12, r14
    add     rbp, r14
    sub     r13, r14
    jmp     .chunk
.done:
    mov     rax, r15
.close:
    push    rax
    mov     eax, 3
    mov     edi, ebx
    syscall
    pop     rax
.ret:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

now_ms:                                         ; -> rax = CLOCK_MONOTONIC in milliseconds
    mov     eax, 228
    mov     edi, 1
    lea     rsi, [t_ts]
    syscall
    mov     rax, [t_ts]
    imul    rax, rax, 1000
    mov     rcx, rax
    mov     rax, [t_ts + 8]
    xor     edx, edx
    mov     r8d, 1000000
    div     r8
    add     rax, rcx
    ret

section .bss
cmp_first:  resq 1
cmp_got:    resq 1
cmp_want:   resq 1
nruns:      resq 1
runs:       resq 2 * (MAX_RUNS + 1)
ndw:        resq 1
dws:        resq 3 * MAX_DW                     ; offset, the card's word, Miner Llama's
