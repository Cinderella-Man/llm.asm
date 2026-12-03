; ============================================================================
; gp10x_graph.asm - a card's launch graph: kernels from loaded modules (gp10x_module.asm) set up once, their launch
; descriptors and constant banks kept in VRAM, and per run only the parameters that change patched in before one push
; buffer replays the whole list. The shape of a CUDA graph, which Miner Llama runs (GGML_CUDA_GRAPHS_FORCE=1): the
; host's per-token work is the patches and one GPPut write per card.
;
;   gp10x_graph_build(rdi = GG_* graph) -> rax = 0, or <0 (-1 module or kernel, -2 VRAM, -3 push buffer)
;   gp10x_graph_run(rdi = GG_* graph) -> rax = the semaphore value this run releases when its last kernel is done
;       (wait for it with gpu_wait_u64 on GG_SEM before the next run: one run in flight)
;
; Each node: its QMD (gp10x_module_qmd: registers, barriers, memory, banks 2-4) and its constant bank 0 (the driver
; area from gp10x_fill_cbuf0, then the parameter template) in one 2 KiB slot of a CPU-mapped VRAM arena; the QMD asks
; the card to reload bank 0 (CONSTANT_BUFFER_INVALIDATE_0), since patches change it between runs. The push buffer:
; for each node a launch, then WAIT_FOR_IDLE (the next kernel starts after this one ends, as a stream orders them),
; and at the end a host semaphore release. The graph runs on card GG_CARD. Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

%include "qmd_v02_01.inc"
%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_select, gpu_alloc, gpu_submit_compute, g_gpu_cur
extern gp10x_module_qmd, gp10x_module_kernel, gp10x_fill_cbuf0, gp10x_push_launch, gp10x_push_sem_release

global gp10x_graph_build, gp10x_graph_run

; ---- a node (64 bytes)
%define GN_MODULE       0       ; u64: the loaded module (MR_* record)
%define GN_KERNEL       8       ; u32: kernel index in it
%define GN_GRID         12      ; u32[3]
%define GN_BLOCK        24      ; u32[3]
%define GN_DSMEM        36      ; u32: dynamic shared memory bytes
%define GN_PARAMS       40      ; u64: parameter template (bytes)
%define GN_PARAM_BYTES  48      ; u32
%define GN_NPATCH       52      ; u32
%define GN_PATCHES      56      ; u64: GP_* patches
%define GN_SIZE         64
; ---- a patch (16 bytes): before each run, size bytes from the host variable at source into the parameters at offset
%define GP_OFFSET       0       ; u32: from the start of the parameters
%define GP_BYTES        4       ; u32: 4 or 8
%define GP_SOURCE       8       ; u64
%define GP_SIZE         16
; ---- the graph
%define GG_NODES        0       ; u64: GN_* nodes
%define GG_NNODES       8       ; u32
%define GG_CARD         12      ; u32
%define GG_ARENA        16      ; u64: out: the slots (CPU VA == GPU VA)
%define GG_PB           24      ; u64: out: the push buffer
%define GG_PB_DWORDS    32      ; u32: out
%define GG_SEM          40      ; u64: out: the semaphore (CPU VA == GPU VA)
%define GG_SEQ          48      ; u64: the last value released
%define GG_PAYLOAD      56      ; u64: out: the release's payload word in the push buffer
%define GG_SIZE         64

%define SLOT            2048    ; QMD at +0, constant bank 0 at +256 (bank 0 of Miner Llama's kernels is at most 808 bytes)
%define MK_PARAM_BASE   40
%define MK_BANK0_BYTES  48

section .bss
alignb 16
lp:     resb LP_SIZE

section .text

; QSET-like: set QMD field (dword, shift, width) to 1 in the QMD at rdi
%macro QSET1 3
    or      dword [rdi + %1 * 4], 1 << %2
%endmacro

gp10x_graph_build:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                            ; graph
    mov     edi, [r12 + GG_CARD]
    call    gpu_select
    ; the arena: one slot per node, VRAM mapped for the CPU
    mov     eax, [r12 + GG_NNODES]
    imul    rdi, rax, SLOT
    add     rdi, 0xfff
    and     rdi, -0x1000
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .vram_fail
    mov     [r12 + GG_ARENA], rax
    ; the push buffer: 6 dwords a node (launch 4, wait 2), the release 5, and the semaphore at +0xff00
    mov     eax, [r12 + GG_NNODES]
    imul    rdi, rax, 24
    add     rdi, 0x10000
    add     rdi, 0xfff
    and     rdi, -0x1000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .pb_fail
    mov     [r12 + GG_PB], rax
    mov     eax, [r12 + GG_NNODES]
    imul    rcx, rax, 24
    add     rcx, [r12 + GG_PB]
    add     rcx, 0xff00
    and     rcx, -256
    mov     [r12 + GG_SEM], rcx
    mov     qword [rcx], 0
    mov     qword [r12 + GG_SEQ], 0
    ; the nodes
    mov     r13, [r12 + GG_PB]                  ; push buffer cursor
    xor     r14d, r14d                          ; node index
.node:
    cmp     r14d, [r12 + GG_NNODES]
    jae     .release
    imul    rbx, r14, GN_SIZE
    add     rbx, [r12 + GG_NODES]               ; node
    imul    rbp, r14, SLOT
    add     rbp, [r12 + GG_ARENA]               ; slot: QMD at rbp, bank 0 at rbp + 256
    mov     rdi, [rbx + GN_MODULE]
    mov     esi, [rbx + GN_KERNEL]
    call    gp10x_module_kernel
    test    rax, rax
    jz      .bad
    mov     r15, rax                            ; the kernel's table entry
    ; the LP record: grid, block, dynamic shared memory, bank 0 (the kernel's bank 0 size), no release
    lea     rdi, [rel lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [rel lp]
    mov     eax, [rbx + GN_GRID]
    mov     [rsi + LP_GRID_X], eax
    mov     eax, [rbx + GN_GRID + 4]
    mov     [rsi + LP_GRID_Y], eax
    mov     eax, [rbx + GN_GRID + 8]
    mov     [rsi + LP_GRID_Z], eax
    mov     eax, [rbx + GN_BLOCK]
    mov     [rsi + LP_BLOCK_X], eax
    mov     eax, [rbx + GN_BLOCK + 4]
    mov     [rsi + LP_BLOCK_Y], eax
    mov     eax, [rbx + GN_BLOCK + 8]
    mov     [rsi + LP_BLOCK_Z], eax
    mov     eax, [rbx + GN_DSMEM]
    mov     [rsi + LP_SMEM], eax
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [rbp + 256]
    mov     [rsi + LP_CB0_VA], rax
    mov     eax, [r15 + MK_BANK0_BYTES]
    mov     [rsi + LP_CB0_SIZE], eax
    mov     rdi, rbp
    mov     rsi, [rbx + GN_MODULE]
    mov     edx, [rbx + GN_KERNEL]
    lea     rcx, [rel lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .bad
    mov     rdi, rbp
    QSET1   QMD21_CONSTANT_BUFFER_INVALIDATE_0  ; bank 0 changes between runs: reload it
    ; bank 0: the driver area, then the parameter template
    lea     rdi, [rbp + 256]
    lea     rsi, [rel lp]
    call    gp10x_fill_cbuf0
    mov     eax, [r15 + MK_PARAM_BASE]
    lea     rdi, [rbp + 256 + rax]
    mov     rsi, [rbx + GN_PARAMS]
    mov     ecx, [rbx + GN_PARAM_BYTES]
    rep     movsb
    ; the push buffer: launch, then wait for idle
    mov     rdi, r13
    mov     rsi, rbp
    call    gp10x_push_launch
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1)
    mov     dword [rax + 4], 0
    lea     r13, [rax + 8]
    inc     r14d
    jmp     .node
.release:
    mov     rdi, r13
    mov     rsi, [r12 + GG_SEM]
    xor     edx, edx
    call    gp10x_push_sem_release
    lea     rcx, [rax - 8]                      ; the payload is the release's third data word
    mov     [r12 + GG_PAYLOAD], rcx
    sub     rax, [r12 + GG_PB]
    shr     rax, 2
    mov     [r12 + GG_PB_DWORDS], eax
    sfence
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
    jmp     .ret
.vram_fail:
    mov     rax, -2
    jmp     .ret
.pb_fail:
    mov     rax, -3
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gp10x_graph_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    ; the patches
    xor     r14d, r14d
.node:
    cmp     r14d, [r12 + GG_NNODES]
    jae     .submit
    imul    rbx, r14, GN_SIZE
    add     rbx, [r12 + GG_NODES]
    mov     rdi, [rbx + GN_MODULE]
    mov     esi, [rbx + GN_KERNEL]
    call    gp10x_module_kernel
    mov     ebp, [rax + MK_PARAM_BASE]
    imul    rax, r14, SLOT
    add     rax, [r12 + GG_ARENA]
    lea     rbp, [rax + rbp + 256]              ; this node's parameters in VRAM
    xor     r15d, r15d
.patch:
    cmp     r15d, [rbx + GN_NPATCH]
    jae     .next
    imul    rcx, r15, GP_SIZE
    add     rcx, [rbx + GN_PATCHES]
    mov     edx, [rcx + GP_OFFSET]
    mov     rsi, [rcx + GP_SOURCE]
    cmp     dword [rcx + GP_BYTES], 8
    je      .p8
    mov     eax, [rsi]
    mov     [rbp + rdx], eax
    jmp     .pn
.p8:
    mov     rax, [rsi]
    mov     [rbp + rdx], rax
.pn:
    inc     r15d
    jmp     .patch
.next:
    inc     r14d
    jmp     .node
.submit:
    inc     qword [r12 + GG_SEQ]
    mov     rax, [r12 + GG_SEQ]
    mov     rcx, [r12 + GG_PAYLOAD]
    mov     [rcx], eax
    sfence
    mov     edi, [r12 + GG_CARD]
    call    gpu_select
    mov     rdi, [r12 + GG_PB]
    mov     esi, [r12 + GG_PB_DWORDS]
    call    gpu_submit_compute
    mov     rax, [r12 + GG_SEQ]
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
