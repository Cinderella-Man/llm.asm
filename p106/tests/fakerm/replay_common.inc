; ============================================================================
; replay_common.inc - the steps every replay test of LA55 shares, as macros used inside _start (they jump to its
; .fail with r15d the step that failed): REPLAY_START (-v, gpu_init, the module loaded and the census's kernel found by
; its name: r14d its index), VALLOC/HALLOC/TOVRAM (VRAM, host memory the card reads, a copy to VRAM), REPLAY_QMD_PAGE
; (rbx: the QMD, constant bank 0, release, push buffer and semaphore page) and REPLAY_LAUNCH_BEGIN / _END (the launch
; exactly as the census recorded it: grid, block, shared memory and the parameter block, which BEGIN copies into bank 0
; at 0x140 and leaves in r8 for the test to move its pointers; END submits it and waits for its release).
; Needs gp10x_launch.inc, nvrm_gp10x.inc and the replay include (rb_name, rb_block, RB_*) first.
; ============================================================================
extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module

%define MARK        0x7fc0a5a5                  ; a NaN no kernel writes: "not written"
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

%macro REPLAY_START 0
    mov     rax, [rsp]
    cmp     rax, 2
    jb      %%quiet
    mov     rax, [rsp + 16]
    cmp     word [rax], '-v'
    jne     %%quiet
    mov     dword [g_gpu_verbose], 1
%%quiet:
    and     rsp, -16
    mov     r15d, 1
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 2: load the module
    lea     rdi, [test_module]
    lea     rsi, [rp_mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 3: find the census's kernel by its name
    lea     rdi, [rp_mr]
    lea     rsi, [rb_name]
    call    gp10x_module_find
    test    eax, eax
    js      .fail
    mov     r14d, eax
    inc     r15d                                ; 4: buffers
%endmacro

%macro VALLOC 2                                 ; VALLOC var, bytes: VRAM
    mov     edi, %2
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [%1], rax
%endmacro
%macro HALLOC 2                                 ; HALLOC var, bytes: host memory the card reads
    mov     edi, %2
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [%1], rax
%endmacro
%macro TOVRAM 3                                 ; TOVRAM vram var, host var, bytes
    mov     rdi, [%1]
    mov     rsi, [%2]
    mov     edx, %3
    call    gpu_dma_copy
%endmacro
%macro FROMVRAM 3                               ; FROMVRAM host var, vram var, bytes
    mov     rdi, [%1]
    mov     rsi, [%2]
    mov     edx, %3
    call    gpu_dma_copy
%endmacro

%macro REPLAY_QMD_PAGE 0
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
%endmacro

%macro REPLAY_LAUNCH_BEGIN 0
    inc     r15d                                ; 5: the launch, as the census recorded it
    lea     rdi, [rp_lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [rp_lp]
    mov     dword [rsi + LP_GRID_X], RB_GRID_X
    mov     dword [rsi + LP_GRID_Y], RB_GRID_Y
    mov     dword [rsi + LP_GRID_Z], RB_GRID_Z
    mov     dword [rsi + LP_BLOCK_X], RB_BLOCK_X
    mov     dword [rsi + LP_BLOCK_Y], RB_BLOCK_Y
    mov     dword [rsi + LP_BLOCK_Z], RB_BLOCK_Z
    mov     dword [rsi + LP_SMEM], RB_SMEM
    mov     dword [rsi + LP_QMD_VERSION], 0x21
    lea     rax, [rbx + W_CB0]
    mov     [rsi + LP_CB0_VA], rax
    lea     rax, [rbx + W_REL]
    mov     [rsi + LP_RELEASE0_VA], rax
    mov     dword [rsi + LP_RELEASE0_PAYLOAD], 0x5106
    lea     rdi, [rp_mr]
    mov     esi, r14d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    lea     rsi, [rp_lp]
    mov     [rsi + LP_CB0_SIZE], eax
    mov     rdi, rbx
    lea     rsi, [rp_mr]
    mov     edx, r14d
    lea     rcx, [rp_lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .fail
    lea     rdi, [rbx + W_CB0]
    lea     rsi, [rp_lp]
    call    gp10x_fill_cbuf0
    lea     rdi, [rbx + W_CB0 + 0x140]          ; the census's block; the test then moves its pointers through r8
    lea     rsi, [rb_block]
    mov     ecx, RB_BYTES
    rep     movsb
    lea     r8, [rbx + W_CB0 + 0x140]
%endmacro

%macro REPLAY_LAUNCH_END 0
    lea     rdi, [rbx + W_PB]
    mov     rsi, rbx
    call    gp10x_push_launch
    mov     rdi, rax
    lea     rsi, [rbx + W_SEM]
    mov     edx, 1
    call    gp10x_push_sem_release
    lea     rdi, [rbx + W_PB]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_compute
    lea     rdi, [rbx + W_SEM]
    mov     esi, 1
    call    gpu_wait_u64
    cmp     dword [rbx + W_REL], 0x5106
    jne     .fail
    inc     r15d                                ; 6: read back and compare with the CPU
%endmacro

section .bss
alignb 16
rp_mr:      resb 64
rp_lp:      resb LP_SIZE
