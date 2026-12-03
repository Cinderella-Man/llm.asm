; ============================================================================
; gp10x_replay_silu_test.asm - a third launch replayed from the census (LA55): launch 4 of a verify pass on card 0,
; unary_op_kernel<&op_silu, float> (llama-server.51) with the census's 20-byte parameter block (k = 1,280 values; in
; the census x and dst are the same buffer, the op done in place), only x (offset 0) and dst (8) moved to this test's
; two buffers. Inputs uniform in [-8, 8). The CPU: y = x / (1 + expf(-x)), expf as glibc computes it (gp10x_expf), the
; rest in double; each output within 1e-5 of it, relative. -DOP_SIGMOID with launch 15's include
; (-DREPLAY_INC='"<include>"') replays the sigmoid the same way: 1 / (1 + expf(-x)); -DOP_SCALE with launch 3's,
; scale_f32 (in the census 0.25 x + 0 over 1,280 values, in place), every value bit for bit the CPU's float.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU computes x * sigmoid(-x) instead (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_silu_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL != 2 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8
%error "replay_silu_block.inc is not the unary launch this test checks (x at 0, dst at 8)"
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module
extern gp10x_expf

%ifdef OP_SCALE
%define N           RB_W32_24                   ; scale_f32's k
%else
%define N           RB_W32_16                   ; the census's k
%endif
%define NW          16                          ; (an unused third buffer)
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
%ifdef OP_SCALE
s_ok:       db "replay ok: scale_f32 with the census's parameter block, every value bit for bit as the CPU's", 10, 0
%elifdef OP_SIGMOID
s_ok:       db "replay ok: unary_op_kernel<op_sigmoid> with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
%else
s_ok:       db "replay ok: unary_op_kernel<op_silu> with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
%endif
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_ncols:    dq 2560.0
d_one:      dq 1.0
d_tol:      dq 1.0e-5
f_scale:    dd 0x33800000                       ; 2^-24
f_sixteen:  dd 16.0
f_eight:    dd 8.0
f_half:     dd 0.5

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
hx:         resq 1                              ; host copies of x and the weights
hw:         resq 1

section .text
global _start
_start:
    mov     rax, [rsp]
    cmp     rax, 2
    jb      .quiet
    mov     rax, [rsp + 16]
    cmp     word [rax], '-v'
    jne     .quiet
    mov     dword [g_gpu_verbose], 1
.quiet:
    and     rsp, -16
    mov     r15d, 1
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 2: load the module
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 3: find the census's kernel by its name
    lea     rdi, [mr]
    lea     rsi, [rb_name]
    call    gp10x_module_find
    test    eax, eax
    js      .fail
    mov     r14d, eax
    inc     r15d                                ; 4: buffers
    mov     edi, N * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; x (VRAM)
    mov     edi, N * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax                            ; dst (VRAM)
    mov     edi, NW * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    push    rax                                 ; [rsp + 8] after the next push: the weights (VRAM)
    sub     rsp, 8
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; host: the marker, then the read-back
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hx], rax
    mov     edi, NW * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [hw], rax
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: x = u * 4 - 2, w = u + 0.5, u = (xorshift >> 40) * 2^-24 in [0, 1)
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [hx]
    mov     ecx, N
    call    gen
    mov     rdi, [hw]
    mov     ecx, NW
    call    gen_w
    ; x and the weights to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [hx]
    mov     edx, N * 4
    call    gpu_dma_copy
    mov     rdi, [rsp + 8]
    mov     rsi, [hw]
    mov     edx, NW * 4
    call    gpu_dma_copy
    mov     rdi, r13
    mov     eax, MARK
    mov     ecx, N
    rep     stosd
    sfence
    mov     rdi, rbp
    mov     rsi, r13
    mov     edx, N * 4
    call    gpu_dma_copy
    inc     r15d                                ; 5: the launch, as the census recorded it
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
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
    lea     rdi, [mr]
    mov     esi, r14d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_BANK0]
    lea     rsi, [lp]
    mov     [rsi + LP_CB0_SIZE], eax
    mov     rdi, rbx
    lea     rsi, [mr]
    mov     edx, r14d
    lea     rcx, [lp]
    call    gp10x_module_qmd
    test    rax, rax
    jnz     .fail
    lea     rdi, [rbx + W_CB0]
    lea     rsi, [lp]
    call    gp10x_fill_cbuf0
    lea     rdi, [rbx + W_CB0 + 0x140]          ; the census's block, then its three pointers
    lea     rsi, [rb_block]
    mov     ecx, RB_BYTES
    rep     movsb
    lea     r8, [rbx + W_CB0 + 0x140]
    mov     [r8 + RB_REL0_OFF], r12             ; x
    mov     [r8 + RB_REL1_OFF], rbp             ; dst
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
    mov     rdi, r13
    mov     rsi, rbp
    mov     edx, N * 4
    call    gpu_dma_copy
    xor     r14d, r14d                          ; outputs still holding the marker
    xor     r9d, r9d                            ; value
.val:
    cmp     r9d, N
    jae     .vdone
    mov     rsi, [hx]
    cmp     dword [r13 + r9 * 4], MARK
    jne     .cmp
    inc     r14d
    jmp     .vnext
.cmp:
%ifdef OP_SCALE
    movss   xmm0, [rsi + r9 * 4]                ; scale * x + bias, in float, the census's scale and bias
    mulss   xmm0, [rb_block + 16]
    addss   xmm0, [rb_block + 20]
    movd    eax, xmm0
    cvtss2sd xmm0, xmm0                         ; (for the report)
    cmp     eax, [r13 + r9 * 4]
    jne     .wrong_v
    jmp     .vnext
%endif
    mov     eax, [rsi + r9 * 4]
%ifndef REPLAY_BREAK
    xor     eax, 0x80000000                     ; -x
%endif
    movd    xmm0, eax
    call    gp10x_expf                          ; expf(-x), as glibc
    mov     rsi, [hx]
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [d_one]
%ifdef OP_SIGMOID
    movsd   xmm1, [d_one]                       ; 1 / (1 + expf(-x))
%else
    cvtss2sd xmm1, [rsi + r9 * 4]               ; x / (1 + expf(-x))
%endif
    divsd   xmm1, xmm0                          ; the CPU's value
    movapd  xmm0, xmm1
    cvtss2sd xmm4, [r13 + r9 * 4]
    subsd   xmm4, xmm1
    andpd   xmm4, [abs_mask]
    movapd  xmm5, xmm1
    andpd   xmm5, [abs_mask]
    mulsd   xmm5, [d_tol]
    ucomisd xmm4, xmm5
    ja      .wrong_v
.vnext:
    inc     r9d
    jmp     .val
.wrong_v:
    mov     eax, r9d
    jmp     .wrong
.vdone:
    mov     edx, r14d
.done:
    cmp     edx, N
    je      .unrun
    test    edx, edx
    jnz     .fail
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.wrong:
    mov     r12d, eax                           ; the float's index
    cvtsd2ss xmm0, xmm0
    movd    r14d, xmm0
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [r13 + r12 * 4]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_hex64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
.fail:
    lea     rdi, [s_fail]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

; gen(rdi = floats, ecx = count, rax = xorshift state) -> rax = state: x = u * 4 - 2
gen:
    call    next_u
    mulss   xmm0, [f_sixteen]
    subss   xmm0, [f_eight]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen
    ret

; gen_w(rdi, ecx, rax) -> rax: w = u + 0.5
gen_w:
    call    next_u
    addss   xmm0, [f_half]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen_w
    ret

; next_u(rax = state) -> rax = next state, xmm0 = u in [0, 1) (24 bits); clobbers rdx
next_u:
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 40
    cvtsi2ss xmm0, edx
    mulss   xmm0, [f_scale]
    ret
