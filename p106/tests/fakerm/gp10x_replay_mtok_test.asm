; ============================================================================
; gp10x_replay_mtok_test.asm - the MoE's expert products replayed from the census (LA55): Miner Llama's Q2_0 product
; for several tokens at once, mul_mat_vec_q2_0_pascal_mtok (llama-server.132), with the census's 256-byte parameter
; block (mtok_args, then ggml_cuda_mm_fusion_args_device) and only its pointers moved to this test's buffers:
;   launch 32: <gate = true, segment staging, 4 tokens>: an expert's up and gate rows (640 of 2,560 Q2_0 weights each,
;              720 bytes; vx at 0, the gate matrix at 184) times the token's Q8_1 activations, fused with SwiGLU:
;              dst = up * silu(gate), 4 tokens x 10 experts each;
;   launch 118: the same kernel with the shared expert in the extra block row (its up, gate and dst at 224, 232, 240);
;   launch 34: <gate = false, tile staging>: the down rows (2,560 of 640 weights, 180 bytes), each (token, expert)
;              entry with its own activations (the SwiGLU's output, quantized, 1,024 values a row with the padding).
; Every size is the block's (rows @32, row bytes @36, tokens @60, experts a token @64, the ids' token stride @68, Q8_1
; blocks a row @72, the activations' channels @96, an expert's bytes @112, the activations' channel and token bytes
; @128 and @144, dst's channel and token strides @152 and @168, the shared expert's token stride @248). The test fills
; 64 experts of each matrix with random Q2_0 blocks (scales of either sign) and the activations with random Q8_1
; blocks, and picks the ids so that the kernel's groups (the entries that share an expert, at most 4) come in every
; size: per token t and slot k, expert 5k when k % 3 = 0 (all tokens), 5k + t when k % 3 = 1 (each its own), 5k + t / 2
; when k % 3 = 2 (pairs), and the last token's last slot -1 (skipped: the kernel writes zeros), which leaves a group
; of three. The CPU computes in double what the kernel computes: per entry and row, the sum over Q2_0 blocks of
; d * (isum0 * d8_0 + isum1 * d8_1), isum the integer dot product of the codes minus 1 with the Q8_1 values; with the
; gate up * gate / (1 + expf(-gate)) (glibc's expf). Each output must be within 1e-5 of the sum of its terms'
; magnitudes (with the gate, of the bound that carries through the SwiGLU), and the skipped entry's rows exactly 0.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU takes the neighbouring expert (e ^ 1) for every routed entry (a negative control).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_mtok_block.inc"
%endif
%include REPLAY_INC

%if RB_NREL == 4
%elif RB_NREL == 5
%define GATE
%elif RB_NREL == 8
%define GATE
%define SHARED
%else
%error "replay include is not a mul_mat_vec_q2_0_pascal_mtok launch this test checks"
%endif
%if RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 16 || RB_REL3_OFF != 24
%error "the launch's first four pointers are not vx, vy, ids and dst"
%endif
%ifdef GATE
%if RB_REL4_OFF != 184
%error "the gate matrix is not at 184"
%endif
%endif
%ifdef SHARED
%if RB_REL5_OFF != 224 || RB_REL6_OFF != 232 || RB_REL7_OFF != 240
%error "the shared expert's up, gate and dst are not at 224, 232 and 240"
%endif
%endif

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module
extern gp10x_expf

%define NROWS       RB_W32_32                   ; rows of an expert's matrix
%define ROWB        RB_W32_36                   ; bytes a row
%define NCOLS       RB_W32_60                   ; tokens
%define NSLOTS      RB_W32_64                   ; experts a token
%define IDSTR       RB_W32_68                   ; the ids' token stride (ints)
%define NQ          RB_W32_72                   ; Q8_1 blocks an activation row
%define NCHY        RB_W32_96                   ; the activations' channels (the packed divisor's d)
%define CHBX        RB_W32_112                  ; bytes an expert
%define CHBY        RB_W32_128                  ; the activations' channel bytes
%define COLBY       RB_W32_144                  ; and token bytes
%define SCHD        RB_W32_152                  ; dst's channel (slot) stride, floats
%define SCOLD       RB_W32_168                  ; and token stride
%define GLUOP       RB_W32_216
%define SSTR        RB_W32_248                  ; the shared expert's dst token stride
%define QB          18                          ; bytes a Q2_0 block (fp16 scale, 16 bytes of codes)
%define KB          (ROWB / QB)                 ; Q2_0 blocks a row
%define NEXP        64                          ; experts the test fills
%define WBYTES      (NEXP * CHBX)
%define ABYTES      (NCOLS * COLBY)
%define IBYTES      (NCOLS * IDSTR * 4)
%define NOUT        (NCOLS * SCOLD)
%define SHB         (NROWS * ROWB)              ; one expert's matrix
%define NSH         (NCOLS * SSTR)
%if ROWB % QB || NQ != 2 * KB || CHBX != NROWS * ROWB || SCHD != NROWS || SCOLD != NSLOTS * NROWS
%error "a launch this test does not size"
%endif
%if RB_W32_116 || RB_W32_132 || RB_W32_148 || RB_W32_156 || RB_W32_172 || RB_GRID_Z != 1 || NSLOTS * 5 + NCOLS > NEXP
%error "a launch this test does not size (64-bit strides, more than one sample, or more experts than it fills)"
%endif
%ifdef GATE
%if GLUOP != 2
%error "the launch's GLU is not SwiGLU"
%endif
%endif
%ifdef SHARED
%if SSTR < NROWS
%error "the shared expert's token stride is shorter than its rows"
%endif
%endif
%define MARK        0x7fc0a5a5
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
s_fail:     db "replay test failed at step ", 0
%ifdef SHARED
s_ok:       db "replay ok: mul_mat_vec_q2_0_pascal_mtok, routed experts and the shared expert with SwiGLU, with the census's parameter block, every output within its bound of the CPU", 10, 0
%elifdef GATE
s_ok:       db "replay ok: mul_mat_vec_q2_0_pascal_mtok, up and gate with SwiGLU, with the census's parameter block, every output within its bound of the CPU", 10, 0
%else
s_ok:       db "replay ok: mul_mat_vec_q2_0_pascal_mtok, the down rows, with the census's parameter block, every output within its bound of the CPU", 10, 0
%endif
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_part:     db "replay output partly written: floats left unwritten ", 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_badsh:    db "replay's shared-expert output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_one:      dq 1.0
d_tol:      dq 1.0e-5
h_bias:     dq 0x3F00000000000000               ; (1023 - 15) << 52: binary16's exponent bias to binary64's

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
v_up:       resq 1                              ; VRAM: the up (or down) experts, the gate experts, activations,
v_gate:     resq 1                              ; ids, dst, the shared expert's up, gate and dst
v_act:      resq 1
v_ids:      resq 1
v_out:      resq 1
v_shu:      resq 1
v_shg:      resq 1
v_sho:      resq 1
h_up:       resq 1                              ; their host copies
h_gate:     resq 1
h_act:      resq 1
h_ids:      resq 1
h_out:      resq 1
h_shu:      resq 1
h_shg:      resq 1
h_sho:      resq 1
arow:       resq 1                              ; the entry's activation row (host)
vU:         resq 1                              ; up's sum and magnitude, gate's
vAU:        resq 1
vG:         resq 1
vAG:        resq 1
nunrun:     resq 1
bad_i:      resq 1
bad_got:    resq 1
bad_want:   resq 1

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
    VALLOC  v_up, WBYTES
    HALLOC  h_up, WBYTES
    VALLOC  v_act, ABYTES
    HALLOC  h_act, ABYTES
    VALLOC  v_ids, IBYTES
    HALLOC  h_ids, IBYTES
    VALLOC  v_out, NOUT * 4
    HALLOC  h_out, NOUT * 4
%ifdef GATE
    VALLOC  v_gate, WBYTES
    HALLOC  h_gate, WBYTES
%endif
%ifdef SHARED
    VALLOC  v_shu, SHB
    HALLOC  h_shu, SHB
    VALLOC  v_shg, SHB
    HALLOC  h_shg, SHB
    VALLOC  v_sho, NSH * 4
    HALLOC  h_sho, NSH * 4
%endif
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs, from one xorshift: random bytes, then each block's scale made a normal binary16
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [h_up]
    mov     ecx, WBYTES / 8
    call    fill_rand
    mov     rdi, [h_up]
    mov     ecx, WBYTES / QB
    mov     edx, QB
    mov     r8d, 0x8fff                         ; weights' scales: either sign
    call    fix_scales
%ifdef GATE
    mov     rdi, [h_gate]
    mov     ecx, WBYTES / 8
    call    fill_rand
    mov     rdi, [h_gate]
    mov     ecx, WBYTES / QB
    mov     edx, QB
    mov     r8d, 0x8fff
    call    fix_scales
%endif
%ifdef SHARED
    mov     rdi, [h_shu]
    mov     ecx, SHB / 8
    call    fill_rand
    mov     rdi, [h_shu]
    mov     ecx, SHB / QB
    mov     edx, QB
    mov     r8d, 0x8fff
    call    fix_scales
    mov     rdi, [h_shg]
    mov     ecx, SHB / 8
    call    fill_rand
    mov     rdi, [h_shg]
    mov     ecx, SHB / QB
    mov     edx, QB
    mov     r8d, 0x8fff
    call    fix_scales
%endif
    mov     rdi, [h_act]
    mov     ecx, ABYTES / 8
    call    fill_rand
    mov     rdi, [h_act]
    mov     ecx, ABYTES / 36
    mov     edx, 36
    mov     r8d, 0x0fff                         ; activations' scales: positive
    call    fix_scales
    ; the ids: per token t and slot k, as the header says
    mov     rdi, [h_ids]
    xor     r9d, r9d                            ; t
.ids_t:
    xor     r10d, r10d                          ; k
.ids_k:
    mov     eax, r10d
    xor     edx, edx
    mov     ecx, 3
    div     ecx                                 ; edx = k % 3
    imul    eax, r10d, 5
    cmp     edx, 1
    jne     .ids_2
    add     eax, r9d                            ; 5k + t
    jmp     .ids_put
.ids_2:
    cmp     edx, 2
    jne     .ids_put
    mov     ecx, r9d
    shr     ecx, 1
    add     eax, ecx                            ; 5k + t / 2
.ids_put:
    cmp     r9d, NCOLS - 1
    jne     .ids_store
    cmp     r10d, NSLOTS - 1
    jne     .ids_store
    mov     eax, -1                             ; the last token's last slot: skipped
.ids_store:
    imul    ecx, r9d, IDSTR
    add     ecx, r10d
    mov     [rdi + rcx * 4], eax
    inc     r10d
    cmp     r10d, NSLOTS
    jb      .ids_k
    inc     r9d
    cmp     r9d, NCOLS
    jb      .ids_t
    ; the markers into the outputs
    mov     rdi, [h_out]
    mov     eax, MARK
    mov     ecx, NOUT
    rep     stosd
%ifdef SHARED
    mov     rdi, [h_sho]
    mov     ecx, NSH
    rep     stosd
%endif
    sfence
    TOVRAM  v_up, h_up, WBYTES
    TOVRAM  v_act, h_act, ABYTES
    TOVRAM  v_ids, h_ids, IBYTES
    TOVRAM  v_out, h_out, NOUT * 4
%ifdef GATE
    TOVRAM  v_gate, h_gate, WBYTES
%endif
%ifdef SHARED
    TOVRAM  v_shu, h_shu, SHB
    TOVRAM  v_shg, h_shg, SHB
    TOVRAM  v_sho, h_sho, NSH * 4
%endif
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
    lea     rdi, [rbx + W_CB0 + 0x140]          ; the census's block, then its pointers
    lea     rsi, [rb_block]
    mov     ecx, RB_BYTES
    rep     movsb
    lea     r8, [rbx + W_CB0 + 0x140]
    mov     rax, [v_up]
    mov     [r8 + 0], rax                       ; vx
    mov     rax, [v_act]
    mov     [r8 + 8], rax                       ; vy
    mov     rax, [v_ids]
    mov     [r8 + 16], rax                      ; ids
    mov     rax, [v_out]
    mov     [r8 + 24], rax                      ; dst
%ifdef GATE
    mov     rax, [v_gate]
    mov     [r8 + 184], rax                     ; fusion.gate
%endif
%ifdef SHARED
    mov     rax, [v_shu]
    mov     [r8 + 224], rax                     ; fusion.shared_up
    mov     rax, [v_shg]
    mov     [r8 + 232], rax                     ; fusion.shared_gate
    mov     rax, [v_sho]
    mov     [r8 + 240], rax                     ; fusion.shared_dst
%endif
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
    mov     rdi, [h_out]
    mov     rsi, [v_out]
    mov     edx, NOUT * 4
    call    gpu_dma_copy
%ifdef SHARED
    mov     rdi, [h_sho]
    mov     rsi, [v_sho]
    mov     edx, NSH * 4
    call    gpu_dma_copy
%endif
    mov     qword [nunrun], 0
    xor     r12d, r12d                          ; t
.t_loop:
    xor     r13d, r13d                          ; k
.k_loop:
    imul    eax, r12d, IDSTR
    add     eax, r13d
    mov     rsi, [h_ids]
    mov     r14d, [rsi + rax * 4]               ; the entry's expert
    imul    ebp, r13d, SCHD
    imul    eax, r12d, SCOLD
    add     ebp, eax                            ; its rows' first float in dst
    mov     eax, r13d
    xor     edx, edx
    mov     ecx, NCHY
    div     ecx                                 ; edx = k % NCHY: the activations' channel
    imul    edx, edx, CHBY
    imul    eax, r12d, COLBY
    add     eax, edx
    add     rax, [h_act]
    mov     [arow], rax
    test    r14d, r14d
    js      .skipped
%ifdef REPLAY_BREAK
    xor     r14d, 1                             ; negative control: the neighbouring expert
%endif
    xor     r15d, r15d                          ; row
.r_loop:
    mov     eax, r14d
    imul    rax, rax, CHBX
    imul    edx, r15d, ROWB
    add     rax, rdx
    push    rax
    mov     r8, [h_up]
    add     r8, rax
    mov     r9, [arow]
    call    dot
    movsd   [vU], xmm0
    movsd   [vAU], xmm1
    pop     rax
%ifdef GATE
    mov     r8, [h_gate]
    add     r8, rax
    mov     r9, [arow]
    call    dot
    call    swiglu_ref
%else
    mulsd   xmm1, [d_tol]                       ; up's sum, within 1e-5 of its terms' magnitudes
%endif
    lea     eax, [ebp + r15d]
    mov     rsi, [h_out]
    call    check
    cmp     eax, 1
    je      .r_unrun
    ja      .wrong
    jmp     .r_next
.r_unrun:
    inc     qword [nunrun]
.r_next:
    inc     r15d
    cmp     r15d, NROWS
    jb      .r_loop
    jmp     .k_next
.skipped:                                       ; the kernel writes zeros into a skipped entry's rows
    xor     r15d, r15d
.s_loop:
    lea     eax, [ebp + r15d]
    mov     rsi, [h_out]
    mov     edx, [rsi + rax * 4]
    cmp     edx, MARK
    jne     .s_cmp
    inc     qword [nunrun]
    jmp     .s_next
.s_cmp:
    test    edx, edx
    jz      .s_next
    mov     [bad_i], rax
    mov     [bad_got], rdx
    mov     qword [bad_want], 0
    jmp     .wrong
.s_next:
    inc     r15d
    cmp     r15d, NROWS
    jb      .s_loop
.k_next:
    inc     r13d
    cmp     r13d, NSLOTS
    jb      .k_loop
    inc     r12d
    cmp     r12d, NCOLS
    jb      .t_loop
%ifdef SHARED
    xor     r12d, r12d                          ; t: the shared expert serves every token, channel 0
.sh_t:
    imul    eax, r12d, COLBY
    add     rax, [h_act]
    mov     [arow], rax
    xor     r15d, r15d
.sh_r:
    imul    eax, r15d, ROWB
    push    rax
    mov     r8, [h_shu]
    add     r8, rax
    mov     r9, [arow]
    call    dot
    movsd   [vU], xmm0
    movsd   [vAU], xmm1
    pop     rax
    mov     r8, [h_shg]
    add     r8, rax
    mov     r9, [arow]
    call    dot
    call    swiglu_ref
    imul    eax, r12d, SSTR
    add     eax, r15d
    mov     rsi, [h_sho]
    call    check
    cmp     eax, 1
    je      .sh_unrun
    ja      .wrong_sh
    jmp     .sh_next
.sh_unrun:
    inc     qword [nunrun]
.sh_next:
    inc     r15d
    cmp     r15d, NROWS
    jb      .sh_r
    inc     r12d
    cmp     r12d, NCOLS
    jb      .sh_t
%endif
    mov     rax, [nunrun]
%ifdef SHARED
    cmp     rax, NOUT + NCOLS * NROWS               ; every float checked, the shared expert's too
%else
    cmp     rax, NOUT
%endif
    je      .unrun
    test    rax, rax
    jnz     .partial
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.partial:
    lea     rdi, [s_part]
    call    sys_write_str
    mov     rdi, [nunrun]
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    mov     edi, 1
    jmp     .exit
%ifdef SHARED
.wrong_sh:
    lea     rdi, [s_badsh]
    jmp     .report
%endif
.wrong:
    lea     rdi, [s_bad]
.report:
    call    sys_write_str
    mov     rdi, [bad_i]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, [bad_got]
    call    sys_print_hex64
    lea     rdi, [s_want]
    call    sys_write_str
    mov     edi, [bad_want]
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

; fill_rand(rdi = buffer, ecx = qwords, rax = xorshift state) -> rax = state; clobbers rdx
fill_rand:
    call    next_q
    mov     [rdi], rax
    add     rdi, 8
    dec     ecx
    jnz     fill_rand
    ret

; fix_scales(rdi = first block, ecx = blocks, edx = block bytes, r8d = mask: 0x8fff signed, 0x0fff positive, rax = state)
; -> rax = state: each block's first two bytes a normal binary16, 0x2000 | (random & mask): magnitudes 2^-7 to 2^-3
fix_scales:
    mov     r9d, edx
.next:
    call    next_q
    mov     edx, eax
    and     edx, r8d
    or      edx, 0x2000
    mov     [rdi], dx
    add     rdi, r9
    dec     ecx
    jnz     .next
    ret

; next_q(rax = state) -> rax = next state (xorshift64); clobbers rdx
next_q:
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    ret

; h2d(ax = binary16, normal or zero) -> xmm2 = its value as a double; clobbers rax, rdx
h2d:
    movzx   eax, ax
    test    eax, 0x7c00
    jz      .zero
    mov     edx, eax
    shr     edx, 15
    shl     rdx, 63
    and     eax, 0x7fff
    shl     rax, 42
    or      rax, rdx
    add     rax, [h_bias]
    movq    xmm2, rax
    ret
.zero:
    xorpd   xmm2, xmm2
    ret

; half_dot(r11 = 8 bytes of Q2_0 codes, r9 = a Q8_1 block) -> eax = sum over its 32 values of (code - 1) * q8, the codes
; weight 4j + m in bits 2m of byte j; clobbers ecx, edx
half_dot:
    push    rbx
    push    rsi
    xor     eax, eax
    xor     ecx, ecx
.byte:
    movzx   edx, byte [r11 + rcx]
%assign m 0
%rep 4
    mov     ebx, edx
%if m > 0
    shr     ebx, 2 * m
%endif
    and     ebx, 3
    sub     ebx, 1
    movsx   esi, byte [r9 + 4 + rcx * 4 + m]
    imul    ebx, esi
    add     eax, ebx
%assign m m + 1
%endrep
    inc     ecx
    cmp     ecx, 8
    jb      .byte
    pop     rsi
    pop     rbx
    ret

; dot(r8 = a row's first Q2_0 block, r9 = the activation row's first Q8_1 block) -> xmm0 = the row's sum, xmm1 = the
; sum of its terms' magnitudes, both in double: per Q2_0 block d * (isum0 * d8_0 + isum1 * d8_1) as two terms;
; clobbers rax, rcx, rdx, r8-r11, xmm2-xmm4
dot:
    xorpd   xmm0, xmm0
    xorpd   xmm1, xmm1
    mov     r10d, KB
.blk:
    mov     ax, [r8]
    call    h2d
    movsd   xmm3, xmm2                          ; the block's scale
%assign hh 0
%rep 2
    lea     r11, [r8 + 2 + 8 * hh]
    call    half_dot
    cvtsi2sd xmm4, eax
    mov     ax, [r9]
    call    h2d                                 ; the Q8_1 block's scale
    mulsd   xmm4, xmm2
    mulsd   xmm4, xmm3
    addsd   xmm0, xmm4
    andpd   xmm4, [abs_mask]
    addsd   xmm1, xmm4
    add     r9, 36
%assign hh hh + 1
%endrep
    add     r8, QB
    dec     r10d
    jnz     .blk
    ret

%ifdef GATE
; swiglu_ref(vU, vAU: up's sum and magnitude; xmm0, xmm1: gate's) -> xmm0 = up * gate / (1 + expf(-gate)), xmm1 = its
; bound: 1e-5 * (|up's terms| * |silu| + 2 * |up| * |gate's terms| + |the value|); clobbers rax, rcx, rdx, xmm2-xmm5
swiglu_ref:
    movsd   [vG], xmm0
    movsd   [vAG], xmm1
    cvtsd2ss xmm0, xmm0
    movd    eax, xmm0
    xor     eax, 0x80000000
    movd    xmm0, eax
    call    gp10x_expf                          ; expf(-gate), as glibc
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [d_one]
    movsd   xmm4, [vG]
    divsd   xmm4, xmm0                          ; silu(gate)
    movsd   xmm0, [vU]
    mulsd   xmm0, xmm4                          ; the CPU's value
    andpd   xmm4, [abs_mask]
    mulsd   xmm4, [vAU]
    movsd   xmm5, [vU]
    andpd   xmm5, [abs_mask]
    mulsd   xmm5, [vAG]
    addsd   xmm5, xmm5
    addsd   xmm4, xmm5
    movapd  xmm5, xmm0
    andpd   xmm5, [abs_mask]
    addsd   xmm4, xmm5
    mulsd   xmm4, [d_tol]
    movapd  xmm1, xmm4
    ret
%endif

; check(rsi = output floats, eax = index, xmm0 = the CPU's value, xmm1 = the bound) -> eax = 0 within the bound, 1 not
; written (the marker), 2 outside it (bad_i, bad_got, bad_want set); clobbers rdx, xmm2
check:
    mov     edx, [rsi + rax * 4]
    cmp     edx, MARK
    je      .unrun
    movd    xmm2, edx
    cvtss2sd xmm2, xmm2
    subsd   xmm2, xmm0
    andpd   xmm2, [abs_mask]
    ucomisd xmm1, xmm2                          ; bound >= |got - the CPU's| (a NaN fails)
    jae     .ok
    mov     [bad_i], rax
    mov     [bad_got], rdx
    cvtsd2ss xmm0, xmm0
    movd    edx, xmm0
    mov     [bad_want], rdx
    mov     eax, 2
    ret
.ok:
    xor     eax, eax
    ret
.unrun:
    mov     eax, 1
    ret
