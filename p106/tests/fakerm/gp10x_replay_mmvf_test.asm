; ============================================================================
; gp10x_replay_mmvf_test.asm - the shared expert's gate replayed from the census (LA55): launch 46 of a verify pass on
; card 0, mul_mat_vec_f<float, float, 4, 256, false, false> (llama-server.14), the F32 row
; blk.0.ffn_gate_inp_shexp (2,560 values) times each of the 4 tokens' activations, with the census's 192-byte
; parameter block and only x (offset 0), y (8) and dst (104) moved to this test's buffers. The sizes are the block's:
; float pairs a row @112, x's row stride @128, y's token stride in float pairs @132, dst's token stride @136; the rows
; are the grid's x. Inputs uniform in [-1, 1). The CPU sums x * y in double; each of the outputs must be within 1e-5 of
; the sum of its terms' magnitudes.
; Exit 0 and "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU takes the next token's activations (a negative control: must report a difference).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%ifndef REPLAY_INC
%define REPLAY_INC "replay_mmvf_block.inc"
%endif
%include REPLAY_INC
%include "replay_common.inc"

%if RB_NREL != 3 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 104
%error "the include is not the mul_mat_vec_f launch this test checks (x at 0, y at 8, dst at 104, no ids or fusion)"
%endif
%define NDST        4                           ; the kernel's ncols_dst
%define NC          (2 * RB_W32_112)            ; values a row
%define SROW        RB_W32_128
%define SCY         (2 * RB_W32_132)            ; y's token stride, floats
%define SCD         RB_W32_136
%define NROWS       RB_GRID_X
%define NX          ((NROWS - 1) * SROW + NC)
%define NY          ((NDST - 1) * SCY + NC)
%define NOUT        ((NDST - 1) * SCD + NROWS)
%if RB_GRID_Y != 1 || RB_GRID_Z != 1 || (SCD < NROWS && SCD != 1) || (SCD == 1 && NROWS != 1)
%error "a launch this test does not size (channels, samples, or dst rows that overlap)"
%endif

section .rodata
s_fail:     db "replay test failed at step ", 0
s_ok:       db "replay ok: mul_mat_vec_f with the census's parameter block, every output within its bound of the CPU", 10, 0
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_tol:      dq 1.0e-5
f_scale:    dd 0x33800000                       ; 2^-24
f_two:      dd 2.0
f_one:      dd 1.0

section .bss
alignb 8
v_x:        resq 1
v_y:        resq 1
v_out:      resq 1
h_x:        resq 1
h_y:        resq 1
h_out:      resq 1
bad_i:      resq 1
bad_want:   resq 1

section .text
global _start
_start:
    REPLAY_START
    VALLOC  v_x, NX * 4
    HALLOC  h_x, NX * 4
    VALLOC  v_y, NY * 4
    HALLOC  h_y, NY * 4
    VALLOC  v_out, NOUT * 4
    HALLOC  h_out, NOUT * 4
    REPLAY_QMD_PAGE
    mov     rax, 0x9E3779B97F4A7C15
    mov     rdi, [h_x]
    mov     ecx, NX
    call    gen
    mov     rdi, [h_y]
    mov     ecx, NY
    call    gen
    mov     rdi, [h_out]
    mov     eax, MARK
    mov     ecx, NOUT
    rep     stosd
    sfence
    TOVRAM  v_x, h_x, NX * 4
    TOVRAM  v_y, h_y, NY * 4
    TOVRAM  v_out, h_out, NOUT * 4
    REPLAY_LAUNCH_BEGIN
    mov     rax, [v_x]
    mov     [r8 + 0], rax
    mov     rax, [v_y]
    mov     [r8 + 8], rax
    mov     rax, [v_out]
    mov     [r8 + 104], rax
    REPLAY_LAUNCH_END
    FROMVRAM h_out, v_out, NOUT * 4
    xor     r12d, r12d                          ; unwritten outputs
    xor     r13d, r13d                          ; row
.row:
    xor     ebp, ebp                            ; token
.tok:
    imul    eax, ebp, SCD
    add     eax, r13d                           ; the output's index
    mov     rsi, [h_out]
    mov     edx, [rsi + rax * 4]
    cmp     edx, MARK
    jne     .sum
    inc     r12d
    jmp     .next
.sum:
    mov     r9d, eax
    imul    eax, r13d, SROW
    mov     rsi, [h_x]
    lea     rsi, [rsi + rax * 4]                ; the row
    mov     ecx, ebp
%ifdef REPLAY_BREAK
    inc     ecx                                 ; negative control: the next token's activations
    and     ecx, NDST - 1
%endif
    imul    ecx, ecx, SCY
    mov     rdi, [h_y]
    lea     rdi, [rdi + rcx * 4]                ; the token's activations
    xorpd   xmm0, xmm0                          ; the sum
    xorpd   xmm1, xmm1                          ; its terms' magnitudes
    xor     ecx, ecx
.mac:
    cvtss2sd xmm2, [rsi + rcx * 4]
    cvtss2sd xmm3, [rdi + rcx * 4]
    mulsd   xmm2, xmm3
    addsd   xmm0, xmm2
    andpd   xmm2, [abs_mask]
    addsd   xmm1, xmm2
    inc     ecx
    cmp     ecx, NC
    jb      .mac
    mulsd   xmm1, [d_tol]
    movd    xmm2, edx
    cvtss2sd xmm2, xmm2
    subsd   xmm2, xmm0
    andpd   xmm2, [abs_mask]
    ucomisd xmm1, xmm2
    jae     .next
    mov     [bad_i], r9
    cvtsd2ss xmm0, xmm0
    movd    eax, xmm0
    mov     [bad_want], rax
    jmp     .wrong
.next:
    inc     ebp
    cmp     ebp, NDST
    jb      .tok
    inc     r13d
    cmp     r13d, NROWS
    jb      .row
    cmp     r12d, NDST * NROWS
    je      .unrun
    test    r12d, r12d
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
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     rdi, [bad_i]
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     rax, [bad_i]
    mov     rsi, [h_out]
    mov     edi, [rsi + rax * 4]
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

; gen(rdi = floats, ecx = count, rax = xorshift state) -> rax = state: x = u * 2 - 1, u = (state >> 40) * 2^-24
gen:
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
    mulss   xmm0, [f_two]
    subss   xmm0, [f_one]
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen
    ret
