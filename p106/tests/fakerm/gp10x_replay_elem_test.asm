; ============================================================================
; gp10x_replay_elem_test.asm - Miner Llama's small element-wise kernels replayed from the census (LA55), one per build,
; each with the census's parameter block and only its pointers moved to this test's buffers; the sizes are the block's.
;   -DK_F2I    cpy_scalar_contiguous<float, int> (launch 67; llama-server.118): dst = (int) x, truncated; bit for bit
;   -DK_H2F    cpy_scalar_contiguous<half, float> (launch 70): dst = x as a float; bit for bit
;   -DK_FILLF  fill_kernel<float> (launch 185; llama-server.124): k values set to the block's value, nothing past them
;   -DK_FILLH  fill_kernel<half> (launch 211): the same in halves
;   -DK_GSIG   unary_gated_op_kernel<op_sigmoid> (launch 224; llama-server.51): dst[i] = sigmoid(x[j0]) * g[j1],
;              j0 = (i / n) o0 + i % n, j1 the same with o1; within 1e-5 relative (glibc's expf on the CPU)
;   -DK_GSILU  unary_gated_op_kernel<op_silu> (launch 331): silu(x[j0]) * g[j1], the same way
;   -DK_CLAMP  op_clamp_kernel<float> (launch 58; llama-server.108): min(max(x, lo), hi) with the block's lo and hi (1e-6 and +inf in the
;              census), the 4-D index of its strides; bit for bit
; Inputs from a xorshift: floats uniform in [-8, 8) ([-1000, 1000) for the conversion), normal halves. Exit 0 and
; "replay ok ..." on a card; exit 3 and "... not written" when nothing ran (the fake GPU); 1 otherwise.
; -DREPLAY_BREAK: the CPU rounds instead of truncating (K_F2I), flips a last bit (K_H2F, the fills), takes the gate
; from x (the gated ops), leaves out the clamp (K_CLAMP): a negative control that must report a difference.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"
%include REPLAY_INC
%include "replay_common.inc"
extern gp10x_expf

%ifdef K_F2I
%define CPY
%elifdef K_H2F
%define CPY
%elifdef K_FILLF
%define FILL
%elifdef K_FILLH
%define FILL
%elifdef K_GSIG
%define GATED
%elifdef K_GSILU
%define GATED
%elifdef K_CLAMP
%else
%error "which kernel: -DK_F2I, -DK_H2F, -DK_FILLF, -DK_FILLH, -DK_GSIG, -DK_GSILU or -DK_CLAMP"
%endif

%ifdef CPY
%if RB_NREL != 2 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_W32_20
%error "not a cpy_scalar_contiguous launch this test sizes"
%endif
%define K           RB_W32_16
%define NIN         K
%define NOUT        K
%endif
%ifdef FILL
%if RB_NREL != 1 || RB_REL0_OFF != 0 || RB_W32_12
%error "not a fill_kernel launch this test sizes"
%endif
%define K           RB_W32_8
%define NIN         1
%define NOUT        (K + 64)                    ; 64 past k must keep the marker
%endif
%ifdef GATED
%if RB_NREL != 3 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8 || RB_REL2_OFF != 16 || RB_W32_28 || RB_W32_36 || RB_W32_44 || RB_W32_52
%error "not a unary_gated_op_kernel launch this test sizes"
%endif
%define K           RB_W32_24
%define GN          RB_W32_32
%define O0          RB_W32_40
%define O1          RB_W32_48
%define NIN         (((K - 1) / GN) * O0 + GN)
%define NG          (((K - 1) / GN) * O1 + GN)
%define NOUT        K
%endif
%ifdef K_CLAMP
%if RB_NREL != 2 || RB_REL0_OFF != 0 || RB_REL1_OFF != 8
%error "not an op_clamp_kernel launch this test sizes"
%endif
%define K           RB_W32_24
%define NE0         RB_W32_36
%define NE1         RB_W32_48
%define NE2         RB_W32_60
%define S01         RB_W32_64
%define S02         RB_W32_68
%define S03         RB_W32_72
%define S1          RB_W32_76
%define S2          RB_W32_80
%define S3          RB_W32_84
%define NE3         (K / (NE0 * NE1 * NE2))
%define NIN         ((NE0 - 1) + (NE1 - 1) * S01 + (NE2 - 1) * S02 + (NE3 - 1) * S03 + 1)
%define NOUT        ((NE0 - 1) + (NE1 - 1) * S1 + (NE2 - 1) * S2 + (NE3 - 1) * S3 + 1)
%if K % (NE0 * NE1 * NE2)
%error "k is not a whole number of the clamp's 3-D blocks"
%endif
%endif
%ifdef K_FILLH
%define OB          2                           ; output bytes
%define OMARK       0xa5a5a5a5                  ; the marker in every half
%else
%define OB          4
%define OMARK       MARK
%endif
%ifdef K_H2F
%define IB          2                           ; input bytes
%else
%define IB          4
%endif

section .rodata
s_fail:     db "replay test failed at step ", 0
%ifdef K_F2I
s_ok:       db "replay ok: cpy_scalar_contiguous<float, int> with the census's parameter block, every value bit for bit as the CPU's", 10, 0
%elifdef K_H2F
s_ok:       db "replay ok: cpy_scalar_contiguous<half, float> with the census's parameter block, every value bit for bit as the CPU's", 10, 0
%elifdef K_FILLF
s_ok:       db "replay ok: fill_kernel<float> with the census's parameter block, every value as the block's and nothing past k", 10, 0
%elifdef K_FILLH
s_ok:       db "replay ok: fill_kernel<half> with the census's parameter block, every value as the block's and nothing past k", 10, 0
%elifdef K_GSIG
s_ok:       db "replay ok: unary_gated_op_kernel<op_sigmoid> with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
%elifdef K_GSILU
s_ok:       db "replay ok: unary_gated_op_kernel<op_silu> with the census's parameter block, every value within 1e-5 of the CPU", 10, 0
%else
s_ok:       db "replay ok: op_clamp_kernel<float> with the census's parameter block, every value bit for bit as the CPU's", 10, 0
%endif
s_unrun:    db "replay launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "replay output differs from the CPU's at element ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 16
abs_mask:   dq 0x7fffffffffffffff, 0
d_one:      dq 1.0
d_tol:      dq 1.0e-5
h_bias:     dq 0x3F00000000000000
f_scale:    dd 0x33800000                       ; 2^-24
f_sixteen:  dd 16.0
f_eight:    dd 8.0
f_2000:     dd 2000.0
f_1000:     dd 1000.0

section .bss
alignb 8
v_x:        resq 1
v_g:        resq 1
v_out:      resq 1
h_x:        resq 1
h_g:        resq 1
h_out:      resq 1
bad_i:      resq 1
bad_got:    resq 1
bad_want:   resq 1

section .text
global _start
_start:
    REPLAY_START
    VALLOC  v_x, NIN * IB + 64
    HALLOC  h_x, NIN * IB + 64
    VALLOC  v_out, NOUT * OB + 64
    HALLOC  h_out, NOUT * OB + 64
%ifdef GATED
    VALLOC  v_g, NG * 4
    HALLOC  h_g, NG * 4
%endif
    REPLAY_QMD_PAGE
    mov     rax, 0x9E3779B97F4A7C15
%ifdef K_H2F
    mov     rdi, [h_x]                          ; normal halves: sign, exponent 1..30, mantissa
    mov     ecx, NIN
.hgen:
    call    next_q
    mov     edx, eax
    and     edx, 0x83ff
    push    rax
    shr     rax, 16
    and     eax, 0x1f
    cmp     eax, 30
    jbe     .hexp
    sub     eax, 16
.hexp:
    test    eax, eax
    jnz     .hexp1
    inc     eax
.hexp1:
    shl     eax, 10
    or      edx, eax
    pop     rax
    mov     [rdi], dx
    add     rdi, 2
    dec     ecx
    jnz     .hgen
%elifndef FILL
    mov     rdi, [h_x]
    mov     ecx, NIN
    call    gen
%endif
%ifdef GATED
    mov     rdi, [h_g]
    mov     ecx, NG
    call    gen
%endif
    mov     rdi, [h_out]                        ; the marker into the output, and past it
    mov     ecx, (NOUT * OB + 64) / 4
    push    rax
    mov     eax, OMARK
    rep     stosd
    pop     rax
    sfence
    TOVRAM  v_x, h_x, NIN * IB + 64
    TOVRAM  v_out, h_out, NOUT * OB + 64
%ifdef GATED
    TOVRAM  v_g, h_g, NG * 4
%endif
    REPLAY_LAUNCH_BEGIN
%ifdef FILL
    mov     rax, [v_out]
    mov     [r8 + 0], rax                       ; dst
%elifdef GATED
    mov     rax, [v_x]
    mov     [r8 + 0], rax                       ; x
    mov     rax, [v_g]
    mov     [r8 + 8], rax                       ; g
    mov     rax, [v_out]
    mov     [r8 + 16], rax                      ; dst
%else
    mov     rax, [v_x]
    mov     [r8 + 0], rax                       ; x
    mov     rax, [v_out]
    mov     [r8 + 8], rax                       ; dst
%endif
    REPLAY_LAUNCH_END
    FROMVRAM h_out, v_out, NOUT * OB + 64
    xor     r12d, r12d                          ; outputs still holding the marker
    xor     r13d, r13d                          ; element
.el:
%ifdef K_CLAMP
    ; the 4-D index: i0 = i % ne0, i1 = i / ne0 % ne1, i2 = i / (ne0 ne1) % ne2, i3 = i / (ne0 ne1 ne2)
    mov     eax, r13d
    xor     edx, edx
    mov     ecx, NE0
    div     ecx
    mov     r9d, edx                            ; i0
    xor     edx, edx
    mov     ecx, NE1
    div     ecx
    mov     r10d, edx                           ; i1
    xor     edx, edx
    mov     ecx, NE2
    div     ecx                                 ; eax = i3, edx = i2
    imul    r11d, r10d, S01
    add     r11d, r9d
    imul    ecx, edx, S02
    add     r11d, ecx
    imul    ecx, eax, S03
    add     r11d, ecx                           ; the source's index
    imul    r10d, r10d, S1
    add     r10d, r9d
    imul    ecx, edx, S2
    add     r10d, ecx
    imul    ecx, eax, S3
    add     r10d, ecx                           ; the destination's
    mov     eax, r10d
%else
    mov     eax, r13d
    mov     r11d, r13d
%endif
    mov     rsi, [h_out]
%ifdef K_FILLH
    movzx   edx, word [rsi + rax * 2]
    cmp     edx, OMARK & 0xffff
%else
    mov     edx, [rsi + rax * 4]
    cmp     edx, MARK
%endif
    jne     .have
    inc     r12d
    jmp     .next
.have:
    mov     [bad_i], rax
    mov     [bad_got], rdx
    mov     rsi, [h_x]
%ifdef K_F2I
    movss   xmm0, [rsi + r11 * 4]
%ifdef REPLAY_BREAK
    cvtss2si ecx, xmm0                          ; rounded: the wrong conversion
%else
    cvttss2si ecx, xmm0                         ; truncated, as int32_t(x)
%endif
    jmp     .exact
%elifdef K_H2F
    mov     ax, [rsi + r11 * 2]
    call    h2d
    cvtsd2ss xmm2, xmm2
    movd    ecx, xmm2
%ifdef REPLAY_BREAK
    xor     ecx, 1
%endif
    jmp     .exact
%elifdef K_FILLF
    mov     ecx, RB_W32_16                      ; the block's value
%ifdef REPLAY_BREAK
    xor     ecx, 1
%endif
    jmp     .exact
%elifdef K_FILLH
    movzx   ecx, word [rb_block + 16]           ; the block's half (an 18-byte block: no 4-byte word there)
%ifdef REPLAY_BREAK
    xor     ecx, 1
%endif
    jmp     .exact
%elifdef K_CLAMP
    movss   xmm0, [rsi + r11 * 4]
%ifndef REPLAY_BREAK
    maxss   xmm0, [rb_block + 16]               ; fmaxf(x, lo)
    minss   xmm0, [rb_block + 20]               ; fminf(., hi)
%endif
    movd    ecx, xmm0
    jmp     .exact
%else
    ; the gated ops: j0 = (i / n) o0 + i % n, j1 the same with o1
    mov     eax, r13d
    xor     edx, edx
    mov     ecx, GN
    div     ecx
    imul    r9d, eax, O0
    add     r9d, edx                            ; j0
    imul    r10d, eax, O1
    add     r10d, edx                           ; j1
    mov     eax, [rsi + r9 * 4]
    xor     eax, 0x80000000
    movd    xmm0, eax
    call    gp10x_expf                          ; expf(-x), as glibc
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [d_one]
    mov     rsi, [h_x]
%ifdef K_GSIG
    movsd   xmm1, [d_one]                       ; 1 / (1 + expf(-x))
%else
    cvtss2sd xmm1, [rsi + r9 * 4]               ; x / (1 + expf(-x))
%endif
    divsd   xmm1, xmm0
%ifdef REPLAY_BREAK
    cvtss2sd xmm2, [rsi + r9 * 4]               ; the gate taken from x
%else
    mov     rdi, [h_g]
    cvtss2sd xmm2, [rdi + r10 * 4]
%endif
    mulsd   xmm1, xmm2                          ; the CPU's value
    mov     rdx, [bad_got]
    movd    xmm2, edx
    cvtss2sd xmm2, xmm2
    subsd   xmm2, xmm1
    andpd   xmm2, [abs_mask]
    movapd  xmm3, xmm1
    andpd   xmm3, [abs_mask]
    mulsd   xmm3, [d_tol]
    ucomisd xmm3, xmm2
    jae     .next
    cvtsd2ss xmm1, xmm1
    movd    ecx, xmm1
    mov     [bad_want], rcx
    jmp     .wrong
%endif
.exact:
    mov     [bad_want], rcx
    cmp     ecx, [bad_got]
    jne     .wrong
.next:
    inc     r13d
    cmp     r13d, K
    jb      .el
%ifdef FILL
    ; nothing past k: the 64 after it keep the marker
    mov     rsi, [h_out]
%ifdef K_FILLH
    cmp     word [rsi + K * 2], OMARK & 0xffff
%else
    cmp     dword [rsi + K * 4], MARK
%endif
    je      .past_ok
    mov     qword [bad_i], K
    mov     qword [bad_want], MARK
    jmp     .wrong
.past_ok:
%endif
    cmp     r12d, K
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

; gen(rdi = floats, ecx = count, rax = xorshift state) -> rax = state: u * 16 - 8 (u * 2000 - 1000 for K_F2I)
gen:
    call    next_q
    mov     rdx, rax
    shr     rdx, 40
    cvtsi2ss xmm0, edx
    mulss   xmm0, [f_scale]
%ifdef K_F2I
    mulss   xmm0, [f_2000]
    subss   xmm0, [f_1000]
%else
    mulss   xmm0, [f_sixteen]
    subss   xmm0, [f_eight]
%endif
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     gen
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
