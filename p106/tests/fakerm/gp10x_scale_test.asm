; ============================================================================
; gp10x_scale_test.asm - one of Miner Llama's compiled kernels with a 4-D index on real inputs, every output checked
; against the CPU: scale_f32<float> (ggml-cuda scale.cu: dst[i_dst] = scale * x[i_src] + bias, where i is split into
; (i0, i1, i2, i3) by three fast-division constants, uint3 each, and placed by six strides) from the module image
; test_module (llama-server.34). The tensor is 64 x 6 x 5 x 34 floats, read contiguous and written into a destination
; whose rows are padded to 72 floats, so a misplaced parameter (the uint3s sit at offsets 28, 40 and 52: 4-byte
; aligned, as the cubin and the fork's declaration say) sends values to the wrong places or overwrites the padding.
; scale 0.75, bias 0: one rounding of 0.75 x, plus +0, which the CPU computes the same way; inputs normal, nonzero.
;   -DSELFTEST: the kernel is emulated on the CPU from the parameter block as written (its fast divisions and strides
;   read back from the constant bank), its output put where the read-back would land, and the same check runs (for the
;   fake driver, which runs no kernels); -DSELFTEST_BREAK also corrupts one value, which the check must report.
; Exit 0 and "scale kernel output ok: 65280 values where the CPU puts them, padding untouched" on a card; exit 3 and
; "scale kernel launched; its output was not written" when nothing changed (the fake GPU); exit 1 otherwise.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find
extern gp10x_push_launch, gp10x_push_sem_release, gp10x_fill_cbuf0
extern test_module

%define N           65280                       ; 64 x 6 x 5 x 34: not powers of two, so the fast divisions are real
%define NE0         64
%define NE1         6
%define NE2         5
%define NE3         34
%define ROW         72                          ; the destination's padded row, in floats
%define DN          (ROW * NE1 * NE2 * NE3)     ; the destination's floats
%define MARK        0x7fc0a5a5                  ; a NaN the kernel cannot make from these inputs
%define MK_BANK0    48
%define W_CB0       0x100
%define W_REL       0x800
%define W_PB        0x1000
%define W_SEM       0x1f00

section .rodata
name:       db "_Z9scale_f32IfEvPKT_PS0_ffj5uint3S4_S4_jjjjjj", 0
s_fail:     db "scale test failed at step ", 0
s_ok:       db "scale kernel output ok: 65280 values where the CPU puts them, padding untouched", 10, 0
s_unrun:    db "scale kernel launched; its output was not written (no card ran it)", 10, 0
s_bad:      db "scale kernel output differs from the CPU's at destination float ", 0
s_got:      db ": got ", 0
s_want:     db ", the CPU ", 0
s_nl:       db 10, 0
align 4
zero_f:     dd 0.0
scale_f:    dd 0.75

section .bss
alignb 16
mr:         resb 64
lp:         resb LP_SIZE
rng:        resq 1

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
    inc     r15d                                ; 2: load
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d                                ; 3: find the kernel
    lea     rdi, [mr]
    lea     rsi, [name]
    call    gp10x_module_find
    test    eax, eax
    js      .fail
    mov     r14d, eax
    inc     r15d                                ; 4: buffers: x and dst in VRAM, a host buffer for x, the marker, the read-back
    mov     edi, N * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r12, rax                            ; x (VRAM)
    mov     edi, DN * 4
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbp, rax                            ; dst (VRAM)
    mov     edi, DN * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax                            ; host: x, then the marker, then the read-back
    mov     edi, N * 4
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     [rng], rax                          ; (kept in rng for now: the host copy of x)
    mov     edi, 0x2000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax                            ; QMD at +0, bank 0 at +0x100, release, push buffer, semaphore
    ; the inputs: sign, exponent 2^-50 .. 2^60, mantissa from a xorshift; every 97th a zero (both signs)
    mov     rdi, [rng]
    mov     rax, 0x9E3779B97F4A7C15
    xor     ecx, ecx
.gen:
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     r8d, eax
    and     r8d, 0x807fffff                     ; sign and mantissa
    mov     r9, rax
    shr     r9, 32
    xor     edx, edx
    push    rax
    mov     eax, r9d
    mov     r10d, 111
    div     r10d                                ; 0..110
    pop     rax
    lea     edx, [rdx + 127 - 55]               ; biased exponent for 2^-55 .. 2^55
    shl     edx, 23
    or      r8d, edx
.put:
    mov     [rdi + rcx * 4], r8d
    inc     ecx
    cmp     ecx, N
    jb      .gen
    ; x to VRAM; the marker into dst
    mov     rdi, r12
    mov     rsi, [rng]
    mov     edx, N * 4
    call    gpu_dma_copy
    mov     rdi, r13
    mov     eax, MARK
    mov     ecx, DN
    rep     stosd
    sfence
    mov     rdi, rbp
    mov     rsi, r13
    mov     edx, DN * 4
    call    gpu_dma_copy
    inc     r15d                                ; 5: launch
    lea     rdi, [lp]
    xor     eax, eax
    mov     ecx, LP_SIZE / 8
    rep     stosq
    lea     rsi, [lp]
    mov     dword [rsi + LP_GRID_X], N / 256
    mov     dword [rsi + LP_GRID_Y], 1
    mov     dword [rsi + LP_GRID_Z], 1
    mov     dword [rsi + LP_BLOCK_X], 256
    mov     dword [rsi + LP_BLOCK_Y], 1
    mov     dword [rsi + LP_BLOCK_Z], 1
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
    lea     r8, [rbx + W_CB0 + 0x140]       ; the parameters, at the cubin's offsets
    mov     [r8 + 0], r12                       ; x
    mov     [r8 + 8], rbp                       ; dst
    mov     eax, [scale_f]
    mov     [r8 + 16], eax                      ; scale
    mov     dword [r8 + 20], 0                  ; bias
    mov     dword [r8 + 24], N                  ; k
    lea     rdi, [r8 + 28]
    mov     esi, NE0
    call    fastdiv                             ; ne0
    lea     rdi, [rbx + W_CB0 + 0x140 + 40]
    mov     esi, NE1
    call    fastdiv                             ; ne1
    lea     rdi, [rbx + W_CB0 + 0x140 + 52]
    mov     esi, NE2
    call    fastdiv                             ; ne2
    lea     r8, [rbx + W_CB0 + 0x140]
    mov     dword [r8 + 64], NE0                ; s01 (the source is contiguous)
    mov     dword [r8 + 68], NE0 * NE1          ; s02
    mov     dword [r8 + 72], NE0 * NE1 * NE2    ; s03
    mov     dword [r8 + 76], ROW                ; s1 (the destination's rows padded)
    mov     dword [r8 + 80], ROW * NE1          ; s2
    mov     dword [r8 + 84], ROW * NE1 * NE2    ; s3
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
    inc     r15d                                ; 6: read back and compare with the CPU, position by position
%ifdef SELFTEST
    call    emulate                             ; r13 still holds the marker: the emulated kernel writes into it
%ifdef SELFTEST_BREAK
    xor     dword [r13 + (ROW * 3 + 5) * 4], 1  ; one value off by its last bit
%endif
%else
    mov     rdi, r13
    mov     rsi, rbp
    mov     edx, DN * 4
    call    gpu_dma_copy
%endif
    mov     rsi, [rng]                          ; the host copy of x
    xor     ecx, ecx                            ; destination float
    xor     edx, edx                            ; value positions still holding the marker
    xor     r9d, r9d                            ; source element, in order
.chk:
    cmp     ecx, DN
    jae     .done
    mov     eax, ecx
    xor     r10d, r10d
    push    rdx
    xor     edx, edx
    mov     r11d, ROW
    div     r11d                                ; edx = i0 (or padding)
    mov     r10d, edx
    pop     rdx
    mov     eax, [r13 + rcx * 4]
    cmp     r10d, NE0
    jae     .pad
    cmp     eax, MARK
    jne     .cmp
    inc     edx
    jmp     .nextv
.cmp:
    movss   xmm0, [rsi + r9 * 4]
    mulss   xmm0, [scale_f]
    addss   xmm0, [zero_f]                      ; + bias (0): a zero result takes the sign IEEE gives the sum
    movd    r8d, xmm0
    cmp     eax, r8d
    jne     .wrong
.nextv:
    inc     r9d
    inc     ecx
    jmp     .chk
.pad:
    cmp     eax, MARK                           ; padding must stay untouched
    mov     r8d, MARK
    jne     .wrong
    inc     ecx
    jmp     .chk
.done:
    cmp     edx, N
    je      .unrun
    test    edx, edx
    jnz     .marker_left
    lea     rdi, [s_ok]
    call    sys_write_str
    xor     edi, edi
    jmp     .exit
.unrun:
    lea     rdi, [s_unrun]
    call    sys_write_str
    mov     edi, 3
    jmp     .exit
.marker_left:
    xor     ecx, ecx
.find:
    mov     eax, ecx
    push    rdx
    xor     edx, edx
    mov     r11d, ROW
    div     r11d
    mov     r10d, edx
    pop     rdx
    cmp     r10d, NE0
    jae     .fnext
    cmp     dword [r13 + rcx * 4], MARK
    je      .wrong_m
.fnext:
    inc     ecx
    jmp     .find
.wrong_m:
    mov     eax, MARK
    xor     r8d, r8d
.wrong:
    mov     r12d, ecx
    mov     r13d, eax
    mov     r14d, r8d
    lea     rdi, [s_bad]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [s_got]
    call    sys_write_str
    mov     edi, r13d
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

; init_fastdiv_values (ggml-cuda common.cuh): rdi = uint3 destination, esi = d -> <mp, L, d>
fastdiv:
    xor     ecx, ecx                            ; L = ceil(log2(d))
.l:
    mov     eax, 1
    shl     eax, cl
    cmp     eax, esi
    jae     .have
    inc     ecx
    jmp     .l
.have:
    mov     eax, 1
    shl     rax, cl                             ; 1 << L (64-bit)
    mov     r8d, esi
    sub     rax, r8                             ; (1 << L) - d
    shl     rax, 32                             ; * 2^32
    xor     edx, edx
    div     r8                                  ; / d
    inc     eax                                 ; + 1, as uint32
    mov     [rdi], eax
    mov     [rdi + 4], ecx
    mov     [rdi + 8], esi
    ret

%ifdef SELFTEST
; scale_f32 on the CPU, from the parameter block in the constant bank (rbx + W_CB0 + 0x140) and the host copy of x:
; i -> fast_div_modulo by ne0, ne1, ne2 (umulhi, add, shift, as ggml's fastdiv) -> i_src, i_dst -> scale * x + bias
emulate:
    push    rbx
    push    r12
    push    r14
    push    r15
    lea     r15, [rbx + W_CB0 + 0x140]
    mov     r14, [rng]                          ; x (host copy)
    xor     r12d, r12d                          ; i
.e:
    cmp     r12d, [r15 + 24]                    ; k
    jae     .ed
    mov     eax, r12d
    lea     rdi, [r15 + 28]
    call    fdm                                 ; eax = i / ne0, edx = i0
    mov     r8d, edx                            ; i0
    lea     rdi, [r15 + 40]
    call    fdm
    mov     r9d, edx                            ; i1
    lea     rdi, [r15 + 52]
    call    fdm
    mov     r10d, edx                           ; i2
    mov     r11d, eax                           ; i3
    ; i_src = i0 + i1 * s01 + i2 * s02 + i3 * s03
    mov     eax, r9d
    imul    eax, [r15 + 64]
    mov     ecx, r10d
    imul    ecx, [r15 + 68]
    add     eax, ecx
    mov     ecx, r11d
    imul    ecx, [r15 + 72]
    add     eax, ecx
    add     eax, r8d
    movss   xmm0, [r14 + rax * 4]
    mulss   xmm0, [r15 + 16]                    ; scale
    addss   xmm0, [r15 + 20]                    ; + bias
    ; i_dst = i0 + i1 * s1 + i2 * s2 + i3 * s3
    mov     eax, r9d
    imul    eax, [r15 + 76]
    mov     ecx, r10d
    imul    ecx, [r15 + 80]
    add     eax, ecx
    mov     ecx, r11d
    imul    ecx, [r15 + 84]
    add     eax, ecx
    add     eax, r8d
    movss   [r13 + rax * 4], xmm0
    inc     r12d
    jmp     .e
.ed:
    pop     r15
    pop     r14
    pop     r12
    pop     rbx
    ret

; fast_div_modulo(eax = n, rdi = <mp, L, d>) -> eax = n / d, edx = n % d (ggml: hi = umulhi(n, mp); q = (hi + n) >> L)
fdm:
    mov     r11d, eax                           ; n
    mov     ecx, [rdi]                          ; mp
    mul     ecx                                 ; edx:eax = n * mp
    mov     eax, edx                            ; hi
    add     eax, r11d                           ; hi + n (32-bit, as on the card)
    mov     ecx, [rdi + 4]
    shr     eax, cl                             ; q
    mov     edx, eax
    imul    edx, [rdi + 8]
    neg     edx
    add     edx, r11d                           ; n - q * d
    ret
%endif
