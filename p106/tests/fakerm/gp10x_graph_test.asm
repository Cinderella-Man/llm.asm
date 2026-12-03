; ============================================================================
; gp10x_graph_test.asm - a launch graph of every kernel in a module image (test_module), built once with
; gp10x_graph.asm and run three times, each run patching the first parameter word of every kernel with that run's
; value (1000, 1001, 1002) before the one push buffer replays the list. Prints "graph runs ok: 3 x N" and exits 0.
; Under p106/tests/fakerm/fakerm the kernels do not run; the fake GPU logs each launch's descriptor and constant bank
; (check_fakerm.py --graph).
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_init, gpu_wait_u64, g_gpu_verbose
extern sys_write_str, sys_print_u64, sys_print_hex64
extern gp10x_module_load, gp10x_module_kernel, gp10x_graph_build, gp10x_graph_run
extern test_module

%define MK_PARAM_BYTES  44
%define GN_SIZE         64
%define GG_SEM          40
%define RUNS            3

section .rodata
s_fail:     db "graph test failed at step ", 0
s_ok:       db "graph runs ok: 3 x ", 0
s_nl:       db 10, 0

section .bss
alignb 16
mr:         resb 64
graph:      resb 64
nodes:      resb GN_SIZE * 512
patches:    resb 16 * 512
params:     resb 1024               ; the template: zeros
pos:        resd 1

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
    mov     r15d, 1                             ; step, for the failure line
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jnz     .fail
    inc     r15d
    lea     rdi, [test_module]
    lea     rsi, [mr]
    call    gp10x_module_load
    test    rax, rax
    jnz     .fail
    inc     r15d
    ; one node per kernel: grid 1, block 32, the zero template, one patch: the first parameter word from pos
    mov     r14d, [test_module + 4]
    xor     r12d, r12d
.node:
    cmp     r12d, r14d
    jae     .built
    imul    rbx, r12, GN_SIZE
    lea     rax, [nodes]
    add     rbx, rax
    lea     rax, [mr]
    mov     [rbx + 0], rax
    mov     [rbx + 8], r12d
    mov     dword [rbx + 12], 1
    mov     dword [rbx + 16], 1
    mov     dword [rbx + 20], 1
    mov     dword [rbx + 24], 32
    mov     dword [rbx + 28], 1
    mov     dword [rbx + 32], 1
    mov     dword [rbx + 36], 0
    lea     rax, [params]
    mov     [rbx + 40], rax
    lea     rdi, [mr]
    mov     esi, r12d
    call    gp10x_module_kernel
    mov     eax, [rax + MK_PARAM_BYTES]
    mov     [rbx + 48], eax
    mov     dword [rbx + 52], 1
    imul    rcx, r12, 16
    lea     rax, [patches]
    add     rcx, rax
    mov     dword [rcx + 0], 0                  ; offset
    mov     dword [rcx + 4], 4                  ; bytes
    lea     rax, [pos]
    mov     [rcx + 8], rax
    mov     [rbx + 56], rcx
    inc     r12d
    jmp     .node
.built:
    lea     rbx, [graph]
    lea     rax, [nodes]
    mov     [rbx + 0], rax
    mov     [rbx + 8], r14d
    mov     dword [rbx + 12], 0                 ; card 0
    mov     rdi, rbx
    call    gp10x_graph_build
    test    rax, rax
    jnz     .fail
    inc     r15d
    xor     r13d, r13d                          ; run
.run:
    cmp     r13d, RUNS
    jae     .done
    lea     eax, [r13 + 1000]
    mov     [pos], eax
    lea     rdi, [graph]
    call    gp10x_graph_run
    mov     rsi, rax
    lea     rbx, [graph]
    mov     rdi, [rbx + GG_SEM]
    call    gpu_wait_u64
    inc     r13d
    jmp     .run
.done:
    lea     rdi, [s_ok]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [s_nl]
    call    sys_write_str
    xor     edi, edi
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
