; smoke_sm61.asm - out[tid] = tid * 3 + base (p106/kernels_src/smoke.ptx, compiled by ptxas -arch=sm_61, imported by
; p106/tools/sm61/import_cubin.py; NASM rebuilds the ptxas bytes exactly). Parameters: out (u64) at c[0x0][0x140],
; base (u32) at c[0x0][0x148]. The first instruction loads the stack pointer from c[0x0][0x20] (docs/cbuf0_layout.md).
%include "sass_sm61_forms.inc"

section .rodata
align 128
global k_smoke_sm61, k_smoke_sm61_end
; ---- smoke
k_smoke_sm61:
%define S61_KBASE k_smoke_sm61
    S61_CTRL S61C(6,1,7,7,0,0), S61C(0,1,7,7,0,0), S61C(15,1,0,7,0,0)
    MOV__RC 7, 0, 1, 0, 0x20                                 ; MOV R1, c[0x0][0x20]
    MOV32I__RI 7, 0, 5, 3                                    ; MOV32I R5, 0x3
    S2R__RSR_TID_X 7, 0, 0                                   ; S2R R0, SR_TID.X
    S61_CTRL S61C(1,0,7,7,1,0), S61C(1,1,7,7,0,1), S61C(5,0,7,7,0,0)
    SHR_U32__RRI 7, 0, 3, 0, 0x1e                            ; SHR.U32 R3, R0, 0x1e
    XMAD__RRRC 7, 0, 5, 0, 5, 0, 0x148                       ; XMAD R5, R0.reuse, R5, c[0x0][0x148]
    ISCADD__R_CCRCI 7, 0, 2, 0, 0, 0x140, 2                  ; ISCADD R2.CC, R0, c[0x0][0x140], 0x2
    S61_CTRL S61C(1,0,7,7,0,0), S61C(2,0,7,7,0,0), S61C(5,1,7,7,0,0)
    XMAD_PSL__RR_H1IR 7, 0, 0, 0, 3, 5                       ; XMAD.PSL R0, R0.H1, 0x3, R5
    IADD_X__RRC 7, 0, 3, 3, 0, 0x144                         ; IADD.X R3, R3, c[0x0][0x144]
    STG_E__MRR 7, 0, 2, 0                                    ; STG.E [R2], R0
    S61_CTRL S61C(13,0,7,7,0,0), S61C(15,1,7,7,0,0), S61C(15,1,7,7,0,0)
    NOP 7, 0                                                 ; NOP
    EXIT 7, 0                                                ; EXIT
.a78:
    BRA__L 7, 0, .a78                                        ; BRA `(.L_x_0)
%undef S61_KBASE
k_smoke_sm61_end:
