; imported from llama-server.1.sm_61.cubin by p106/tools/sm61/import_cubin.py
%include "sass_sm61_forms.inc"

; ---- _Z22k_compute_batched_ptrsPKvS0_PcPS0_PPvlllmmmmmmll
sm61_fn0:
%define S61_KBASE sm61_fn0
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,1,0,7,0,0), S61C(1,1,1,7,0,0)
    MOV__RC 7, 0, 1, 0, 0x20                                 ; MOV R1, c[0x0][0x20]
    S2R__RSR_CTAID_X 7, 0, 0                                 ; S2R R0, SR_CTAID.X
    S2R__RSR_TID_X 7, 0, 2                                   ; S2R R2, SR_TID.X
    S61_CTRL S61C(1,1,2,7,0,0), S61C(13,1,3,7,0,0), S61C(1,1,7,7,1,1)
    S2R__RSR_CTAID_Y 7, 0, 6                                 ; S2R R6, SR_CTAID.Y
    S2R__RSR_TID_Y 7, 0, 3                                   ; S2R R3, SR_TID.Y
    XMAD_MRG__RRC_H1R 7, 0, 5, 0, 0, 8, 0xff                 ; XMAD.MRG R5, R0.reuse, c[0x0] [0x8].H1, RZ
    S61_CTRL S61C(1,1,7,7,2,0), S61C(5,0,7,7,4,0), S61C(1,1,7,7,0,0)
    XMAD__RRCR 7, 0, 2, 0, 0, 8, 2                           ; XMAD R2, R0, c[0x0] [0x8], R2
    XMAD_MRG__RRC_H1R 7, 0, 4, 6, 0, 0xc, 0xff               ; XMAD.MRG R4, R6, c[0x0] [0xc].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0, 0, 5, 2               ; XMAD.PSL.CBCC R0, R0.H1, R5.H1, R2
    S61_CTRL S61C(5,1,7,7,8,1), S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0)
    XMAD__RRCR 7, 0, 3, 6, 0, 0xc, 3                         ; XMAD R3, R6.reuse, c[0x0] [0xc], R3
    IADD__R_CCRNC 7, 0, 0xff, 0, 0, 0x170                    ; IADD RZ.CC, R0, -c[0x0][0x170]
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 6, 6, 4, 3               ; XMAD.PSL.CBCC R6, R6.H1, R4.H1, R3
    S61_CTRL S61C(1,1,7,7,0,0), S61C(12,0,7,7,0,0), S61C(13,0,7,7,0,0)
    ISETP_GE_X_AND__PPRCP 7, 0, 0, 7, 0xff, 0, 0x174, 7      ; ISETP.GE.X.AND P0, PT, RZ, c[0x0][0x174], PT
    IADD__R_CCRNC 7, 0, 0xff, 6, 0, 0x168                    ; IADD RZ.CC, R6, -c[0x0][0x168]
    ISETP_GE_X_OR__PPRCP 7, 0, 0, 7, 0xff, 0, 0x16c, 0       ; ISETP.GE.X.OR P0, PT, RZ, c[0x0][0x16c], P0
    S61_CTRL S61C(13,1,7,7,0,0), S61C(13,0,7,7,0,0), S61C(13,1,7,7,0,0)
    EXIT 0, 0                                                ; @P0 EXIT
    ISETP_NE_U32_AND__PPRCP 7, 0, 0, 7, 0xff, 0, 0x1bc, 7    ; ISETP.NE.U32.AND P0, PT, RZ, c[0x0][0x1bc], PT
    BRA__L 0, 1, .a118                                       ; @!P0 BRA `(.L_x_0)
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    MOV__RR 7, 0, 0xd, 0                                     ; MOV R13, R0
    MOV__RR 7, 0, 8, 0xff                                    ; MOV R8, RZ
    MOV__RC 7, 0, 9, 0, 0x1b8                                ; MOV R9, c[0x0][0x1b8]
    S61_CTRL S61C(6,1,7,7,0,0), S61C(13,1,7,7,0,0), S61C(1,1,7,7,0,0)
    MOV__RC 7, 0, 7, 0, 0x1bc                                ; MOV R7, c[0x0][0x1bc]
    CAL__L 7, 0, .a8f0                                       ; CAL `($__internal_0_$__cuda_sm20_div_s64)
    MOV__RR 7, 0, 2, 4                                       ; MOV R2, R4
    S61_CTRL S61C(0,1,7,7,0,0), S61C(13,1,7,7,0,0), S61C(13,1,0,7,0,0)
    MOV__RR 7, 0, 3, 5                                       ; MOV R3, R5
    BRA__L 7, 0, .a268                                       ; BRA `(.L_x_1)
.a118:
    I2F_F32_U32_RP__RC 7, 0, 2, 0, 0x1b8                     ; I2F.F32.U32.RP R2, c[0x0] [0x1b8]
    S61_CTRL S61C(13,1,0,7,1,0), S61C(2,1,7,7,1,0), S61C(13,1,0,7,0,0)
    MUFU_RCP__RR 7, 0, 2, 2                                  ; MUFU.RCP R2, R2
    IADD32I__RRI 7, 0, 3, 2, 0xffffffe                       ; IADD32I R3, R2, 0xffffffe
    F2I_FTZ_U32_F32_TRUNC__RR 7, 0, 3, 3                     ; F2I.FTZ.U32.F32.TRUNC R3, R3
    S61_CTRL S61C(1,1,7,7,1,1), S61C(6,1,7,7,0,1), S61C(6,1,7,7,0,1)
    XMAD__RRCR 7, 0, 4, 3, 0, 0x1b8, 0xff                    ; XMAD R4, R3.reuse, c[0x0] [0x1b8], RZ
    XMAD_MRG__RRC_H1R 7, 0, 5, 3, 0, 0x1b8, 0xff             ; XMAD.MRG R5, R3.reuse, c[0x0] [0x1b8].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 4, 3, 5, 4               ; XMAD.PSL.CBCC R4, R3.H1.reuse, R5.H1, R4
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3)
    IADD__RNRR 7, 0, 9, 4, 0xff                              ; IADD R9, -R4, RZ
    XMAD__RRRR 7, 0, 4, 3, 9, 0xff                           ; XMAD R4, R3, R9, RZ
    XMAD__RRR_H1R 7, 0, 5, 3, 9, 0xff                        ; XMAD R5, R3.reuse, R9.H1.reuse, RZ
    S61_CTRL S61C(4,1,7,7,0,3), S61C(6,1,7,7,0,0), S61C(6,1,7,7,0,0)
    XMAD__RR_H1R_H1R 7, 0, 7, 3, 9, 3                        ; XMAD R7, R3.H1.reuse, R9.H1.reuse, R3
    XMAD_CHI__RR_H1RR 7, 0, 4, 3, 9, 4                       ; XMAD.CHI R4, R3.H1, R9, R4
    IADD3_RS__RRRR 7, 0, 2, 4, 5, 7                          ; IADD3.RS R2, R4, R5, R7
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,0,7,7,0,0), S61C(4,1,7,7,0,3)
    XMAD__RRRR 7, 0, 5, 2, 0, 0xff                           ; XMAD R5, R2.reuse, R0.reuse, RZ
    XMAD__RRR_H1R 7, 0, 3, 2, 0, 0xff                        ; XMAD R3, R2, R0.H1, RZ
    XMAD__RR_H1R_H1R 7, 0, 4, 2, 0, 0xff                     ; XMAD R4, R2.H1.reuse, R0.H1.reuse, RZ
    S61_CTRL S61C(13,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(6,1,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 2, 2, 0, 5                       ; XMAD.CHI R2, R2.H1, R0, R5
    IADD3_RS__RRRR 7, 0, 2, 2, 3, 4                          ; IADD3.RS R2, R2, R3, R4
    IADD__RNRR 7, 0, 3, 2, 0xff                              ; IADD R3, -R2, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(6,1,7,7,0,1), S61C(1,0,7,7,0,0)
    XMAD__RRCR 7, 0, 4, 3, 0, 0x1b8, 0                       ; XMAD R4, R3.reuse, c[0x0] [0x1b8], R0
    XMAD_MRG__RRC_H1R 7, 0, 5, 3, 0, 0x1b8, 0xff             ; XMAD.MRG R5, R3.reuse, c[0x0] [0x1b8].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 3, 3, 5, 4               ; XMAD.PSL.CBCC R3, R3.H1, R5.H1, R4
    S61_CTRL S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(12,0,7,7,0,0)
    MOV__RC 7, 0, 4, 0, 0x1b8                                ; MOV R4, c[0x0][0x1b8]
    ISETP_GE_U32_AND__PPRCP 7, 0, 0, 7, 3, 0, 0x1b8, 7       ; ISETP.GE.U32.AND P0, PT, R3, c[0x0][0x1b8], PT
    ISETP_EQ_U32_AND__PPRRP 7, 0, 2, 7, 4, 0xff, 7           ; ISETP.EQ.U32.AND P2, PT, R4, RZ, PT
    S61_CTRL S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD__RRNC 0, 0, 3, 3, 0, 0x1b8                          ; @P0 IADD R3, R3, -c[0x0][0x1b8]
    IADD32I__RRI 0, 0, 2, 2, 1                               ; @P0 IADD32I R2, R2, 0x1
    ISETP_GE_U32_AND__PPRCP 7, 0, 1, 7, 3, 0, 0x1b8, 7       ; ISETP.GE.U32.AND P1, PT, R3, c[0x0][0x1b8], PT
    S61_CTRL S61C(12,0,7,7,0,0), S61C(1,0,7,7,0,0), S61C(6,1,7,7,0,0)
    MOV__RR 7, 0, 3, 0xff                                    ; MOV R3, RZ
    IADD32I__RRI 1, 0, 2, 2, 1                               ; @P1 IADD32I R2, R2, 0x1
    LOP_PASS_B__RRTC 2, 0, 2, 0xff, 0, 0x1b8                 ; @P2 LOP.PASS_B R2, RZ, ~c[0x0][0x1b8]
    S61_CTRL S61C(13,0,7,7,0,0), S61C(13,1,7,7,0,0), S61C(1,1,7,7,0,0)
.a268:
    ISETP_NE_U32_AND__PPRCP 7, 0, 0, 7, 0xff, 0, 0x1b4, 7    ; ISETP.NE.U32.AND P0, PT, RZ, c[0x0][0x1b4], PT
    BRA__L 0, 1, .a2b8                                       ; @!P0 BRA `(.L_x_2)
    MOV__RR 7, 0, 0xd, 6                                     ; MOV R13, R6
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(6,1,7,7,0,0)
    MOV__RR 7, 0, 8, 0xff                                    ; MOV R8, RZ
    MOV__RC 7, 0, 9, 0, 0x1b0                                ; MOV R9, c[0x0][0x1b0]
    MOV__RC 7, 0, 7, 0, 0x1b4                                ; MOV R7, c[0x0][0x1b4]
    S61_CTRL S61C(13,1,7,7,0,0), S61C(13,1,7,7,0,0), S61C(13,1,0,7,0,0)
    CAL__L 7, 0, .a8f0                                       ; CAL `($__internal_0_$__cuda_sm20_div_s64)
    BRA__L 7, 0, .a408                                       ; BRA `(.L_x_3)
.a2b8:
    I2F_F32_U32_RP__RC 7, 0, 4, 0, 0x1b0                     ; I2F.F32.U32.RP R4, c[0x0] [0x1b0]
    S61_CTRL S61C(13,1,0,7,1,0), S61C(2,1,7,7,1,0), S61C(13,1,0,7,0,0)
    MUFU_RCP__RR 7, 0, 4, 4                                  ; MUFU.RCP R4, R4
    IADD32I__RRI 7, 0, 5, 4, 0xffffffe                       ; IADD32I R5, R4, 0xffffffe
    F2I_FTZ_U32_F32_TRUNC__RR 7, 0, 5, 5                     ; F2I.FTZ.U32.F32.TRUNC R5, R5
    S61_CTRL S61C(1,1,7,7,1,1), S61C(6,1,7,7,0,1), S61C(6,1,7,7,0,1)
    XMAD__RRCR 7, 0, 7, 5, 0, 0x1b0, 0xff                    ; XMAD R7, R5.reuse, c[0x0] [0x1b0], RZ
    XMAD_MRG__RRC_H1R 7, 0, 8, 5, 0, 0x1b0, 0xff             ; XMAD.MRG R8, R5.reuse, c[0x0] [0x1b0].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 7, 5, 8, 7               ; XMAD.PSL.CBCC R7, R5.H1.reuse, R8.H1, R7
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3)
    IADD__RNRR 7, 0, 0xa, 7, 0xff                            ; IADD R10, -R7, RZ
    XMAD__RRRR 7, 0, 7, 5, 0xa, 0xff                         ; XMAD R7, R5, R10, RZ
    XMAD__RRR_H1R 7, 0, 8, 5, 0xa, 0xff                      ; XMAD R8, R5.reuse, R10.H1.reuse, RZ
    S61_CTRL S61C(4,1,7,7,0,3), S61C(6,1,7,7,0,0), S61C(6,1,7,7,0,0)
    XMAD__RR_H1R_H1R 7, 0, 9, 5, 0xa, 5                      ; XMAD R9, R5.H1.reuse, R10.H1.reuse, R5
    XMAD_CHI__RR_H1RR 7, 0, 7, 5, 0xa, 7                     ; XMAD.CHI R7, R5.H1, R10, R7
    IADD3_RS__RRRR 7, 0, 4, 7, 8, 9                          ; IADD3.RS R4, R7, R8, R9
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,0,7,7,0,0), S61C(4,1,7,7,0,3)
    XMAD__RRRR 7, 0, 7, 4, 6, 0xff                           ; XMAD R7, R4.reuse, R6.reuse, RZ
    XMAD__RRR_H1R 7, 0, 5, 4, 6, 0xff                        ; XMAD R5, R4, R6.H1, RZ
    XMAD__RR_H1R_H1R 7, 0, 8, 4, 6, 0xff                     ; XMAD R8, R4.H1.reuse, R6.H1.reuse, RZ
    S61_CTRL S61C(13,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(6,1,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 7, 4, 6, 7                       ; XMAD.CHI R7, R4.H1, R6, R7
    IADD3_RS__RRRR 7, 0, 4, 7, 5, 8                          ; IADD3.RS R4, R7, R5, R8
    IADD__RNRR 7, 0, 5, 4, 0xff                              ; IADD R5, -R4, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(6,1,7,7,0,1), S61C(1,0,7,7,0,0)
    XMAD__RRCR 7, 0, 7, 5, 0, 0x1b0, 6                       ; XMAD R7, R5.reuse, c[0x0] [0x1b0], R6
    XMAD_MRG__RRC_H1R 7, 0, 8, 5, 0, 0x1b0, 0xff             ; XMAD.MRG R8, R5.reuse, c[0x0] [0x1b0].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 5, 5, 8, 7               ; XMAD.PSL.CBCC R5, R5.H1, R8.H1, R7
    S61_CTRL S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(12,0,7,7,0,0)
    MOV__RC 7, 0, 7, 0, 0x1b0                                ; MOV R7, c[0x0][0x1b0]
    ISETP_GE_U32_AND__PPRCP 7, 0, 0, 7, 5, 0, 0x1b0, 7       ; ISETP.GE.U32.AND P0, PT, R5, c[0x0][0x1b0], PT
    ISETP_EQ_U32_AND__PPRRP 7, 0, 2, 7, 7, 0xff, 7           ; ISETP.EQ.U32.AND P2, PT, R7, RZ, PT
    S61_CTRL S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD__RRNC 0, 0, 5, 5, 0, 0x1b0                          ; @P0 IADD R5, R5, -c[0x0][0x1b0]
    IADD32I__RRI 0, 0, 4, 4, 1                               ; @P0 IADD32I R4, R4, 0x1
    ISETP_GE_U32_AND__PPRCP 7, 0, 1, 7, 5, 0, 0x1b0, 7       ; ISETP.GE.U32.AND P1, PT, R5, c[0x0][0x1b0], PT
    S61_CTRL S61C(12,0,7,7,0,0), S61C(1,0,7,7,0,0), S61C(6,1,7,7,0,0)
    MOV__RR 7, 0, 5, 0xff                                    ; MOV R5, RZ
    IADD32I__RRI 1, 0, 4, 4, 1                               ; @P1 IADD32I R4, R4, 0x1
    LOP_PASS_B__RRTC 2, 0, 4, 0xff, 0, 0x1b0                 ; @P2 LOP.PASS_B R4, RZ, ~c[0x0][0x1b0]
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
.a408:
    XMAD__RRCR 7, 0, 7, 2, 0, 0x188, 0xff                    ; XMAD R7, R2.reuse, c[0x0] [0x188], RZ
    XMAD_MRG__RRC_H1R 7, 0, 8, 2, 0, 0x188, 0xff             ; XMAD.MRG R8, R2.reuse, c[0x0] [0x188].H1, RZ
    XMAD__RRCR 7, 0, 0xd, 2, 0, 0x18c, 0xff                  ; XMAD R13, R2.reuse, c[0x0] [0x18c], RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,0,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0xf, 2, 0, 0x18c, 0xff           ; XMAD.MRG R15, R2, c[0x0] [0x18c].H1, RZ
    XMAD__RRCR 7, 0, 0xb, 3, 0, 0x188, 0xff                  ; XMAD R11, R3.reuse, c[0x0] [0x188], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0xc, 3, 0, 0x188, 0xff           ; XMAD.MRG R12, R3, c[0x0] [0x188].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD__RRCR 7, 0, 9, 2, 0, 0x188, 0xff                    ; XMAD R9, R2.reuse, c[0x0] [0x188], RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 7, 2, 8, 7               ; XMAD.PSL.CBCC R7, R2.H1.reuse, R8.H1, R7
    XMAD__RRCR 7, 0, 0xe, 4, 0, 0x180, 0xff                  ; XMAD R14, R4.reuse, c[0x0] [0x180], RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0x11, 4, 0, 0x180, 0xff          ; XMAD.MRG R17, R4.reuse, c[0x0] [0x180].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 8, 2, 0xf, 0xd           ; XMAD.PSL.CBCC R8, R2.H1, R15.H1, R13
    XMAD__RRCR 7, 0, 0xd, 4, 0, 0x180, 0xff                  ; XMAD R13, R4, c[0x0] [0x180], RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 3, 3, 0xc, 0xb           ; XMAD.PSL.CBCC R3, R3.H1, R12.H1, R11
    XMAD__RRC_H1R 7, 0, 0xa, 2, 0, 0x188, 0xff               ; XMAD R10, R2.reuse, c[0x0] [0x188].H1, RZ
    XMAD__RR_H1C_H1R 7, 0, 0xb, 2, 0, 0x188, 0xff            ; XMAD R11, R2.H1.reuse, c[0x0] [0x188].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_CHI__RR_H1CR 7, 0, 9, 2, 0, 0x188, 9                ; XMAD.CHI R9, R2.H1, c[0x0] [0x188], R9
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 2, 4, 0x11, 0xe          ; XMAD.PSL.CBCC R2, R4.H1, R17.H1, R14
    XMAD__RRCR 7, 0, 0xf, 5, 0, 0x180, 0xff                  ; XMAD R15, R5, c[0x0] [0x180], RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD_MRG__RRC_H1R 7, 0, 0x11, 5, 0, 0x180, 0xff          ; XMAD.MRG R17, R5, c[0x0] [0x180].H1, RZ
    XMAD__RRC_H1R 7, 0, 0xc, 4, 0, 0x180, 0xff               ; XMAD R12, R4.reuse, c[0x0] [0x180].H1, RZ
    XMAD__RR_H1C_H1R 7, 0, 0xe, 4, 0, 0x180, 0xff            ; XMAD R14, R4.H1.reuse, c[0x0] [0x180].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,0,7,7,0,0)
    XMAD__RRCR 7, 0, 0x12, 4, 0, 0x184, 0xff                 ; XMAD R18, R4.reuse, c[0x0] [0x184], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0x13, 4, 0, 0x184, 0xff          ; XMAD.MRG R19, R4.reuse, c[0x0] [0x184].H1, RZ
    XMAD_CHI__RR_H1CR 7, 0, 0xd, 4, 0, 0x180, 0xd            ; XMAD.CHI R13, R4.H1, c[0x0] [0x180], R13
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD3_RS__RRRR 7, 0, 9, 9, 0xa, 0xb                      ; IADD3.RS R9, R9, R10, R11
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xa, 5, 0x11, 0xf        ; XMAD.PSL.CBCC R10, R5.H1, R17.H1, R15
    XMAD__RRCR 7, 0, 0x15, 0, 0, 0x168, 0xff                 ; XMAD R21, R0, c[0x0] [0x168], RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    IADD__R_CCRR 7, 0, 7, 7, 2                               ; IADD R7.CC, R7, R2
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 4, 4, 0x13, 0x12         ; XMAD.PSL.CBCC R4, R4.H1, R19.H1, R18
    IADD3_RS__RRRR 7, 0, 5, 0xd, 0xc, 0xe                    ; IADD3.RS R5, R13, R12, R14
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1)
    XMAD__RRC_H1R 7, 0, 0x10, 0, 0, 0x168, 0xff              ; XMAD R16, R0.reuse, c[0x0] [0x168].H1, RZ
    IADD3__RRRR 7, 0, 8, 8, 9, 3                             ; IADD3 R8, R8, R9, R3
    XMAD__RR_H1C_H1R 7, 0, 0x16, 0, 0, 0x168, 0xff           ; XMAD R22, R0.H1.reuse, c[0x0] [0x168].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD__RRCR 7, 0, 0x17, 0, 0, 0x16c, 0xff                 ; XMAD R23, R0.reuse, c[0x0] [0x16c], RZ
    XMAD_CHI__RR_H1CR 7, 0, 0x15, 0, 0, 0x168, 0x15          ; XMAD.CHI R21, R0.H1, c[0x0] [0x168], R21
    IADD3__RRRR 7, 0, 2, 4, 5, 0xa                           ; IADD3 R2, R4, R5, R10
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0x19, 0, 0, 0x16c, 0xff          ; XMAD.MRG R25, R0.reuse, c[0x0] [0x16c].H1, RZ
    XMAD__RRCR 7, 0, 3, 0, 0, 0x168, 0xff                    ; XMAD R3, R0.reuse, c[0x0] [0x168], RZ
    XMAD_MRG__RRC_H1R 7, 0, 9, 0, 0, 0x168, 0xff             ; XMAD.MRG R9, R0, c[0x0] [0x168].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD__RRCR 7, 0, 0xd, 6, 0, 0x190, 0xff                  ; XMAD R13, R6, c[0x0] [0x190], RZ
    IADD3_RS__RRRR 7, 0, 0xb, 0x15, 0x10, 0x16               ; IADD3.RS R11, R21, R16, R22
    IADD_X__RRR 7, 0, 8, 8, 2                                ; IADD.X R8, R8, R2
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xc, 0, 0x19, 0x17       ; XMAD.PSL.CBCC R12, R0.H1.reuse, R25.H1, R23
    XMAD__RRCR 7, 0, 2, 0, 0, 0x198, 0xff                    ; XMAD R2, R0.reuse, c[0x0] [0x198], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0xf, 6, 0, 0x190, 0xff           ; XMAD.MRG R15, R6.reuse, c[0x0] [0x190].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 3, 0, 9, 3               ; XMAD.PSL.CBCC R3, R0.H1.reuse, R9.H1, R3
    XMAD__RRCR 7, 0, 4, 6, 0, 0x190, 0xff                    ; XMAD R4, R6, c[0x0] [0x190], RZ
    XMAD__RRCR 7, 0, 0xe, 0, 0, 0x198, 0xff                  ; XMAD R14, R0, c[0x0] [0x198], RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0x11, 0, 0, 0x198, 0xff          ; XMAD.MRG R17, R0.reuse, c[0x0] [0x198].H1, RZ
    IADD__RRR 7, 0, 9, 0xc, 0xb                              ; IADD R9, R12, R11
    XMAD_CHI__RR_H1CR 7, 0, 0x13, 0, 0, 0x198, 2             ; XMAD.CHI R19, R0.H1, c[0x0] [0x198], R2
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,0,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xa, 6, 0xf, 0xd         ; XMAD.PSL.CBCC R10, R6.H1.reuse, R15.H1, R13
    XMAD_CHI__RR_H1CR 7, 0, 0xb, 6, 0, 0x190, 4              ; XMAD.CHI R11, R6.H1.reuse, c[0x0] [0x190], R4
    IADD__R_CCRR 7, 0, 2, 6, 3                               ; IADD R2.CC, R6, R3
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD__RRCR 7, 0, 0xd, 6, 0, 0x194, 0xff                  ; XMAD R13, R6.reuse, c[0x0] [0x194], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0xf, 6, 0, 0x194, 0xff           ; XMAD.MRG R15, R6.reuse, c[0x0] [0x194].H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 4, 0, 0x11, 0xe          ; XMAD.PSL.CBCC R4, R0.H1.reuse, R17.H1, R14
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD__RRC_H1R 7, 0, 0xc, 6, 0, 0x190, 0xff               ; XMAD R12, R6.reuse, c[0x0] [0x190].H1, RZ
    XMAD__RR_H1C_H1R 7, 0, 5, 6, 0, 0x190, 0xff              ; XMAD R5, R6.H1, c[0x0] [0x190].H1, RZ
    XMAD__RRC_H1R 7, 0, 0x10, 0, 0, 0x198, 0xff              ; XMAD R16, R0, c[0x0] [0x198].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD__RR_H1C_H1R 7, 0, 0x12, 0, 0, 0x198, 0xff           ; XMAD R18, R0.H1.reuse, c[0x0] [0x198].H1, RZ
    XMAD__RRCR 7, 0, 0x15, 0, 0, 0x19c, 0xff                 ; XMAD R21, R0.reuse, c[0x0] [0x19c], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0x16, 0, 0, 0x19c, 0xff          ; XMAD.MRG R22, R0, c[0x0] [0x19c].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    IADD_X__RRR 7, 0, 9, 0xff, 9                             ; IADD.X R9, RZ, R9
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 3, 6, 0xf, 0xd           ; XMAD.PSL.CBCC R3, R6.H1, R15.H1, R13
    IADD__R_CCRR 7, 0, 0xa, 0xa, 4                           ; IADD R10.CC, R10, R4
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    IADD3_RS__RRRR 7, 0, 0xc, 0xb, 0xc, 5                    ; IADD3.RS R12, R11, R12, R5
    XMAD__RRCR 7, 0, 0xd, 6, 0, 0x1a0, 0xff                  ; XMAD R13, R6.reuse, c[0x0] [0x1a0], RZ
    XMAD_MRG__RRC_H1R 7, 0, 4, 6, 0, 0x1a0, 0xff             ; XMAD.MRG R4, R6.reuse, c[0x0] [0x1a0].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xb, 0, 0x16, 0x15       ; XMAD.PSL.CBCC R11, R0.H1, R22.H1, R21
    IADD3_RS__RRRR 7, 0, 5, 0x13, 0x10, 0x12                 ; IADD3.RS R5, R19, R16, R18
    XMAD__RRCR 7, 0, 0xf, 6, 0, 0x1a4, 0xff                  ; XMAD R15, R6, c[0x0] [0x1a4], RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0x10, 6, 0, 0x1a4, 0xff          ; XMAD.MRG R16, R6.reuse, c[0x0] [0x1a4].H1, RZ
    XMAD__RRCR 7, 0, 0x11, 0, 0, 0x1a8, 0xff                 ; XMAD R17, R0.reuse, c[0x0] [0x1a8], RZ
    XMAD_MRG__RRC_H1R 7, 0, 0x12, 0, 0, 0x1a8, 0xff          ; XMAD.MRG R18, R0, c[0x0] [0x1a8].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    IADD__RRR 7, 0, 0xc, 3, 0xc                              ; IADD R12, R3, R12
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xd, 6, 4, 0xd           ; XMAD.PSL.CBCC R13, R6.H1, R4.H1, R13
    IADD__RRR 7, 0, 3, 0xb, 5                                ; IADD R3, R11, R5
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD__RRCR 7, 0, 4, 6, 0, 0x1a0, 0xff                    ; XMAD R4, R6.reuse, c[0x0] [0x1a0], RZ
    SHL__RRI 7, 0, 0xb, 2, 3                                 ; SHL R11, R2.reuse, 0x3
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xe, 6, 0x10, 0xf        ; XMAD.PSL.CBCC R14, R6.H1, R16.H1, R15
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,0,7,7,0,0)
    SHF_L_U64__RRIR 7, 0, 9, 2, 3, 9                         ; SHF.L.U64 R9, R2, 0x3, R9
    XMAD__RRCR 7, 0, 2, 0, 0, 0x1a8, 0xff                    ; XMAD R2, R0.reuse, c[0x0] [0x1a8], RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xf, 0, 0x12, 0x11       ; XMAD.PSL.CBCC R15, R0.H1, R18.H1, R17
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    IADD_X__RRR 7, 0, 0xc, 0xc, 3                            ; IADD.X R12, R12, R3
    XMAD_CHI__RR_H1CR 7, 0, 0x11, 6, 0, 0x1a0, 4             ; XMAD.CHI R17, R6.H1.reuse, c[0x0] [0x1a0], R4
    XMAD__RRC_H1R 7, 0, 0x10, 6, 0, 0x1a0, 0xff              ; XMAD R16, R6.reuse, c[0x0] [0x1a0].H1, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    IADD__R_CCRC 7, 0, 4, 0xb, 0, 0x158                      ; IADD R4.CC, R11, c[0x0][0x158]
    XMAD__RR_H1C_H1R 7, 0, 6, 6, 0, 0x1a0, 0xff              ; XMAD R6, R6.H1, c[0x0] [0x1a0].H1, RZ
    MOV__RC 7, 0, 3, 0, 0x178                                ; MOV R3, c[0x0][0x178]
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD__RRC_H1R 7, 0, 0x13, 0, 0, 0x1a8, 0xff              ; XMAD R19, R0.reuse, c[0x0] [0x1a8].H1, RZ
    XMAD__RR_H1C_H1R 7, 0, 0x14, 0, 0, 0x1a8, 0xff           ; XMAD R20, R0.H1.reuse, c[0x0] [0x1a8].H1, RZ
    XMAD__RRCR 7, 0, 0x16, 0, 0, 0x1ac, 0xff                 ; XMAD R22, R0.reuse, c[0x0] [0x1ac], RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_MRG__RRC_H1R 7, 0, 0x17, 0, 0, 0x1ac, 0xff          ; XMAD.MRG R23, R0.reuse, c[0x0] [0x1ac].H1, RZ
    XMAD_CHI__RR_H1CR 7, 0, 0x15, 0, 0, 0x1a8, 2             ; XMAD.CHI R21, R0.H1, c[0x0] [0x1a8], R2
    IADD_X__RRC 7, 0, 5, 9, 0, 0x15c                         ; IADD.X R5, R9, c[0x0][0x15c]
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    LEA__R_CCRRI 7, 0, 2, 3, 4, 3                            ; LEA R2.CC, R3.reuse, R4, 0x3
    MOV__RC 7, 0, 0x12, 0, 0x17c                             ; MOV R18, c[0x0][0x17c]
    IADD3_RS__RRRR 7, 0, 0x10, 0x11, 0x10, 6                 ; IADD3.RS R16, R17, R16, R6
    S61_CTRL S61C(1,1,7,7,0,0), S61C(3,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x11, 0, 0x17, 0x16      ; XMAD.PSL.CBCC R17, R0.H1, R23.H1, R22
    IADD3_RS__RRRR 7, 0, 6, 0x15, 0x13, 0x14                 ; IADD3.RS R6, R21, R19, R20
    LEA_HI_X__RRRRI 7, 0, 3, 3, 5, 0x12, 3                   ; LEA.HI.X R3, R3, R5, R18, 0x3
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(6,1,7,7,0,0)
    IADD__R_CCRR 7, 0, 0xd, 0xd, 0xf                         ; IADD R13.CC, R13, R15
    IADD__RRR 7, 0, 0, 0xe, 0x10                             ; IADD R0, R14, R16
    IADD__RRR 7, 0, 6, 0x11, 6                               ; IADD R6, R17, R6
    S61_CTRL S61C(1,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(2,0,7,7,0,0)
    IADD_X__RRR 7, 0, 0, 0, 6                                ; IADD.X R0, R0, R6
    IADD__R_CCRC 7, 0, 6, 7, 0, 0x140                        ; IADD R6.CC, R7, c[0x0][0x140]
    IADD_X__RRC 7, 0, 7, 8, 0, 0x144                         ; IADD.X R7, R8, c[0x0][0x144]
    S61_CTRL S61C(0,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(2,1,7,7,0,0)
    IADD__R_CCRC 7, 0, 0x10, 0xa, 0, 0x148                   ; IADD R16.CC, R10, c[0x0][0x148]
    STG_E_64__MRR 7, 0, 4, 6                                 ; STG.E.64 [R4], R6
    IADD_X__RRC 7, 0, 0x11, 0xc, 0, 0x14c                    ; IADD.X R17, R12, c[0x0][0x14c]
    S61_CTRL S61C(0,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD__R_CCRC 7, 0, 0xc, 0xd, 0, 0x150                    ; IADD R12.CC, R13, c[0x0][0x150]
    STG_E_64__MRR 7, 0, 2, 0x10                              ; STG.E.64 [R2], R16
    IADD_X__RRC 7, 0, 0xd, 0, 0, 0x154                       ; IADD.X R13, R0, c[0x0][0x154]
    S61_CTRL S61C(6,1,7,7,0,0), S61C(2,0,7,7,0,0), S61C(5,1,7,7,0,0)
    IADD__R_CCRC 7, 0, 0xa, 0xb, 0, 0x160                    ; IADD R10.CC, R11, c[0x0][0x160]
    IADD_X__RRC 7, 0, 0xb, 9, 0, 0x164                       ; IADD.X R11, R9, c[0x0][0x164]
    STG_E_64__MRR 7, 0, 0xa, 0xc                             ; STG.E.64 [R10], R12
    S61_CTRL S61C(15,1,7,7,0,0), S61C(6,1,7,7,0,2), S61C(1,1,7,7,0,2)
    EXIT 7, 0                                                ; EXIT
.a8f0:
    IADD__R_CCRNR 7, 0, 4, 0xff, 9                           ; IADD R4.CC, RZ, -R9.reuse
    IADD_X__RRNR 7, 0, 5, 0xff, 7                            ; IADD.X R5, RZ, -R7.reuse
    S61_CTRL S61C(5,1,7,7,0,4), S61C(6,1,7,7,0,0), S61C(4,1,0,7,0,0)
    ICMP_LT__RRRR 7, 0, 4, 4, 9, 7                           ; ICMP.LT R4, R4, R9, R7.reuse
    ICMP_LT__RRRR 7, 0, 5, 5, 7, 7                           ; ICMP.LT R5, R5, R7, R7
    I2F_F32_U64_RP__RR 7, 0, 0xc, 4                          ; I2F.F32.U64.RP R12, R4
    S61_CTRL S61C(13,1,0,7,1,0), S61C(6,0,7,7,1,0), S61C(14,1,0,7,0,0)
    MUFU_RCP__RR 7, 0, 0xc, 0xc                              ; MUFU.RCP R12, R12
    IADD32I__RRI 7, 0, 0xa, 0xc, 0x1ffffffe                  ; IADD32I R10, R12, 0x1ffffffe
    F2I_U64_F32_TRUNC__RR 7, 0, 0xa, 0xa                     ; F2I.U64.F32.TRUNC R10, R10
    S61_CTRL S61C(1,1,7,7,1,3), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0x11, 0xa, 4, 0xff                      ; XMAD R17, R10.reuse, R4.reuse, RZ
    XMAD__RRR_H1R 7, 0, 0xf, 0xa, 4, 0xff                    ; XMAD R15, R10.reuse, R4.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0xe, 0xa, 4, 0xff                 ; XMAD R14, R10.H1.reuse, R4.H1.reuse, RZ
    S61_CTRL S61C(3,1,7,7,0,1), S61C(6,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_MRG__RRR_H1R 7, 0, 0x14, 0xa, 5, 0xff               ; XMAD.MRG R20, R10.reuse, R5.H1, RZ
    XMAD_CHI__RR_H1RR 7, 0, 0x10, 0xa, 4, 0x11               ; XMAD.CHI R16, R10.H1, R4, R17
    IADD3_RS__RRRR 7, 0, 0xf, 0x10, 0xf, 0xe                 ; IADD3.RS R15, R16, R15, R14
    S61_CTRL S61C(5,1,7,7,0,3), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xa, 4, 0xff               ; XMAD.MRG R16, R10.reuse, R4.H1.reuse, RZ
    XMAD__RRRR 7, 0, 0xf, 0xa, 5, 0xf                        ; XMAD R15, R10.reuse, R5, R15
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xc, 0xa, 0x10, 0x11     ; XMAD.PSL.CBCC R12, R10.H1.reuse, R16.H1, R17
    S61_CTRL S61C(4,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(5,0,7,7,0,0)
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xb, 4, 0xff               ; XMAD.MRG R16, R11, R4.H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xf, 0xa, 0x14, 0xf      ; XMAD.PSL.CBCC R15, R10.H1, R20.H1, R15
    IADD__R_CCRNR 7, 0, 0xc, 0xff, 0xc                       ; IADD R12.CC, RZ, -R12
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0xf, 0xb, 4, 0xf                        ; XMAD R15, R11.reuse, R4, R15
    XMAD__RRRR 7, 0, 0x11, 0xa, 0xc, 0xff                    ; XMAD R17, R10.reuse, R12.reuse, RZ
    XMAD__RRR_H1R 7, 0, 0xe, 0xa, 0xc, 0xff                  ; XMAD R14, R10.reuse, R12.H1.reuse, RZ
    S61_CTRL S61C(3,1,7,7,0,3), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD_MRG__RRR_H1R 7, 0, 0x18, 0xb, 0xc, 0xff             ; XMAD.MRG R24, R11.reuse, R12.H1.reuse, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xf, 0xb, 0x10, 0xf      ; XMAD.PSL.CBCC R15, R11.H1, R16.H1, R15
    XMAD__RR_H1R_H1R 7, 0, 0x10, 0xa, 0xc, 0xff              ; XMAD R16, R10.H1, R12.H1, RZ
    S61_CTRL S61C(4,1,7,7,0,1), S61C(2,1,7,7,0,0), S61C(4,1,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 0x11, 0xa, 0xc, 0x11             ; XMAD.CHI R17, R10.H1.reuse, R12, R17
    IADD_X__RRNR 7, 0, 0xf, 0xff, 0xf                        ; IADD.X R15, RZ, -R15
    IADD3_RS__RRRR 7, 0, 0xe, 0x11, 0xe, 0x10                ; IADD3.RS R14, R17, R14, R16
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3), S61C(1,0,7,7,0,0)
    XMAD__RRRR 7, 0, 0x14, 0xa, 0xf, 0xff                    ; XMAD R20, R10.reuse, R15.reuse, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0x13, 0xa, 0xf, 0xff             ; XMAD.MRG R19, R10.reuse, R15.H1.reuse, RZ
    XMAD__RRR_H1R 7, 0, 0x11, 0xa, 0xf, 0xff                 ; XMAD R17, R10, R15.H1, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RR_H1R_H1R 7, 0, 0x12, 0xa, 0xf, 0xff              ; XMAD R18, R10.H1.reuse, R15.H1.reuse, RZ
    XMAD__RRRR 7, 0, 0x10, 0xb, 0xf, 0xff                    ; XMAD R16, R11.reuse, R15.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0x15, 0xb, 0xf, 0xff              ; XMAD R21, R11.H1.reuse, R15.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,7), S61C(1,1,7,7,0,0), S61C(2,0,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 0x17, 0xa, 0xf, 0x14             ; XMAD.CHI R23, R10.H1.reuse, R15.reuse, R20.reuse
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x13, 0xa, 0x13, 0x14    ; XMAD.PSL.CBCC R19, R10.H1, R19.H1, R20
    XMAD__RRR_H1R 7, 0, 0x14, 0xb, 0xf, 0xff                 ; XMAD R20, R11, R15.H1, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 0x16, 0xb, 0xf, 0x10             ; XMAD.CHI R22, R11.H1.reuse, R15.reuse, R16
    XMAD_MRG__RRR_H1R 7, 0, 0xf, 0xb, 0xf, 0xff              ; XMAD.MRG R15, R11.reuse, R15.H1, RZ
    IADD3_RS__RRRR 7, 0, 0x11, 0x17, 0x11, 0x12              ; IADD3.RS R17, R23, R17, R18
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0)
    XMAD__RRRR 7, 0, 0x17, 0xb, 0xc, 0xff                    ; XMAD R23, R11.reuse, R12.reuse, RZ
    IADD__R_CCRR 7, 0, 0xe, 0xe, 0x13                        ; IADD R14.CC, R14, R19
    XMAD__RRR_H1R 7, 0, 0x12, 0xb, 0xc, 0xff                 ; XMAD R18, R11, R12.H1, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1)
    XMAD__RR_H1R_H1R 7, 0, 0x13, 0xb, 0xc, 0xff              ; XMAD R19, R11.H1.reuse, R12.H1.reuse, RZ
    IADD3_RS__RRRR 7, 0, 0x14, 0x16, 0x14, 0x15              ; IADD3.RS R20, R22, R20, R21
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xf, 0xb, 0xf, 0x10      ; XMAD.PSL.CBCC R15, R11.H1.reuse, R15.H1, R16
    S61_CTRL S61C(1,1,7,7,0,5), S61C(1,1,7,7,0,0), S61C(4,0,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 0xc, 0xb, 0xc, 0x17              ; XMAD.CHI R12, R11.H1.reuse, R12, R23.reuse
    IADD_X__R_CCRR 7, 0, 0xa, 0xa, 0x11                      ; IADD.X R10.CC, R10, R17
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x18, 0xb, 0x18, 0x17    ; XMAD.PSL.CBCC R24, R11.H1, R24.H1, R23
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(6,1,7,7,0,0)
    IADD3_RS__RRRR 7, 0, 0x13, 0xc, 0x12, 0x13               ; IADD3.RS R19, R12, R18, R19
    IADD_X__RRR 7, 0, 0xc, 0xb, 0x14                         ; IADD.X R12, R11, R20
    IADD__R_CCRR 7, 0, 0xff, 0xe, 0x18                       ; IADD RZ.CC, R14, R24
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(6,0,7,7,0,0)
    IADD_X__R_CCRR 7, 0, 0xa, 0xa, 0x13                      ; IADD.X R10.CC, R10, R19
    IADD_X__RRR 7, 0, 0xb, 0xff, 0xc                         ; IADD.X R11, RZ, R12
    IADD__R_CCRR 7, 0, 0xa, 0xa, 0xf                         ; IADD R10.CC, R10, R15
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0x11, 0xa, 4, 0xff                      ; XMAD R17, R10.reuse, R4.reuse, RZ
    XMAD__RRR_H1R 7, 0, 0xf, 0xa, 4, 0xff                    ; XMAD R15, R10.reuse, R4.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0xc, 0xa, 4, 0xff                 ; XMAD R12, R10.H1.reuse, R4.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,1), S61C(3,1,7,7,0,0), S61C(13,1,7,7,0,0)
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xa, 5, 0xff               ; XMAD.MRG R16, R10.reuse, R5.H1, RZ
    IADD_X__RRR 7, 0, 0xb, 0xff, 0xb                         ; IADD.X R11, RZ, R11
    XMAD_CHI__RR_H1RR 7, 0, 0xe, 0xa, 4, 0x11                ; XMAD.CHI R14, R10.H1, R4, R17
    S61_CTRL S61C(1,0,7,7,0,0), S61C(5,1,7,7,0,3), S61C(1,1,7,7,0,1)
    IADD3_RS__RRRR 7, 0, 0xf, 0xe, 0xf, 0xc                  ; IADD3.RS R15, R14, R15, R12
    XMAD_MRG__RRR_H1R 7, 0, 0xc, 0xa, 4, 0xff                ; XMAD.MRG R12, R10.reuse, R4.H1.reuse, RZ
    XMAD__RRRR 7, 0, 0xf, 0xa, 5, 0xf                        ; XMAD R15, R10.reuse, R5, R15
    S61_CTRL S61C(5,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xc, 0xa, 0xc, 0x11      ; XMAD.PSL.CBCC R12, R10.H1.reuse, R12.H1, R17
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xe, 0xa, 0x10, 0xf      ; XMAD.PSL.CBCC R14, R10.H1, R16.H1, R15
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xb, 4, 0xff               ; XMAD.MRG R16, R11, R4.H1, RZ
    S61_CTRL S61C(4,0,7,7,0,0), S61C(2,1,7,7,0,1), S61C(1,1,7,7,0,3)
    IADD__R_CCRNR 7, 0, 0xc, 0xff, 0xc                       ; IADD R12.CC, RZ, -R12
    XMAD__RRRR 7, 0, 0xe, 0xb, 4, 0xe                        ; XMAD R14, R11.reuse, R4, R14
    XMAD__RRRR 7, 0, 0xf, 0xa, 0xc, 0xff                     ; XMAD R15, R10.reuse, R12.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(2,1,7,7,0,3), S61C(2,1,7,7,0,0)
    XMAD__RRR_H1R 7, 0, 0x12, 0xa, 0xc, 0xff                 ; XMAD R18, R10.reuse, R12.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0x11, 0xa, 0xc, 0xff              ; XMAD R17, R10.H1.reuse, R12.H1.reuse, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x10, 0xb, 0x10, 0xe     ; XMAD.PSL.CBCC R16, R11.H1, R16.H1, R14
    S61_CTRL S61C(4,0,7,7,0,0), S61C(2,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD_CHI__RR_H1RR 7, 0, 0xf, 0xa, 0xc, 0xf               ; XMAD.CHI R15, R10.H1, R12, R15
    IADD_X__RRNR 7, 0, 0x10, 0xff, 0x10                      ; IADD.X R16, RZ, -R16
    IADD3_RS__RRRR 7, 0, 0x12, 0xf, 0x12, 0x11               ; IADD3.RS R18, R15, R18, R17
    S61_CTRL S61C(3,1,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,2)
    IADD__R_CCRNR 7, 0, 0xf, 0xff, 0xd                       ; IADD R15.CC, RZ, -R13
    XMAD__RRRR 7, 0, 0x13, 0xa, 0x10, 0xff                   ; XMAD R19, R10.reuse, R16.reuse, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0x11, 0xa, 0x10, 0xff            ; XMAD.MRG R17, R10, R16.H1.reuse, RZ
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0xe, 0xb, 0x10, 0xff                    ; XMAD R14, R11, R16, RZ
    XMAD__RRR_H1R 7, 0, 0x14, 0xa, 0x10, 0xff                ; XMAD R20, R10.reuse, R16.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0x15, 0xa, 0x10, 0xff             ; XMAD R21, R10.H1.reuse, R16.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,7), S61C(1,1,7,7,0,0)
    XMAD__RRR_H1R 7, 0, 0x17, 0xb, 0x10, 0xff                ; XMAD R23, R11.reuse, R16.H1.reuse, RZ
    XMAD_CHI__RR_H1RR 7, 0, 0x16, 0xa, 0x10, 0x13            ; XMAD.CHI R22, R10.H1.reuse, R16.reuse, R19.reuse
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x13, 0xa, 0x11, 0x13    ; XMAD.PSL.CBCC R19, R10.H1, R17.H1, R19
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0)
    XMAD__RR_H1R_H1R 7, 0, 0x18, 0xb, 0x10, 0xff             ; XMAD R24, R11.H1, R16.H1, RZ
    XMAD_CHI__RR_H1RR 7, 0, 0x19, 0xb, 0x10, 0xe             ; XMAD.CHI R25, R11.H1.reuse, R16.reuse, R14
    IADD_X__RRNR 7, 0, 0x11, 0xff, 8                         ; IADD.X R17, RZ, -R8
    S61_CTRL S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xb, 0x10, 0xff            ; XMAD.MRG R16, R11.reuse, R16.H1, RZ
    IADD3_RS__RRRR 7, 0, 0x14, 0x16, 0x14, 0x15              ; IADD3.RS R20, R22, R20, R21
    XMAD__RRRR 7, 0, 0x15, 0xb, 0xc, 0xff                    ; XMAD R21, R11, R12, RZ
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0)
    IADD__R_CCRR 7, 0, 0x12, 0x12, 0x13                      ; IADD R18.CC, R18, R19
    XMAD_MRG__RRR_H1R 7, 0, 0x16, 0xb, 0xc, 0xff             ; XMAD.MRG R22, R11.reuse, R12.H1.reuse, RZ
    IADD3_RS__RRRR 7, 0, 0x18, 0x19, 0x17, 0x18              ; IADD3.RS R24, R25, R23, R24
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0)
    XMAD__RRR_H1R 7, 0, 0x13, 0xb, 0xc, 0xff                 ; XMAD R19, R11.reuse, R12.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0x19, 0xb, 0xc, 0xff              ; XMAD R25, R11.H1.reuse, R12.H1.reuse, RZ
    XMAD_CHI__RR_H1RR 7, 0, 0xc, 0xb, 0xc, 0x15              ; XMAD.CHI R12, R11.H1, R12, R21
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,1)
    IADD_X__R_CCRR 7, 0, 0xa, 0xa, 0x14                      ; IADD.X R10.CC, R10, R20
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x15, 0xb, 0x16, 0x15    ; XMAD.PSL.CBCC R21, R11.H1.reuse, R22.H1, R21
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x10, 0xb, 0x10, 0xe     ; XMAD.PSL.CBCC R16, R11.H1.reuse, R16.H1, R14
    S61_CTRL S61C(2,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    ICMP_LT__RRRR 7, 0, 0xf, 0xf, 0xd, 8                     ; ICMP.LT R15, R15, R13, R8
    IADD3_RS__RRRR 7, 0, 0x13, 0xc, 0x13, 0x19               ; IADD3.RS R19, R12, R19, R25
    IADD_X__RRR 7, 0, 0xc, 0xb, 0x18                         ; IADD.X R12, R11, R24
    S61_CTRL S61C(1,0,7,7,0,0), S61C(5,1,7,7,0,0), S61C(6,1,7,7,0,0)
    IADD__R_CCRR 7, 0, 0xff, 0x12, 0x15                      ; IADD RZ.CC, R18, R21
    ICMP_LT__RRRR 7, 0, 0x11, 0x11, 8, 8                     ; ICMP.LT R17, R17, R8, R8
    IADD_X__R_CCRR 7, 0, 0xa, 0xa, 0x13                      ; IADD.X R10.CC, R10, R19
    S61_CTRL S61C(1,1,7,7,0,0), S61C(6,1,7,7,0,0), S61C(1,1,7,7,0,1)
    IADD_X__RRR 7, 0, 0xc, 0xff, 0xc                         ; IADD.X R12, RZ, R12
    IADD__R_CCRR 7, 0, 0xe, 0xa, 0x10                        ; IADD R14.CC, R10, R16
    XMAD__RRRR 7, 0, 0xd, 0xe, 0xf, 0xff                     ; XMAD R13, R14.reuse, R15, RZ
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0x13, 0xe, 0x11, 0xff                   ; XMAD R19, R14, R17, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0x14, 0xe, 0x11, 0xff            ; XMAD.MRG R20, R14.reuse, R17.H1.reuse, RZ
    XMAD__RRR_H1R 7, 0, 0xb, 0xe, 0xf, 0xff                  ; XMAD R11, R14.reuse, R15.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1)
    XMAD__RR_H1R_H1R 7, 0, 0x10, 0xe, 0xf, 0xff              ; XMAD R16, R14.H1.reuse, R15.H1.reuse, RZ
    IADD_X__RRR 7, 0, 0xa, 0xff, 0xc                         ; IADD.X R10, RZ, R12
    XMAD_CHI__RR_H1RR 7, 0, 0xd, 0xe, 0xf, 0xd               ; XMAD.CHI R13, R14.H1.reuse, R15, R13
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,5), S61C(1,1,7,7,0,3)
    XMAD__RRR_H1R 7, 0, 0xc, 0xe, 0x11, 0xff                 ; XMAD R12, R14, R17.H1, RZ
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x14, 0xe, 0x14, 0x13    ; XMAD.PSL.CBCC R20, R14.H1.reuse, R20.H1, R19.reuse
    XMAD_CHI__RR_H1RR 7, 0, 0x13, 0xe, 0x11, 0x13            ; XMAD.CHI R19, R14.H1.reuse, R17.reuse, R19
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0)
    XMAD__RR_H1R_H1R 7, 0, 0xe, 0xe, 0x11, 0xff              ; XMAD R14, R14.H1, R17.H1, RZ
    XMAD__RRR_H1R 7, 0, 0x12, 0xa, 0xf, 0xff                 ; XMAD R18, R10.reuse, R15.H1.reuse, RZ
    IADD3_RS__RRRR 7, 0, 0xb, 0xd, 0xb, 0x10                 ; IADD3.RS R11, R13, R11, R16
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,3)
    XMAD__RRRR 7, 0, 0xd, 0xa, 0xf, 0xff                     ; XMAD R13, R10, R15, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xa, 0xf, 0xff             ; XMAD.MRG R16, R10.reuse, R15.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0x15, 0xa, 0xf, 0xff              ; XMAD R21, R10.H1.reuse, R15.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    IADD3_RS__RRRR 7, 0, 0xc, 0x13, 0xc, 0xe                 ; IADD3.RS R12, R19, R12, R14
    XMAD__RRRR 7, 0, 0x13, 0xa, 0x11, 0xff                   ; XMAD R19, R10.reuse, R17, RZ
    IADD__R_CCRR 7, 0, 0xb, 0xb, 0x14                        ; IADD R11.CC, R11, R20
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,3)
    XMAD_CHI__RR_H1RR 7, 0, 0x17, 0xa, 0xf, 0xd              ; XMAD.CHI R23, R10.H1, R15, R13
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0x10, 0xa, 0x10, 0xd     ; XMAD.PSL.CBCC R16, R10.H1.reuse, R16.H1, R13
    XMAD__RRR_H1R 7, 0, 0xd, 0xa, 0x11, 0xff                 ; XMAD R13, R10.reuse, R17.H1.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD__RR_H1R_H1R 7, 0, 0xe, 0xa, 0x11, 0xff              ; XMAD R14, R10.H1.reuse, R17.H1.reuse, RZ
    XMAD_CHI__RR_H1RR 7, 0, 0x14, 0xa, 0x11, 0x13            ; XMAD.CHI R20, R10.H1, R17, R19
    IADD_X__RRR 7, 0, 0xc, 0xff, 0xc                         ; IADD.X R12, RZ, R12
    S61_CTRL S61C(1,0,7,7,0,0), S61C(1,1,7,7,0,0), S61C(2,1,7,7,0,1)
    IADD3_RS__RRRR 7, 0, 0x12, 0x17, 0x12, 0x15              ; IADD3.RS R18, R23, R18, R21
    IADD__R_CCRR 7, 0, 0xff, 0xb, 0x10                       ; IADD RZ.CC, R11, R16
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xa, 0x11, 0xff            ; XMAD.MRG R16, R10.reuse, R17.H1, RZ
    S61_CTRL S61C(3,1,7,7,0,0), S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0)
    IADD3_RS__RRRR 7, 0, 0xb, 0x14, 0xd, 0xe                 ; IADD3.RS R11, R20, R13, R14
    IADD_X__R_CCRR 7, 0, 0xc, 0xc, 0x12                      ; IADD.X R12.CC, R12, R18
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xa, 0xa, 0x10, 0x13     ; XMAD.PSL.CBCC R10, R10.H1, R16.H1, R19
    S61_CTRL S61C(1,0,7,7,0,0), S61C(6,1,7,7,0,0), S61C(1,1,7,7,0,3)
    IADD_X__RRR 7, 0, 0xb, 0xff, 0xb                         ; IADD.X R11, RZ, R11
    IADD__R_CCRR 7, 0, 0xa, 0xc, 0xa                         ; IADD R10.CC, R12, R10
    XMAD__RRRR 7, 0, 0x13, 0xa, 4, 0xff                      ; XMAD R19, R10.reuse, R4.reuse, RZ
    S61_CTRL S61C(1,1,7,7,0,3), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    XMAD__RRR_H1R 7, 0, 0xd, 0xa, 4, 0xff                    ; XMAD R13, R10.reuse, R4.H1.reuse, RZ
    XMAD__RR_H1R_H1R 7, 0, 0xc, 0xa, 4, 0xff                 ; XMAD R12, R10.H1.reuse, R4.H1, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0x10, 0xa, 5, 0xff               ; XMAD.MRG R16, R10, R5.H1, RZ
    S61_CTRL S61C(3,0,7,7,0,0), S61C(13,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD_X__RRR 7, 0, 0xb, 0xff, 0xb                         ; IADD.X R11, RZ, R11
    XMAD_CHI__RR_H1RR 7, 0, 0xe, 0xa, 4, 0x13                ; XMAD.CHI R14, R10.H1, R4, R19
    IADD3_RS__RRRR 7, 0, 0xd, 0xe, 0xd, 0xc                  ; IADD3.RS R13, R14, R13, R12
    S61_CTRL S61C(1,1,7,7,0,3), S61C(4,1,7,7,0,0), S61C(1,1,7,7,0,1)
    XMAD_MRG__RRR_H1R 7, 0, 0xc, 0xa, 4, 0xff                ; XMAD.MRG R12, R10.reuse, R4.H1.reuse, RZ
    XMAD_MRG__RRR_H1R 7, 0, 0xe, 0xb, 4, 0xff                ; XMAD.MRG R14, R11, R4.H1, RZ
    XMAD__RRRR 7, 0, 0xd, 0xa, 5, 0xd                        ; XMAD R13, R10.reuse, R5, R13
    S61_CTRL S61C(5,1,7,7,0,1), S61C(1,0,7,7,0,0), S61C(5,1,7,7,0,0)
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xc, 0xa, 0xc, 0x13      ; XMAD.PSL.CBCC R12, R10.H1.reuse, R12.H1, R19
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xd, 0xa, 0x10, 0xd      ; XMAD.PSL.CBCC R13, R10.H1, R16.H1, R13
    IADD__R_CCNRR 7, 0, 0x13, 0xc, 0xf                       ; IADD R19.CC, -R12, R15
    S61_CTRL S61C(6,1,7,7,0,3), S61C(6,1,7,7,0,0), S61C(1,1,7,7,0,0)
    XMAD__RRRR 7, 0, 0xd, 0xb, 4, 0xd                        ; XMAD R13, R11.reuse, R4.reuse, R13
    XMAD_PSL_CBCC__RR_H1R_H1R 7, 0, 0xc, 0xb, 0xe, 0xd       ; XMAD.PSL.CBCC R12, R11.H1, R14.H1, R13
    IADD_X__RNRR 7, 0, 0x11, 0xc, 0x11                       ; IADD.X R17, -R12, R17
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,0,7,7,0,0), S61C(6,1,7,7,0,0)
    IADD__R_CCRNR 7, 0, 0xff, 0x13, 4                        ; IADD RZ.CC, R19, -R4
    ISETP_GE_U32_X_AND__PPRRP 7, 0, 0, 7, 0x11, 5, 7         ; ISETP.GE.U32.X.AND P0, PT, R17, R5, PT
    IADD__R_CCRNR 7, 0, 0xe, 0x13, 4                         ; IADD R14.CC, R19, -R4
    S61_CTRL S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD_X__RRNR 7, 0, 0xf, 0x11, 5                          ; IADD.X R15, R17, -R5
    IADD32I__R_CCRI 7, 0, 0xc, 0xa, 1                        ; IADD32I R12.CC, R10, 0x1
    SEL__RRRP 7, 0, 0xe, 0xe, 0x13, 0                        ; SEL R14, R14, R19, P0
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,0,7,7,0,0), S61C(3,1,7,7,0,0)
    IADD_X__RRR 7, 0, 0xd, 0xff, 0xb                         ; IADD.X R13, RZ, R11
    SEL__RRRP 7, 0, 0xf, 0xf, 0x11, 0                        ; SEL R15, R15, R17, P0
    SEL__RRRP 7, 0, 0xa, 0xc, 0xa, 0                         ; SEL R10, R12, R10, P0
    S61_CTRL S61C(1,1,7,7,0,0), S61C(5,1,7,7,0,0), S61C(1,1,7,7,0,0)
    IADD__R_CCRNR 7, 0, 0xff, 0xe, 4                         ; IADD RZ.CC, R14, -R4
    SEL__RRRP 7, 0, 0xb, 0xd, 0xb, 0                         ; SEL R11, R13, R11, P0
    ISETP_GE_U32_X_AND__PPRRP 7, 0, 1, 7, 0xf, 5, 7          ; ISETP.GE.U32.X.AND P1, PT, R15, R5, PT
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,0,7,7,0,0), S61C(5,1,7,7,0,0)
    IADD32I__R_CCRI 7, 0, 4, 0xa, 1                          ; IADD32I R4.CC, R10, 0x1
    IADD_X__RRR 7, 0, 5, 0xff, 0xb                           ; IADD.X R5, RZ, R11
    IADD__R_CCNRR 7, 0, 0xff, 0xff, 9                        ; IADD RZ.CC, -RZ, R9
    S61_CTRL S61C(1,1,7,7,0,0), S61C(1,1,7,7,0,1), S61C(1,1,7,7,0,0)
    SEL__RRRP 7, 0, 4, 4, 0xa, 1                             ; SEL R4, R4, R10, P1
    ISETP_NE_X_AND__PPRRP 7, 0, 0, 7, 7, 0xff, 7             ; ISETP.NE.X.AND P0, PT, R7.reuse, RZ, PT
    LOP_XOR__RRR 7, 0, 7, 7, 8                               ; LOP.XOR R7, R7, R8
    S61_CTRL S61C(3,1,7,7,0,0), S61C(6,0,7,7,0,0), S61C(1,1,7,7,0,2)
    SEL__RRRP 7, 0, 5, 5, 0xb, 1                             ; SEL R5, R5, R11, P1
    IADD__R_CCRNR 7, 0, 9, 0xff, 4                           ; IADD R9.CC, RZ, -R4
    IADD_X__RRNR 7, 0, 8, 0xff, 5                            ; IADD.X R8, RZ, -R5.reuse
    S61_CTRL S61C(5,1,7,7,0,4), S61C(1,1,7,7,0,0), S61C(13,1,7,7,0,0)
    ICMP_LT__RRRR 7, 0, 4, 9, 4, 7                           ; ICMP.LT R4, R9, R4, R7.reuse
    ICMP_LT__RRRR 7, 0, 5, 8, 5, 7                           ; ICMP.LT R5, R8, R5, R7
    SEL__RRIP 7, 0, 4, 4, 0xffffffffffffffff, 0              ; SEL R4, R4, -0x1, P0
    S61_CTRL S61C(0,1,7,7,0,0), S61C(15,1,7,7,0,0), S61C(15,1,7,7,0,0)
    SEL__RRIP 7, 0, 5, 5, 0xffffffffffffffff, 0              ; SEL R5, R5, -0x1, P0
    RET 7, 0                                                 ; RET
.a1098:
    BRA__L 7, 0, .a1098                                      ; BRA `(.L_x_4)
    S61_CTRL S61C(0,0,7,7,0,0), S61C(0,0,7,7,0,0), S61C(0,0,7,7,0,0)
    NOP 7, 0                                                 ; NOP
    NOP 7, 0                                                 ; NOP
    NOP 7, 0                                                 ; NOP
%undef S61_KBASE
