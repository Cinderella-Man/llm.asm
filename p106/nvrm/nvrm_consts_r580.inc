; ============================================================================
; nvrm_consts_r580.inc - the driver ABI of NVIDIA's 580 branch (580.178.04, the last branch for Pascal) on top of
; 00-engine's nvrm_consts.inc (written for 610.43.02), plus the Pascal (GP10x) classes the P106 port uses.
;
; Checked by p106/tools/abi_oracle.py against open-gpu-kernel-modules 580.178.04 (see p106/docs/driver_abi_580.md):
; of the 183 values compared, only NV_CHANNEL_ALLOC_PARAMS differs from 610.43.02, because 610 added the field
; hHandleVASpace after hVASpace (4 bytes, and the next 8-byte-aligned member moves by 8).
; ============================================================================

%include "nvrm_consts.inc"

; NV_CHANNEL_ALLOC_PARAMS (368 bytes in 580, 376 in 610)
%undef NVCHAN_SIZE
%undef NVCHAN_HUSERD_MEM
%undef NVCHAN_USERD_OFF
%undef NVCHAN_ENGINETYPE
%define NVCHAN_SIZE             368
%define NVCHAN_HUSERD_MEM       32
%define NVCHAN_USERD_OFF        64
%define NVCHAN_ENGINETYPE       128

; --- Pascal (GP10x, sm_61) classes ---
%define PASCAL_CHANNEL_GPFIFO_A     0x0000c06f
%define PASCAL_COMPUTE_B            0x0000c1c0      ; GP10x consumer chips (GP100 is PASCAL_COMPUTE_A 0xc0c0)
%define PASCAL_DMA_COPY_B           0x0000c1b5

; --- Pascal control commands the port uses ---
%define NVA06F_CTRL_CMD_GPFIFO_SCHEDULE         0xa06f0103
%define NV2080_CTRL_CMD_GPU_GET_ENGINES_V2      0x20800170
%define NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2    0x00800292

; Pascal's channel control page (Nvc06fControl, USERD): the same GPGet/GPPut offsets as Ampere's.
; There is no usermode doorbell before Volta: writing GPPut is the submission.
%define USERD_C06F_GPGET        136
%define USERD_C06F_GPPUT        140

; NV_ESC_RM_DUP_OBJECT with NVOS55_PARAMETERS (28 bytes; the same in 580 and 610): a system-memory object of one card
; duplicated under another card's device, so both can map the same pages (the CPU-free hop between cards)
%define IOCTL_NV_RM_DUP_OBJECT  0xc01c4634  ; _IOWR('F', 0x34, NVOS55_PARAMETERS)
%define NVOS55_SIZE             28
%define NVOS55_HCLIENT          0
%define NVOS55_HPARENT          4
%define NVOS55_HOBJECT          8
%define NVOS55_HCLIENTSRC       12
%define NVOS55_HOBJECTSRC       16
%define NVOS55_FLAGS            20
%define NVOS55_STATUS           24
