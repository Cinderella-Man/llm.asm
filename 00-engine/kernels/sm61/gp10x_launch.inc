; ============================================================================
; gp10x_launch.inc - launch parameters and command-stream constants for Pascal GP10x (P106, sm_61).
; Method offsets: NVIDIA open-gpu-doc classes/compute/clc1c0.h (PASCAL_COMPUTE_B) and classes/host/clc06f.h
; (PASCAL_CHANNEL_GPFIFO_A). The launch recipe follows Mesa's nouveau driver for GP100+ compute
; (src/gallium/drivers/nouveau/nvc0/nve4_compute.c: nve4_screen_compute_setup, gp100_compute_setup_launch_desc).
; ============================================================================
%ifndef GP10X_LAUNCH_INC
%define GP10X_LAUNCH_INC

; ---- gp10x_fill_qmd parameters (one record, 80 bytes)
%define LP_PROGRAM_OFFSET   0       ; u32: byte offset of the kernel from the program region (SET_PROGRAM_REGION_A/B)
%define LP_GRID_X           4       ; u32
%define LP_GRID_Y           8       ; u32 (16 bits used)
%define LP_GRID_Z           12      ; u32 (16 bits used)
%define LP_BLOCK_X          16      ; u32 (16 bits used)
%define LP_BLOCK_Y          20
%define LP_BLOCK_Z          24
%define LP_SMEM             28      ; u32: shared memory bytes (rounded up to 256)
%define LP_REGS             32      ; u32: registers per thread
%define LP_BARRIERS         36      ; u32: named barriers used
%define LP_LOCAL_LOW        40      ; u32: local memory bytes per thread
%define LP_QMD_VERSION      44      ; u32: (major << 4) | minor written to the descriptor; 0 leaves both zero (Mesa)
%define LP_CB0_VA           48      ; u64: constant bank 0 (kernel parameters at c[0x0][0x140])
%define LP_CB0_SIZE         56      ; u32: its size in bytes
%define LP_RELEASE0_VA      64      ; u64: 0 = no completion semaphore
%define LP_RELEASE0_PAYLOAD 72      ; u32: value the launch writes there when it ends
%define LP_SIZE             80

; ---- gp10x_push_compute_init parameters (one record, 32 bytes)
%define CI_PROGRAM_REGION   0       ; u64: GPU VA all kernels' PROGRAM_OFFSETs count from
%define CI_LOCAL_VA         8       ; u64: local memory (per-thread stacks) for all SMs
%define CI_LOCAL_PER_SM     16      ; u64: its size per SM, bytes
%define CI_SIZE             24

; ---- subchannels (as upstream's engine: compute on 1, copy on 4)
%define SUBCH_COMPUTE       1
%define SUBCH_COPY          4

; ---- classes
%define GP10X_COMPUTE_CLASS 0xc1c0  ; PASCAL_COMPUTE_B

; ---- PASCAL_COMPUTE_B methods (clc1c0.h)
%define NVC1C0_SET_OBJECT                           0x0000
%define NVC1C0_WAIT_FOR_IDLE                        0x0110
%define NVC1C0_SET_SHADER_SHARED_MEMORY_WINDOW      0x0214
%define NVC1C0_INVALIDATE_SHADER_CACHES             0x021c
%define NVC1C0_SEND_PCAS_A                          0x02b4
%define NVC1C0_SEND_SIGNALING_PCAS_B                0x02bc
%define NVC1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02e4
%define NVC1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A  0x02f0
%define NVC1C0_SET_SPA_VERSION                      0x0310
%define NVC1C0_SET_SHADER_LOCAL_MEMORY_WINDOW       0x077c
%define NVC1C0_SET_SHADER_LOCAL_MEMORY_A            0x0790
%define NVC1C0_SET_PROGRAM_REGION_A                 0x1608
%define NVC1C0_INVALIDATE_SHADER_CACHES_NO_WFI      0x1698

; ---- PASCAL_DMA_COPY_B methods (clc1b5.h)
%define NVC1B5_LAUNCH_DMA                           0x0300
%define NVC1B5_OFFSET_IN_UPPER                      0x0400
%define NVC1B5_LINE_LENGTH_IN                       0x0418
; LAUNCH_DMA: DATA_TRANSFER_TYPE NON_PIPELINED (2), FLUSH_ENABLE (1 << 2), SRC and DST MEMORY_LAYOUT PITCH (1 << 7, 1 << 8)
%define NVC1B5_LAUNCH_COPY_FLUSHED                  0x00000186

; ---- PASCAL_CHANNEL_GPFIFO_A methods and fields (clc06f.h)
%define NVC06F_SEMAPHOREA                   0x0010
%define NVC06F_SEMAPHORED_OPERATION_ACQUIRE 0x00000001
%define NVC06F_SEMAPHORED_OPERATION_RELEASE 0x00000002
%define NVC06F_SEMAPHORED_OPERATION_ACQ_GEQ 0x00000004
%define NVC06F_SEMAPHORED_ACQUIRE_SWITCH_ENABLED (1 << 12)
%define NVC06F_SEMAPHORED_RELEASE_SIZE_4BYTE     (1 << 24)

; ---- method headers (Kepler and later): incrementing, immediate
%define PUSH_INCR(subch, mthd, count) (0x20000000 | ((count) << 16) | ((subch) << 13) | ((mthd) >> 2))
%define PUSH_IMMD(subch, mthd, data)  (0x80000000 | ((data) << 16) | ((subch) << 13) | ((mthd) >> 2))

%endif
