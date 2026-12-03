; ============================================================================
; gp10x_launch.asm - Pascal GP10x (P106, sm_61) launch descriptors and command-stream words, in pure NASM.
;
;   gp10x_fill_qmd(rdi = 256-byte QMD buffer, rsi = LP_* parameter record)
;   gp10x_qmd_bind_cbuf(rdi = QMD, esi = bank 0-7, rdx = GPU VA (256-byte aligned), ecx = size in bytes): binds one
;                    more constant buffer (compiled kernels read bank 2, their module's bank 4, sometimes bank 3)
;   gp10x_push_compute_init(rdi = push buffer, rsi = CI_* record) -> rax = next free dword
;   gp10x_push_launch(rdi = push buffer, rsi = QMD GPU VA, 256-byte aligned) -> rax
;   gp10x_push_sem_release(rdi = push buffer, rsi = semaphore GPU VA, edx = payload) -> rax
;   gp10x_push_sem_acquire_geq(rdi = push buffer, rsi = semaphore GPU VA, edx = value) -> rax
;   gp10x_push_copy(rdi = push buffer, rsi = destination VA, rdx = source VA, ecx = bytes) -> rax: one copy on the
;                    copy subchannel (PASCAL_DMA_COPY_B: pitch, non-pipelined, flushed so a later semaphore release
;                    is seen after the data)
;   gp10x_gpfifo_entry(rdi = push buffer GPU VA, esi = length in dwords) -> rax = 64-bit GPFIFO entry
;   gp10x_fill_cbuf0(rdi = constant bank 0, CPU pointer, rsi = LP_* record): the 0x140-byte area CUDA's driver fills
;                    before every launch (block and grid sizes, memory windows, stack), so compiled kernels find what
;                    they read; the kernel's parameters follow at 0x140 (written by the caller)
;
; Field positions come from qmd_v02_01.inc, generated from NVIDIA's clc1c0qmd.h. The QMD settings are the ones
; Mesa's nouveau driver uses on GP100 and later (gp100_compute_setup_launch_desc); the one-time setup follows
; nve4_screen_compute_setup. Checked against a C reference built on NVIDIA's headers: p106/tests/qmd_push_test.py.
; Clobbers rax, rcx, rdx, r8-r11 (SysV caller-saved); no stack use beyond the return address.
; ============================================================================
bits 64
default rel

%include "qmd_v02_01.inc"
%include "gp10x_launch.inc"

global gp10x_fill_qmd, gp10x_qmd_bind_cbuf, gp10x_push_compute_init, gp10x_push_launch
global gp10x_push_sem_release, gp10x_push_sem_acquire_geq, gp10x_gpfifo_entry, gp10x_fill_cbuf0, gp10x_push_copy

; QSET base, FIELD, value   (FIELD is a QMD21_ name; NASM expands it to dword, shift, width before counting the
; arguments, so the macro takes five; value is a 32-bit register or an immediate)
%macro QSET 5
    mov     r11d, %5
%if %4 < 32
    and     r11d, (1 << %4) - 1
%endif
    shl     r11d, %3
    mov     r10d, [%1 + %2 * 4]
%if %4 < 32
    and     r10d, ~(((1 << %4) - 1) << %3) & 0xffffffff
%else
    xor     r10d, r10d
%endif
    or      r10d, r11d
    mov     [%1 + %2 * 4], r10d
%endmacro

section .text

gp10x_fill_qmd:
    mov     r8, rdi
    xor     eax, eax
    mov     ecx, 32
.zero:
    mov     [r8 + rcx * 8 - 8], rax
    dec     ecx
    jnz     .zero
    QSET    r8, QMD21_SM_GLOBAL_CACHING_ENABLE, 1
    ; the caches a launch could read stale: the parameters (constant bank 0) and inputs are written by the CPU or the
    ; copy engine at the same addresses launch after launch, so each launch drops the SMs' constant, shader-data and
    ; texture-data caches first (as Mesa's Kepler launch does; its Pascal path flushes uploaded constant buffers with a
    ; method instead). Seen on a P106 (2026-12-03): without them every timing kernel after the first read the first
    ; one's parameters and wrote its result over the first one's
    QSET    r8, QMD21_INVALIDATE_SHADER_CONSTANT_CACHE, 1
    QSET    r8, QMD21_INVALIDATE_SHADER_DATA_CACHE, 1
    QSET    r8, QMD21_INVALIDATE_TEXTURE_DATA_CACHE, 1
    QSET    r8, QMD21_RELEASE_MEMBAR_TYPE, QMD21_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR
    QSET    r8, QMD21_CWD_MEMBAR_TYPE, QMD21_CWD_MEMBAR_TYPE_L1_SYSMEMBAR
    QSET    r8, QMD21_API_VISIBLE_CALL_LIMIT, QMD21_API_VISIBLE_CALL_LIMIT_NO_CHECK
    mov     eax, [rsi + LP_PROGRAM_OFFSET]
    QSET    r8, QMD21_PROGRAM_OFFSET, eax
    mov     eax, [rsi + LP_GRID_X]
    QSET    r8, QMD21_CTA_RASTER_WIDTH, eax
    mov     eax, [rsi + LP_GRID_Y]
    QSET    r8, QMD21_CTA_RASTER_HEIGHT, eax
    mov     eax, [rsi + LP_GRID_Z]
    QSET    r8, QMD21_CTA_RASTER_DEPTH, eax
    mov     eax, [rsi + LP_BLOCK_X]
    QSET    r8, QMD21_CTA_THREAD_DIMENSION0, eax
    mov     eax, [rsi + LP_BLOCK_Y]
    QSET    r8, QMD21_CTA_THREAD_DIMENSION1, eax
    mov     eax, [rsi + LP_BLOCK_Z]
    QSET    r8, QMD21_CTA_THREAD_DIMENSION2, eax
    mov     eax, [rsi + LP_SMEM]
    add     eax, 0xff
    and     eax, ~0xff                          ; align(shared, 0x100), as Mesa
    QSET    r8, QMD21_SHARED_MEMORY_SIZE, eax
    mov     eax, [rsi + LP_LOCAL_LOW]
    and     eax, 0xfffff0
    QSET    r8, QMD21_SHADER_LOCAL_MEMORY_LOW_SIZE, eax
    QSET    r8, QMD21_SHADER_LOCAL_MEMORY_HIGH_SIZE, 0
    QSET    r8, QMD21_SHADER_LOCAL_MEMORY_CRS_SIZE, 0x800
    mov     eax, [rsi + LP_REGS]
    QSET    r8, QMD21_REGISTER_COUNT, eax
    mov     eax, [rsi + LP_BARRIERS]
    QSET    r8, QMD21_BARRIER_COUNT, eax
    ; constant bank 0: the kernel's parameters (c[0x0][0x140] onward on sm_61)
    mov     rax, [rsi + LP_CB0_VA]
    QSET    r8, QMD21_CONSTANT_BUFFER_ADDR_LOWER_0, eax
    shr     rax, 32
    QSET    r8, QMD21_CONSTANT_BUFFER_ADDR_UPPER_0, eax
    mov     eax, [rsi + LP_CB0_SIZE]
    add     eax, 15
    shr     eax, 4                              ; DIV_ROUND_UP(size, 16)
    QSET    r8, QMD21_CONSTANT_BUFFER_SIZE_SHIFTED4_0, eax
    QSET    r8, QMD21_CONSTANT_BUFFER_VALID_0, QMD21_CONSTANT_BUFFER_VALID_TRUE
    ; completion semaphore: one word written when the launch ends
    mov     rax, [rsi + LP_RELEASE0_VA]
    test    rax, rax
    jz      .no_release
    QSET    r8, QMD21_RELEASE0_ADDRESS_LOWER, eax
    shr     rax, 32
    QSET    r8, QMD21_RELEASE0_ADDRESS_UPPER, eax
    mov     eax, [rsi + LP_RELEASE0_PAYLOAD]
    QSET    r8, QMD21_RELEASE0_PAYLOAD, eax
    QSET    r8, QMD21_RELEASE0_STRUCTURE_SIZE, QMD21_RELEASE0_STRUCTURE_SIZE_ONE_WORD
    QSET    r8, QMD21_SEMAPHORE_RELEASE_ENABLE0, QMD21_SEMAPHORE_RELEASE_ENABLE0_TRUE
.no_release:
    mov     eax, [rsi + LP_QMD_VERSION]
    test    eax, eax
    jz      .done
    mov     ecx, eax
    shr     ecx, 4
    QSET    r8, QMD21_QMD_MAJOR_VERSION, ecx
    and     eax, 15
    QSET    r8, QMD21_QMD_VERSION, eax
.done:
    ret

; bind constant buffer `bank` (one code path per bank: the field positions come from qmd_v02_01.inc)
%macro BIND_CBUF 1
.b%1:
    mov     r8, rdi
    mov     r9, rdx
    QSET    r8, QMD21_CONSTANT_BUFFER_ADDR_LOWER_%1, r9d
    shr     r9, 32
    QSET    r8, QMD21_CONSTANT_BUFFER_ADDR_UPPER_%1, r9d
    lea     eax, [rcx + 15]
    shr     eax, 4                              ; DIV_ROUND_UP(size, 16)
    QSET    r8, QMD21_CONSTANT_BUFFER_SIZE_SHIFTED4_%1, eax
    QSET    r8, QMD21_CONSTANT_BUFFER_VALID_%1, QMD21_CONSTANT_BUFFER_VALID_TRUE
    ret
%endmacro
gp10x_qmd_bind_cbuf:
    and     esi, 7
    cmp     esi, 1
    jb      .b0
    je      .b1
    cmp     esi, 3
    jb      .b2
    je      .b3
    cmp     esi, 5
    jb      .b4
    je      .b5
    cmp     esi, 6
    je      .b6
    jmp     .b7
    BIND_CBUF 0
    BIND_CBUF 1
    BIND_CBUF 2
    BIND_CBUF 3
    BIND_CBUF 4
    BIND_CBUF 5
    BIND_CBUF 6
    BIND_CBUF 7

; one-time compute object setup on the compute subchannel (Mesa's nve4_screen_compute_setup, GP100 branch)
gp10x_push_compute_init:
    mov     rax, rdi
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_OBJECT, 1)
    mov     dword [rax + 4], GP10X_COMPUTE_CLASS
    add     rax, 8
    ; local memory base (SET_SHADER_LOCAL_MEMORY_A/B: high, low)
    mov     rdx, [rsi + CI_LOCAL_VA]
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_A, 2)
    mov     rcx, rdx
    shr     rcx, 32
    mov     [rax + 4], ecx
    mov     [rax + 8], edx
    add     rax, 12
    ; per-SM local memory size, non-throttled then throttled: high, low & ~0x7fff, 0xff
    mov     rdx, [rsi + CI_LOCAL_PER_SM]
    mov     r9d, NVC1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A
    call    .size3
    mov     r9d, NVC1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A
    call    .size3
    ; address windows for local and shared memory
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_WINDOW, 1)
    mov     dword [rax + 4], 0xff << 24
    mov     dword [rax + 8], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_SHADER_SHARED_MEMORY_WINDOW, 1)
    mov     dword [rax + 12], 0xfe << 24
    add     rax, 16
    ; the program region every PROGRAM_OFFSET counts from (SET_PROGRAM_REGION_A/B: high, low)
    mov     rdx, [rsi + CI_PROGRAM_REGION]
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_PROGRAM_REGION_A, 2)
    mov     rcx, rdx
    shr     rcx, 32
    mov     [rax + 4], ecx
    mov     [rax + 8], edx
    add     rax, 12
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SET_SPA_VERSION, 1)
    mov     dword [rax + 4], 0x400
    add     rax, 8
    ret
.size3:                                         ; r9d = method, rdx = size
    mov     ecx, r9d
    shr     ecx, 2
    or      ecx, (0x20000000 | (3 << 16) | (SUBCH_COMPUTE << 13))
    mov     [rax], ecx
    mov     rcx, rdx
    shr     rcx, 32
    mov     [rax + 4], ecx
    mov     ecx, edx
    and     ecx, ~0x7fff
    mov     [rax + 8], ecx
    mov     dword [rax + 12], 0xff
    add     rax, 16
    ret

; launch the QMD at rsi: SEND_PCAS_A = address >> 8, then SEND_SIGNALING_PCAS_B = invalidate | schedule
gp10x_push_launch:
    mov     rax, rdi
    mov     dword [rax], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SEND_PCAS_A, 1)
    mov     rcx, rsi
    shr     rcx, 8
    mov     [rax + 4], ecx
    mov     dword [rax + 8], PUSH_INCR(SUBCH_COMPUTE, NVC1C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rax + 12], 3
    add     rax, 16
    ret

; host semaphore on the channel (subchannel 0): SEMAPHOREA..D = address high, address low, payload, operation
%macro SEM4 1
    mov     rax, rdi
    mov     dword [rax], PUSH_INCR(0, NVC06F_SEMAPHOREA, 4)
    mov     rcx, rsi
    shr     rcx, 32
    and     ecx, 0xff
    mov     [rax + 4], ecx
    mov     ecx, esi
    and     ecx, ~3
    mov     [rax + 8], ecx
    mov     [rax + 12], edx
    mov     dword [rax + 16], %1
    add     rax, 20
    ret
%endmacro

; release: write the 4-byte payload once all earlier work in the channel is done (WFI is the default)
gp10x_push_sem_release:
    SEM4    (NVC06F_SEMAPHORED_OPERATION_RELEASE | NVC06F_SEMAPHORED_RELEASE_SIZE_4BYTE)

; acquire: hold the channel until the semaphore is >= the value; the channel may be switched out while it waits
gp10x_push_sem_acquire_geq:
    SEM4    (NVC06F_SEMAPHORED_OPERATION_ACQ_GEQ | NVC06F_SEMAPHORED_ACQUIRE_SWITCH_ENABLED)

; one copy on the copy subchannel: OFFSET_IN_UPPER..OFFSET_OUT_LOWER, LINE_LENGTH_IN, LAUNCH_DMA
gp10x_push_copy:
    mov     rax, rdi
    mov     dword [rax], PUSH_INCR(SUBCH_COPY, NVC1B5_OFFSET_IN_UPPER, 4)
    mov     r8, rdx
    shr     r8, 32
    and     r8d, 0x1ffff
    mov     [rax + 4], r8d
    mov     [rax + 8], edx
    mov     r8, rsi
    shr     r8, 32
    and     r8d, 0x1ffff
    mov     [rax + 12], r8d
    mov     [rax + 16], esi
    mov     dword [rax + 20], PUSH_INCR(SUBCH_COPY, NVC1B5_LINE_LENGTH_IN, 1)
    mov     [rax + 24], ecx
    mov     dword [rax + 28], PUSH_INCR(SUBCH_COPY, NVC1B5_LAUNCH_DMA, 1)
    mov     dword [rax + 32], NVC1B5_LAUNCH_COPY_FLUSHED
    add     rax, 36
    ret

; GPFIFO entry for a push buffer: GP_ENTRY0 = address bits 31:2, GP_ENTRY1 = address bits 39:32 | length << 10
; (main level, unconditional fetch: the form nouveau writes)
gp10x_gpfifo_entry:
    mov     rax, rdi
    shr     rax, 32
    and     eax, 0xff
    mov     ecx, esi
    and     ecx, 0x1fffff
    shl     ecx, 10
    or      eax, ecx
    shl     rax, 32
    mov     ecx, edi
    and     ecx, ~3
    or      rax, rcx
    ret

; The reserved area at the start of constant bank 0, as ptxas reads it on sm_61 (p106/docs/cbuf0_layout.md):
;   0x000/0x100 shared window base low/high   0x004/0x104 local window base low/high
;   0x008-0x010 block size x, y, z            0x014-0x01c grid size x, y, z
;   0x020 initial stack pointer               0x028/0x02c grid id   0x030+ environment registers   0x0fc dynamic smem
; The windows are the ones gp10x_push_compute_init sets (shared 0xfe << 24, local 0xff << 24). The stack pointer starts
; at the top of the thread's local memory (LP_LOCAL_LOW rounded down to 16): to be confirmed on a P106.
gp10x_fill_cbuf0:
    xor     eax, eax
    mov     ecx, 0x140 / 8
.z:
    mov     [rdi + rcx * 8 - 8], rax
    dec     ecx
    jnz     .z
    mov     dword [rdi + 0x000], 0xfe << 24
    mov     dword [rdi + 0x004], 0xff << 24
    mov     eax, [rsi + LP_BLOCK_X]
    mov     [rdi + 0x008], eax
    mov     eax, [rsi + LP_BLOCK_Y]
    mov     [rdi + 0x00c], eax
    mov     eax, [rsi + LP_BLOCK_Z]
    mov     [rdi + 0x010], eax
    mov     eax, [rsi + LP_GRID_X]
    mov     [rdi + 0x014], eax
    mov     eax, [rsi + LP_GRID_Y]
    mov     [rdi + 0x018], eax
    mov     eax, [rsi + LP_GRID_Z]
    mov     [rdi + 0x01c], eax
    mov     eax, [rsi + LP_LOCAL_LOW]
    and     eax, 0xfffff0
    mov     [rdi + 0x020], eax
    ret
