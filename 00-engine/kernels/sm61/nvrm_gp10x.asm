; ============================================================================
; nvrm_gp10x.asm - the driver layer for Pascal GP10x cards (P106, sm_61) on NVIDIA's 580 driver, in pure NASM.
;
; A copy of 00-engine/kernels/sm86/dense/nvrm.asm (the Ampere layer for the 610 open modules) with the Pascal
; changes, each marked "P106:" (p106/docs/driver_gp10x.md):
;   - the 580 driver's channel parameters (nvrm_consts_r580.inc: NV_CHANNEL_ALLOC_PARAMS is 368 bytes there);
;   - Pascal's classes: PASCAL_CHANNEL_GPFIFO_A (0xC06F), PASCAL_COMPUTE_B (0xC1C0), PASCAL_DMA_COPY_B (0xC1B5);
;   - no usermode doorbell (TURING_USERMODE_A is Turing and later) and no work submit token (Volta and later):
;     writing GPPut into the channel's USERD is the submission;
;   - USERD is the driver's, not the client's (client USERD memory is Volta and later): each channel's USERD is
;     mapped with NV_ESC_RM_MAP_MEMORY on the channel handle, and sits at the in-page offset that pLinearAddress
;     carries;
;   - GPFIFO entries in the main-level form nouveau writes; the host semaphore is SEMAPHOREA-D with a 4-byte payload
;     (the 64-bit SEM_ADDR/SEM_EXECUTE methods are Volta and later);
;   - the context share takes subcontext 0 (Pascal has no subcontexts);
;   - a 16 MiB code arena all kernels are loaded into: Pascal's QMD holds a 32-bit PROGRAM_OFFSET from
;     SET_PROGRAM_REGION, not a full address;
;   - several cards in one process, as CUDA does it: one client and one UVM address space opened by the first
;     gpu_init, then per card its device objects, channels and its own VA windows (CPU VA == GPU VA, so the windows of
;     different cards must not overlap); gpu_select switches the card the other calls act on;
;   - the compute object is set up by gp10x_push_compute_init (gp10x_launch.asm); launches use gp10x_fill_qmd
;     (QMD V02_01), so the Ampere gpu_fill_qmd_base is left out.
;
; Exports:
;   gpu_init(rdi = gpu_index) -> rax (0 on success, <0 error stage code)
;   gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on fail), rdx = hMemory   (flags as upstream)
;   gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> void   (Pascal releases write 4 bytes: the upper half
;                                                                   stays 0, so targets stay below 2^32)
;   gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes)
;   gpu_select(edi = gpu_index) -> void: later calls act on that card (P106: up to GPU_MAX_CARDS cards in one process)
;   gpu_share(rdi = GPU VA, rsi = size, edx = hMemory, ecx = other card) -> rax = 0 or <0 (P106): a CPU-mapped
;       system-memory allocation of the selected card made visible to another card at the same GPU address
;   g_gpu - card 0's context struct (GPU_CODE_VA: the code arena, SET_PROGRAM_REGION's base); g_gpus - all cards'
;   contexts, GPU_CTX_SIZE apart; g_gpu_cur - the selected card's context
; ============================================================================

bits 64
default rel

%include "nvrm_consts_r580.inc"                ; P106: the 580 driver's ABI and the Pascal classes
%include "gp10x_launch.inc"

extern gp10x_push_compute_init, gp10x_push_sem_release

; --- P106: PASCAL_DMA_COPY_B methods are in gp10x_launch.inc (clc1b5.h)
%define NVC1B5_DMA_COPY_PITCH_NP                0x00000182  ; NON_PIPELINED(2) | SRC_PITCH(1<<7) | DST_PITCH(1<<8)

%include "nvrm_gp10x.inc"                     ; allocation flags, context layout (shared with the module loader)


; GPFIFO layout inside 3 MiB buffer:
;   Compute ring:  offset 0x000000 (0x10000 entries * 8B = 0x80000)
;   Compute USERD: offset 0x080000 (GPPut at +140)
;   Copy ring:     offset 0x100000 (0x10000 entries * 8B = 0x80000)
;   Copy USERD:    offset 0x180000 (GPPut at +140)
%define GPFIFO_NUM_ENTRIES  0x10000
%define GPFIFO_MASK         0x0ffff
%define GPFIFO_COMP_OFF     0x000000
%define GPFIFO_COMP_USERD   0x080000   ; P106: unused (USERD is the driver's)
%define GPFIFO_COPY_OFF     0x100000
%define GPFIFO_COPY_USERD   0x180000   ; P106: unused

section .rodata
str_dev_ctl:    db "/dev/nvidiactl", 0
str_dev_uvm:    db "/dev/nvidia-uvm", 0
str_dev_pfx:    db "/dev/nvidia", 0

section .data
global g_gpu_cur
g_gpu_cur:      dq g_gpus                       ; P106: the selected card's context

section .bss
alignb 64
global g_gpu, g_gpus
g_gpus:                                         ; P106: one context per card
g_gpu:          resb GPU_CTX_SIZE * GPU_MAX_CARDS
g_shared_fds:   resd 4                          ; P106: ctl, uvm, uvm2 descriptors and the client, opened once
g_shared_ready: resd 1
g_gpu_verbose:  resd 1                          ; P106: nonzero: gpu_init reports each step on stderr
g_init_step:    resd 1                          ; P106: the step gpu_init is at (for a hang at a semaphore wait)

; Static ioctl scratch buffers (zero stack bloat!)
alignb 64
g_card_info:    resb CARDINFO_SIZE * 64         ; 4608 bytes
alignb 64
g_uvm_mapext:   resb UVM_MAPEXT_SIZE            ; 9264 bytes
alignb 64
g_tmp_params:   resb 512                        ; generic params scratch
g_dev_path:     resb 32                         ; "/dev/nvidiaX\0"

section .text
global gpu_init
global g_gpu_verbose, g_init_step
global gpu_select
global gpu_share
global gpu_alloc
global gpu_submit_compute
global gpu_submit_copy
global gpu_wait_u64
global gpu_dma_copy
global sys_write_str
global sys_print_u64
global sys_print_hex64

; ----------------------------------------------------------------------------
; Internal helpers
; ----------------------------------------------------------------------------

; P106: INIT_STEP n, "text": g_init_step = n; with g_gpu_verbose set, "gpu_init <card>: step n: text" on stderr
%macro INIT_STEP 2
[section .rodata]
%%msg: db %2, 10, 0
__?SECT?__
    mov     dword [rel g_init_step], %1
    cmp     dword [rel g_gpu_verbose], 0
    je      %%quiet
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r11
    mov     edi, %1
    lea     rsi, [rel %%msg]
    call    report_step
    pop     r11
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
%%quiet:
%endmacro

; report_step(edi = step, rsi = message): "gpu_init: step <n>: <message>" on stderr
report_step:
    push    rbx
    push    r12
    sub     rsp, 40
    mov     r12, rsi
    lea     rbx, [rsp]
    mov     dword [rbx], 'gpu_'
    mov     dword [rbx + 4], 'init'
    mov     dword [rbx + 8], ' ste'
    mov     word [rbx + 12], 'p '
    lea     rcx, [rbx + 14]
    mov     eax, edi
    cmp     eax, 10
    jb      .one
    xor     edx, edx
    mov     esi, 10
    div     esi
    add     al, '0'
    mov     [rcx], al
    inc     rcx
    mov     eax, edx
.one:
    add     al, '0'
    mov     [rcx], al
    mov     word [rcx + 1], ': '
    lea     rdx, [rcx + 3]
    sub     rdx, rbx
    mov     edi, 2
    mov     rsi, rbx
    mov     eax, 1                      ; write(2, prefix)
    syscall
    mov     rsi, r12
    xor     edx, edx
.len:
    cmp     byte [rsi + rdx], 0
    je      .w
    inc     edx
    jmp     .len
.w:
    mov     edi, 2
    mov     eax, 1
    syscall
    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; zero_mem(rdi = ptr, rcx = bytes)
zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

; open_rw(rdi = path) -> rax = fd (or <0)
open_rw:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     rdx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; do_ioctl(rdi = fd, rsi = req, rdx = arg) -> rax
do_ioctl:
    mov     eax, SYS_ioctl
    syscall
    ret

; P106: build_dev_path(): g_dev_path = "/dev/nvidia<minor>" of the selected card (minor < 100)
build_dev_path:
    push    rdi
    push    rsi
    push    rcx
    push    rdx
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     ecx, 11
    rep     movsb
    mov     rcx, [rel g_gpu_cur]
    mov     eax, [rcx + GPU_MINOR]
    cmp     eax, 10
    jb      .one
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one:
    add     al, '0'
    stosb
    mov     byte [rdi], 0
    pop     rdx
    pop     rcx
    pop     rsi
    pop     rdi
    ret

; P106: gpu_select(edi = gpu_index): later calls act on that card
gpu_select:
    imul    eax, edi, GPU_CTX_SIZE
    lea     rcx, [rel g_gpus]
    add     rcx, rax
    mov     [rel g_gpu_cur], rcx
    ret

; open_gpu_dev_fd() -> rax = fd (opens /dev/nvidia<minor> and registers ctl_fd)
open_gpu_dev_fd:
    push    rbx
    sub     rsp, 16
    call    build_dev_path              ; P106: the selected card's /dev/nvidia<minor>
    lea     rdi, [rel g_dev_path]
    call    open_rw
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rcx, [rel g_gpu_cur]
    mov     edx, [rcx + GPU_FD_CTL]
    mov     [rsp], edx
    mov     rdi, rbx
    mov     rsi, IOCTL_NV_REGISTER_FD
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     rax, rbx
    add     rsp, 16
    pop     rbx
    ret
.fail_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rax, -1
.fail:
    add     rsp, 16
    pop     rbx
    ret

; rm_alloc(edi = hParent, esi = hClass, rdx = pParams, ecx = paramsSize, r8d = hRoot) -> eax = hNew (0 on error)
rm_alloc:
    push    rbx
    sub     rsp, NVOS21_SIZE + 8        ; 40B -> aligned
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0

    mov     rbx, [rel g_gpu_cur]
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret

; rm_control(edi = hObject, esi = cmd, rdx = pParams, ecx = paramsSize) -> eax = status (0 = OK)
rm_control:
    push    rbx
    sub     rsp, NVOS54_SIZE + 8
    mov     rbx, [rel g_gpu_cur]
    mov     eax, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], eax
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret
.err_sys:
    mov     dword [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret

; gpu_map_to_cpu(edi = hMemory, rsi = size, rdx = target_va_or_0, ecx = map_flags, r8d = is_sysmem) -> rax = cpu_addr (or <0)
gpu_map_to_cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVOS33FD_SIZE + 8      ; 5 pushes + 64 + 8 = 112 (16B aligned)
    mov     r12d, edi                   ; hMemory
    mov     r13, rsi                    ; size
    mov     r14, rdx                    ; target_va
    mov     r15d, ecx                   ; map_flags

    ; Open fresh fd: /dev/nvidiactl if sysmem, else /dev/nvidia<minor> + REGISTER_FD
    test    r8d, r8d
    jnz     .open_ctl
    call    open_gpu_dev_fd
    jmp     .got_fd
.open_ctl:
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
.got_fd:
    test    rax, rax
    js      .fail
    mov     ebx, eax                    ; map_fd

    ; Zero NVOS33FD struct
    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem

    mov     r9, [rel g_gpu_cur]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_OFFSET], 0
    mov     [rsp + NVOS33_LENGTH], r13
    mov     [rsp + NVOS33_FLAGS], r15d
    mov     [rsp + NVOS33_FD], ebx

    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     r9, [rel g_gpu_cur]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close

    ; mmap(target_va, size, PROT_RW, MAP_SHARED | (MAP_FIXED if target_va), map_fd, 0)
    mov     r10d, MAP_SHARED
    test    r14, r14
    jz      .do_mmap
    or      r10d, MAP_FIXED
.do_mmap:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, PROT_RW
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ; Close map_fd after mmap (kernel holds mapping ref)
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
    jmp     .done

.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; P106: map_userd(edi = hChannel) -> rax = CPU pointer to the channel's USERD (or <0)
; RM keeps a Pascal channel's USERD in its own BAR1 area (kchannelGetUserdInfo_GM107); NV_ESC_RM_MAP_MEMORY on the
; channel handle maps it (kchannelMap_IMPL: offset 0, length within the 512-byte USERD). The mapping is set up from
; the page start (osMapPciMemoryAreaUser), and pLinearAddress carries the USERD's offset inside that page.
map_userd:
    push    rbx
    push    r12
    push    r13
    sub     rsp, NVOS33FD_SIZE + 8
    mov     r12d, edi
    call    open_gpu_dev_fd             ; BAR1 memory: map through /dev/nvidia<minor>
    test    rax, rax
    js      .fail
    mov     ebx, eax
    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem
    mov     r9, [rel g_gpu_cur]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_LENGTH], USERD_C06F_SIZE
    mov     [rsp + NVOS33_FD], ebx
    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     r9, [rel g_gpu_cur]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close
    mov     r13, [rsp + NVOS33_PLINEAR]
    and     r13d, 0xfff                 ; the USERD's offset inside the mapped page
    xor     edi, edi
    mov     esi, 0x1000
    mov     edx, PROT_RW
    mov     r10d, MAP_SHARED
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
    add     rax, r13
    jmp     .done
.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r13
    pop     r12
    pop     rbx
    ret

; P106: gpu_share(rdi = GPU VA, rsi = size, edx = hMemory, ecx = other card index) -> rax = 0, or -1 dup, -2 map, -3 UVM
; A system-memory allocation of the selected card (gpu_alloc with GPU_ALLOC_SYSMEM) becomes visible to another card
; at the same GPU address: the memory object is duplicated under that card's device (NV_ESC_RM_DUP_OBJECT; RM shares a
; system-memory descriptor across devices, memCopyConstruct in mem.c; VRAM would need peer access), mapped into that
; card's VA space (NV_ESC_RM_MAP_MEMORY_DMA) and, in the shared UVM address space, for that card's GPU
; (UVM_MAP_EXTERNAL_ALLOCATION; the external range already exists). The selected card stays selected.
gpu_share:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     r12, rdi                    ; va
    mov     r13, rsi                    ; size
    mov     r14d, edx                   ; hMemory (owner's)
    mov     rbp, [rel g_gpu_cur]        ; the owner, selected again at the end
    mov     edi, ecx
    call    gpu_select
    mov     rbx, [rel g_gpu_cur]        ; the other card

    mov     rdi, rsp
    mov     rcx, NVOS55_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVOS55_HCLIENT], eax
    mov     [rsp + NVOS55_HCLIENTSRC], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + NVOS55_HPARENT], eax
    mov     [rsp + NVOS55_HOBJECTSRC], r14d
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_DUP_OBJECT
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .dup_fail
    mov     eax, [rsp + NVOS55_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .dup_fail
    mov     r15d, [rsp + NVOS55_HOBJECT]    ; the duplicate, under the other card's device

    mov     rdi, rsp
    mov     rcx, NVOS46_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVOS46_HCLIENT], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + NVOS46_HDEVICE], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rsp + NVOS46_HDMA], eax
    mov     [rsp + NVOS46_HMEMORY], r15d
    mov     [rsp + NVOS46_LENGTH], r13
    mov     dword [rsp + NVOS46_FLAGS], NVOS46_FLAGS_MAP
    mov     [rsp + NVOS46_DMAOFFSET], r12
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY_DMA
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .map_fail
    mov     eax, [rsp + NVOS46_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .map_fail

    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r12
    mov     [rdi + UVM_MAPEXT_LENGTH], r13
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1  ; ReadWrite
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], r15d
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .uvm_fail
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .uvm_fail
    xor     eax, eax
    jmp     .ret
.dup_fail:
    mov     rax, -1
    jmp     .ret
.map_fail:
    mov     rax, -2
    jmp     .ret
.uvm_fail:
    mov     rax, -3
.ret:
    mov     [rel g_gpu_cur], rbp
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; alloc_va(rdi = size, rsi = align, edx = force_low) -> rax = va
alloc_va:
    mov     rcx, [rel g_gpu_cur]
    test    edx, edx
    jnz     .low
    mov     rax, [rcx + GPU_HIGH_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_HIGH_VA_CUR], r8
    ret
.low:
    mov     rax, [rcx + GPU_LOW_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_LOW_VA_CUR], r8
    ret

; ============================================================================
; gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on error), rdx = hMemory
; ============================================================================
gpu_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 72   ; space for NVMEMALLOC(128) + NVOS46(64) + align

    mov     r12, rdi                    ; requested size
    mov     r13d, esi                   ; flags

    ; Determine page_size: 2 MiB if (!sysmem && size >= 8 MiB), else 4 KiB
    mov     r14, 0x1000                 ; page_size = 4KB
    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .pg_ready
    cmp     r12, (8 << 20)
    jb      .pg_ready
    mov     r14, (2 << 20)              ; 2MB huge pages for big VRAM buffers
.pg_ready:
    ; Round size up to page_size
    lea     rax, [r14 - 1]
    add     r12, rax
    not     rax
    and     r12, rax                    ; r12 = aligned size

    ; Reserve GPU VA (low if cpu_access or LOW_VA flag)
    mov     edx, r13d
    and     edx, (GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    mov     rdi, r12
    mov     rsi, r14
    call    alloc_va
    mov     r15, rax                    ; r15 = va_addr

    ; Fill NV_MEMORY_ALLOCATION_PARAMS at [rsp]
    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem

    mov     rbx, [rel g_gpu_cur]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     [rsp + NVMEMALLOC_MEMSIZE], r12
    mov     [rsp + NVMEMALLOC_ALIGN], r14
    lea     rax, [r12 - 1]
    mov     [rsp + NVMEMALLOC_LIMIT], rax

    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .setup_sysmem

    ; VRAM allocation
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
    cmp     r14, (2 << 20)
    je      .vram_2m
    mov     eax, NVOS32_ATTR_VRAM_4K
    test    r13d, GPU_ALLOC_CONTIG
    jz      .vram_4k_set
    mov     eax, NVOS32_ATTR_VRAM_4K_C
.vram_4k_set:
    mov     dword [rsp + NVMEMALLOC_ATTR], eax
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_4K
    jmp     .do_rm_alloc_mem
.vram_2m:
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
.do_rm_alloc_mem:
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    jmp     .call_alloc_mem

.setup_sysmem:
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    test    r13d, GPU_ALLOC_CACHED
    jz      .sysmem_attr_ready
    or      dword [rsp + NVMEMALLOC_ATTR], 1 << 29 ; NVOS32_ATTR_COHERENCY_CACHED
.sysmem_attr_ready:
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM

.call_alloc_mem:
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     ebp, eax                    ; ebp = hMemory

    ; Optional CPU mapping at exact same VA (MAP_FIXED)!
    test    r13d, GPU_ALLOC_CPU
    jz      .uvm_map
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r15
    xor     ecx, ecx
    test    r13d, GPU_ALLOC_WC
    jz      .no_wc
    mov     ecx, NVOS33_FLAGS_WC
.no_wc:
    mov     r8d, r13d
    and     r8d, GPU_ALLOC_SYSMEM
    call    gpu_map_to_cpu
    cmp     rax, r15
    jne     .release_unmapped

.uvm_map:
    ; 1. UVM_CREATE_EXTERNAL_RANGE
    lea     rdi, [rsp + 128]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + 128 + UVM_EXTRANGE_BASE], r15
    mov     [rsp + 128 + UVM_EXTRANGE_LENGTH], r12
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + 128 + UVM_EXTRANGE_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    ; 2. NV_ESC_RM_MAP_MEMORY_DMA (bind hMemory into virtmem at dmaOffset=va)
    lea     rdi, [rsp + 128]
    mov     rcx, NVOS46_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + 128 + NVOS46_HCLIENT], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + 128 + NVOS46_HDEVICE], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rsp + 128 + NVOS46_HDMA], eax
    mov     [rsp + 128 + NVOS46_HMEMORY], ebp
    mov     [rsp + 128 + NVOS46_LENGTH], r12
    mov     dword [rsp + 128 + NVOS46_FLAGS], NVOS46_FLAGS_MAP
    mov     [rsp + 128 + NVOS46_DMAOFFSET], r15
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY_DMA
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + 128 + NVOS46_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    ; 3. UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r15
    mov     [rdi + UVM_MAPEXT_LENGTH], r12
    ; Copy 16-byte GPU UUID into perGpuAttributes[0]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1  ; ReadWrite
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], ebp

    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .fail
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    mov     rax, r15                    ; return GPU VA (== CPU ptr if GPU_ALLOC_CPU)
    mov     edx, ebp                    ; return hMemory in rdx
    jmp     .ret

.release_unmapped:
    ; A failed BAR mapping still owns its RM allocation. Return it before
    ; the caller retries with an unmapped VRAM object and staged DMA.
    mov     eax,[rbx+GPU_HROOT]
    mov     [rsp],eax
    mov     eax,[rbx+GPU_HDEVICE]
    mov     [rsp+4],eax
    mov     [rsp+8],ebp
    mov     dword [rsp+12],0
    mov     edi,[rbx+GPU_FD_CTL]
    mov     esi,IOCTL_NV_RM_FREE
    mov     rdx,rsp
    call    do_ioctl
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, NVMEMALLOC_SIZE + 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_compute:
    push    r9
    push    r10
    mov     r8, [rel g_gpu_cur]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    ; P106: GP_ENTRY0 = address bits 31:2, GP_ENTRY1 = address bits 39:32 | length << 10 (main level)
    mov     rax, rdi
    shr     rax, 32
    and     eax, 0xff
    mov     edx, esi
    and     edx, 0x1fffff
    shl     edx, 10
    or      eax, edx
    shl     rax, 32
    mov     edx, edi
    and     edx, ~3
    or      rax, rdx
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     r10, [r8 + GPU_USERD_COMP]
    mov     dword [r10 + USERD_C06F_GPPUT], ecx   ; P106: no doorbell before Volta; GPPut is the kick
    sfence
    pop     r10
    pop     r9
    ret

; ============================================================================
; gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_copy:
    push    r9
    push    r10
    mov     r8, [rel g_gpu_cur]
    mov     rcx, [r8 + GPU_COPY_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    ; P106: GP_ENTRY0 = address bits 31:2, GP_ENTRY1 = address bits 39:32 | length << 10 (main level)
    mov     rax, rdi
    shr     rax, 32
    and     eax, 0xff
    mov     edx, esi
    and     edx, 0x1fffff
    shl     edx, 10
    or      eax, edx
    shl     rax, 32
    mov     edx, edi
    and     edx, ~3
    or      rax, rdx
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COPY_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COPY_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     r10, [r8 + GPU_USERD_COPY]
    mov     dword [r10 + USERD_C06F_GPPUT], ecx   ; P106: no doorbell before Volta; GPPut is the kick
    sfence
    pop     r10
    pop     r9
    ret

; ============================================================================
; gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val)
; ============================================================================
gpu_wait_u64:
    lfence
.spin:
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .done
    pause
    jmp     .spin
.done:
    lfence
    ret

; ============================================================================
; gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes)
; Uses the Pascal copy engine (P106: PASCAL_DMA_COPY_B 0xC1B5) on COPY channel + waits for semaphore
; ============================================================================
gpu_dma_copy:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; size
    mov     rbx, [rel g_gpu_cur]
    mov     r8, [rbx + GPU_INIT_PB_VA]  ; pushbuffer at +0, semaphore at +0x8000
    lea     r9, [r8 + 0x8000]           ; sem_va (also CPU ptr!)
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    ; Build copy pushbuffer (P106: PASCAL_DMA_COPY_B methods, clc1b5.h, the same offsets as Ampere's):
    ;   nvm(4, OFFSET_IN_UPPER, src_hi, src_lo, dst_hi, dst_lo)
    ;   nvm(4, LINE_LENGTH_IN, size)
    ;   nvm(4, LAUNCH_DMA, NON_PIPELINED | SRC_PITCH | DST_PITCH)
    ;   host semaphore release SEMAPHOREA-D, 4-byte payload, after the copy (WFI)
    xor     ecx, ecx                    ; dword count
    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC1B5_OFFSET_IN_UPPER, 4)
    inc     ecx
    mov     rax, r13
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; src_hi
    inc     ecx
    mov     [r8 + rcx*4], r13d          ; src_lo
    inc     ecx
    mov     rax, r12
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; dst_hi
    inc     ecx
    mov     [r8 + rcx*4], r12d          ; dst_lo
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC1B5_LINE_LENGTH_IN, 1)
    inc     ecx
    mov     [r8 + rcx*4], r14d
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC1B5_LAUNCH_DMA, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC1B5_LAUNCH_COPY_FLUSHED   ; P106: flushed, so a copy into host memory is seen before the semaphore
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC06F_SEMAPHOREA, 4)
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    and     eax, 0xff
    mov     [r8 + rcx*4], eax           ; address bits 39:32
    inc     ecx
    mov     eax, r9d
    and     eax, ~3
    mov     [r8 + rcx*4], eax           ; address bits 31:2
    inc     ecx
    mov     [r8 + rcx*4], r10d          ; payload (4 bytes)
    inc     ecx
    mov     dword [r8 + rcx*4], (NVC06F_SEMAPHORED_OPERATION_RELEASE | NVC06F_SEMAPHORED_RELEASE_SIZE_4BYTE)
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12d, edi                   ; requested gpu_index (P106: 0 .. GPU_MAX_CARDS-1, by PCI address)
    cmp     r12d, GPU_MAX_CARDS
    jae     .err7
    call    gpu_select                  ; P106: this card's context
    mov     rbx, [rel g_gpu_cur]
    mov     rdi, rbx
    mov     rcx, GPU_CTX_SIZE
    call    zero_mem

    ; P106: per-card VA windows: low 4 GiB apart (all under 40 bits), high 64 GiB apart
    mov     eax, r12d
    shl     rax, 32
    mov     rcx, GPU_LOW_VA_BASE
    add     rax, rcx
    mov     [rbx + GPU_LOW_VA_CUR], rax
    mov     eax, r12d
    shl     rax, 36
    mov     rcx, GPU_HIGH_VA_BASE
    add     rax, rcx
    mov     [rbx + GPU_HIGH_VA_CUR], rax

    ; P106: one client and one UVM address space for all cards; later cards take them from the first
    cmp     dword [rel g_shared_ready], 0
    je      .first_card
    lea     rcx, [rel g_shared_fds]
    mov     eax, [rcx]
    mov     [rbx + GPU_FD_CTL], eax
    mov     eax, [rcx + 4]
    mov     [rbx + GPU_FD_UVM], eax
    mov     eax, [rcx + 8]
    mov     [rbx + GPU_FD_UVM2], eax
    mov     eax, [rcx + 12]
    mov     [rbx + GPU_HROOT], eax
    jmp     .card_info
.first_card:

    ; Step 1: Open /dev/nvidiactl, /dev/nvidia-uvm (x2)
    INIT_STEP 1, "open /dev/nvidiactl and /dev/nvidia-uvm"
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err2
    mov     [rbx + GPU_FD_UVM], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err3
    mov     [rbx + GPU_FD_UVM2], eax

    ; Step 2: RM_ALLOC(NV01_ROOT_CLIENT)
    INIT_STEP 4, "the root client"
    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

    ; Step 3: UVM_INITIALIZE + UVM_MM_INITIALIZE (ignore MM_INIT error like CUDA/tinygrad)
    INIT_STEP 5, "UVM initialize"
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_INIT_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_INITIALIZE
    lea     rdx, [rel g_tmp_params]
    call    do_ioctl
    test    rax, rax
    js      .err5
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_INIT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err5

    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rdx + UVM_MM_INIT_FD], eax
    mov     dword [rdx + UVM_MM_INIT_STATUS], 0
    mov     edi, [rbx + GPU_FD_UVM2]
    mov     rsi, IOCTL_UVM_MM_INITIALIZE
    call    do_ioctl                    ; non-fatal if EBUSY / already initialized

    ; P106: keep the client and the UVM descriptors for the other cards
    lea     rcx, [rel g_shared_fds]
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rcx], eax
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rcx + 4], eax
    mov     eax, [rbx + GPU_FD_UVM2]
    mov     [rcx + 8], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rcx + 12], eax
    mov     dword [rel g_shared_ready], 1

.card_info:
    ; Step 4: NV_ESC_CARD_INFO to find gpu_id & minor_number for gpu_index
    INIT_STEP 6, "card info, the card by PCI address, its device file"
    lea     rdi, [rel g_card_info]
    mov     rcx, CARDINFO_SIZE * 64
    call    zero_mem
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_card_info]
    call    do_ioctl
    test    rax, rax
    js      .err6

    ; Number valid devices by PCI domain, bus, slot and function. The RM
    ; array uses device-minor order, which can change across driver loads.
.select_card:
    lea     rsi,[rel g_card_info]
    mov     ecx,64
    mov     r8,-1                       ; lowest remaining PCI address
    xor     edi,edi                     ; selected record
.scan_cards:
    cmp     byte [rsi+CARDINFO_VALID],0
    je      .next_card
    mov     eax,[rsi+CARDINFO_PCI_DOMAIN]
    shl     rax,24
    mov     edx,[rsi+CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx,8
    or      rax,rdx
    cmp     rax,r8
    cmovb   rdi,rsi
    cmovb   r8,rax
.next_card:
    add     rsi,CARDINFO_SIZE
    dec     ecx
    jnz     .scan_cards
    test    rdi,rdi
    jz      .err7
    mov     rsi,rdi
    test    r12d,r12d
    jz      .found_card
    mov     byte [rdi+CARDINFO_VALID],0
    dec     r12d
    jmp     .select_card

.found_card:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rbx + GPU_ID], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rbx + GPU_MINOR], eax
    mov     rax, [rsi + CARDINFO_FB_SIZE]
    mov     [rbx + GPU_FB_SIZE], rax
    mov     eax, [rsi + CARDINFO_PCI_DOMAIN]    ; P106 (LA79): its PCI address, for a resumed run's BARs
    mov     [rbx + GPU_PCI_LOC], eax
    mov     eax, [rsi + CARDINFO_PCI_BUS]
    mov     [rbx + GPU_PCI_LOC + 4], eax

    ; Build "/dev/nvidia<minor>" in g_dev_path
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .one_digit
    ; Two digits (minor >= 10)
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one_digit:
    add     al, '0'
    stosb
    mov     byte [rdi], 0

    ; Open /dev/nvidia<minor> + REGISTER_FD
    call    open_gpu_dev_fd
    test    rax, rax
    js      .err8
    mov     [rbx + GPU_FD_DEV], eax

    ; Step 5: NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    INIT_STEP 9, "the GPU's device instance"
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_IDINFO_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_ID]
    mov     [rdx + CTRL_IDINFO_GPUID], eax
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     ecx, CTRL_IDINFO_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err9
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + CTRL_IDINFO_DEVINST]
    mov     [rbx + GPU_DEV_INST], eax

    ; Step 6: Alloc NV01_DEVICE_0, NV20_SUBDEVICE_0, NV01_MEMORY_VIRTUAL, TURING_USERMODE_A
    INIT_STEP 10, "device, subdevice, virtual memory"
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV0080_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_DEV_INST]
    mov     [rdx + NV0080_DEVICE_ID], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + NV0080_HCLIENT_SHARE], eax
    mov     dword [rdx + NV0080_VA_MODE], 0
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV01_DEVICE_0
    mov     ecx, NV0080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err10
    mov     [rbx + GPU_HDEVICE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV2080_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV20_SUBDEVICE_0
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NV2080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err11
    mov     [rbx + GPU_HSUBDEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVMEMVIRT_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, 0x0001ffffffffffff
    mov     [rdx + NVMEMVIRT_LIMIT], rax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_VIRTUAL
    mov     ecx, NVMEMVIRT_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err12
    mov     [rbx + GPU_HVIRTMEM], eax

    ; P106: no TURING_USERMODE_A doorbell on Pascal (writing GPPut is the submission)

    ; Step 7: PERF_BOOST to max P0 clocks!
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control                  ; ignore failure on non-boostable configs

    ; Step 8: Alloc FERMI_VASPACE_A + Get GPU UUID + UVM_REGISTER_GPU + UVM_REGISTER_GPU_VASPACE
    INIT_STEP 15, "address space, UUID, UVM registration"
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVVASPACE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVVASPACE_FLAGS], VASPACE_FLAGS_UVM
    mov     rax, 0x0001fffffb000000
    mov     [rdx + NVVASPACE_VASIZE], rax
    mov     qword [rdx + NVVASPACE_VABASE], 0x1000
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, FERMI_VASPACE_A
    mov     ecx, NVVASPACE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err15
    mov     [rbx + GPU_HVASPACE], eax

    ; Get binary 16-byte GPU UUID
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_GID_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_GID_FLAGS], 2         ; FORMAT_BINARY
    mov     dword [rdx + CTRL_GID_LENGTH], 16
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_GID_INFO
    mov     ecx, CTRL_GID_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err16
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rdx + CTRL_GID_DATA]
    mov     [rbx + GPU_UUID], rax
    mov     rax, [rdx + CTRL_GID_DATA + 8]
    mov     [rbx + GPU_UUID + 8], rax

    ; UVM_REGISTER_GPU
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGGPU_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGGPU_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGGPU_UUID + 8], rax
    mov     dword [rdx + UVM_REGGPU_RMFD], -1
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU
    call    do_ioctl
    test    rax, rax
    js      .err17
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGGPU_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err17

    ; UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGVA_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGVA_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGVA_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGVA_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGVA_HCLIENT], eax
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + UVM_REGVA_HVASPACE], eax
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU_VASPACE
    call    do_ioctl
    test    rax, rax
    js      .err18
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGVA_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err18

    ; Step 9: Alloc KEPLER_CHANNEL_GROUP_A + FERMI_CONTEXT_SHARE_A
    INIT_STEP 19, "channel group and context share"
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCHGRP_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err19
    mov     [rbx + GPU_HCHGRP], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCTXSHARE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCTXSHARE_HVASPACE], eax
    mov     dword [rdx + NVCTXSHARE_FLAGS], 0   ; P106: SUBCONTEXT_SYNC (subcontext 0; Pascal has no subcontexts)
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, FERMI_CONTEXT_SHARE_A
    mov     ecx, NVCTXSHARE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err20
    mov     [rbx + GPU_HCTXSHARE], eax

    ; Step 10: Allocate 3 MiB contiguous VRAM for GPFIFO rings + USERD (CPU WC mapped)
    INIT_STEP 21, "GPFIFO rings, the compute channel, its USERD"
    mov     rdi, (3 << 20)
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err21
    mov     [rbx + GPU_GPFIFO_VA], rax
    mov     [rbx + GPU_GPFIFO_HMEM], edx

    ; Allocate 4 MiB sysmem error notifier for Compute channel
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     r13d, edx                   ; r13d = hMem_notifier_comp

    ; Create Compute GPFIFO channel (P106: PASCAL_CHANNEL_GPFIFO_A = 0xC06F)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    ; P106: hUserdMemory = 0: the driver's own USERD (client USERD is Volta and later)

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, PASCAL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err23
    mov     [rbx + GPU_HCH_COMP], eax

    ; Attach PASCAL_COMPUTE_B (0xC1C0) to Compute channel
    mov     edi, eax
    mov     esi, PASCAL_COMPUTE_B
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err24
    mov     [rbx + GPU_HOBJ_COMP], eax

    ; P106: map the channel's USERD (no work submit token before Volta)
    mov     edi, [rbx + GPU_HCH_COMP]
    call    map_userd
    test    rax, rax
    js      .err25
    mov     [rbx + GPU_USERD_COMP], rax

    ; UVM_REGISTER_CHANNEL for Compute channel (64MB low VA range)
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COMP]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err26
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err26

    ; Step 11: Create Copy GPFIFO channel + PASCAL_DMA_COPY_B (0xC1B5)
    INIT_STEP 27, "the copy channel, its USERD"
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err27
    mov     r13d, edx

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COPY_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    ; P106: hUserdMemory = 0: the driver's own USERD

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, PASCAL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err28
    mov     [rbx + GPU_HCH_COPY], eax

    mov     edi, eax
    mov     esi, PASCAL_DMA_COPY_B
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err29
    mov     [rbx + GPU_HOBJ_COPY], eax

    ; P106: map the channel's USERD (no work submit token before Volta)
    mov     edi, [rbx + GPU_HCH_COPY]
    call    map_userd
    test    rax, rax
    js      .err30
    mov     [rbx + GPU_USERD_COPY], rax

    ; UVM_REGISTER_CHANNEL for Copy channel
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COPY]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err31
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err31

    ; Step 12: Schedule channel group (bEnable = 1)
    INIT_STEP 32, "schedule the channel group"
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err32

    ; Step 13: Alloc 16 MiB VRAM for shader local memory, the 16 MiB code arena (P106) + 64 KiB sysmem for init
    INIT_STEP 33, "local memory, code arena, init push buffer"
    ; pushbuf & semaphores
    mov     rdi, GP10X_LMEM_TOTAL
    xor     esi, esi                    ; pure VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_LMEM_VA], rax

    ; P106: code arena, CPU-mapped (write-combined) at the same VA so kernels are copied in by the CPU
    mov     rdi, GPU_CODE_SIZE
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_CODE_VA], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err34
    mov     [rbx + GPU_INIT_PB_VA], rax
    ; Zero semaphore at +0x8000
    mov     qword [rax + 0x8000], 0
    mov     qword [rbx + GPU_SEM_SEQ], 0

    ; Step 14: Initialize COMPUTE subchannel 1 & wait
    INIT_STEP 35, "compute object setup; waiting for the compute channel's semaphore"
    ; P106: SET_OBJECT(PASCAL_COMPUTE_B), local memory, windows, program region, SPA version
    ; (gp10x_push_compute_init, Mesa's GP100 setup), then a host semaphore release
    mov     r13, rax                    ; pushbuf
    lea     r14, [r13 + 0x8000]         ; sem
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r15, [rbx + GPU_SEM_SEQ]
    mov     rax, [rbx + GPU_CODE_VA]
    mov     [rsp + CI_PROGRAM_REGION], rax
    mov     rax, [rbx + GPU_LMEM_VA]
    mov     [rsp + CI_LOCAL_VA], rax
    mov     qword [rsp + CI_LOCAL_PER_SM], GP10X_LMEM_PER_SM
    mov     rdi, r13
    mov     rsi, rsp
    call    gp10x_push_compute_init
    mov     rdi, rax
    mov     rsi, r14
    mov     edx, r15d
    call    gp10x_push_sem_release
    sub     rax, r13
    shr     rax, 2
    mov     rdi, r13
    mov     rsi, rax
    call    gpu_submit_compute
    mov     rdi, r14
    mov     rsi, r15
    call    gpu_wait_u64

    ; Step 15: Initialize COPY subchannel 4 (P106: SET_OBJECT = PASCAL_DMA_COPY_B) & wait
    INIT_STEP 36, "copy object setup; waiting for the copy channel's semaphore"
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r15, [rbx + GPU_SEM_SEQ]
    mov     dword [r13], PUSH_INCR(SUBCH_COPY, 0, 1)
    mov     dword [r13 + 4], PASCAL_DMA_COPY_B
    lea     rdi, [r13 + 8]
    mov     rsi, r14
    mov     edx, r15d
    call    gp10x_push_sem_release
    sub     rax, r13
    shr     rax, 2
    mov     rdi, r13
    mov     rsi, rax
    call    gpu_submit_copy
    mov     rdi, r14
    mov     rsi, r15
    call    gpu_wait_u64

    INIT_STEP 0, "done"
    xor     eax, eax                    ; SUCCESS!
    jmp     .ret

%macro ERR_RET 1
.err%1:
    mov     rax, -%1
    jmp     .ret
%endmacro
ERR_RET 1
ERR_RET 2
ERR_RET 3
ERR_RET 4
ERR_RET 5
ERR_RET 6
ERR_RET 7
ERR_RET 8
ERR_RET 9
ERR_RET 10
ERR_RET 11
ERR_RET 12
ERR_RET 13
ERR_RET 14
ERR_RET 15
ERR_RET 16
ERR_RET 17
ERR_RET 18
ERR_RET 19
ERR_RET 20
ERR_RET 21
ERR_RET 22
ERR_RET 23
ERR_RET 24
ERR_RET 25
ERR_RET 26
ERR_RET 27
ERR_RET 28
ERR_RET 29
ERR_RET 30
ERR_RET 31
ERR_RET 32
ERR_RET 33
ERR_RET 34

.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Minimal zero-libc stdout print utilities
; ============================================================================
; sys_write_str(rdi = nul-terminated string)
sys_write_str:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

; sys_print_u64(rdi = value)
sys_print_u64:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    xor     r8d, r8d
    test    rax, rax
    jnz     .lp
    mov     byte [rsi], '0'
    mov     r8d, 1
    jmp     .wr
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    inc     r8d
    test    rax, rax
    jnz     .lp
    inc     rsi
.wr:
    mov     edi, 1
    mov     rdx, r8
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

; sys_print_hex64(rdi = value)
sys_print_hex64:
    sub     rsp, 32
    mov     byte [rsp], '0'
    mov     byte [rsp + 1], 'x'
    mov     rcx, 16
    mov     rax, rdi
.lp:
    mov     rdx, rax
    and     edx, 15
    cmp     edx, 10
    jb      .dig
    add     dl, 'a' - 10
    jmp     .st
.dig:
    add     dl, '0'
.st:
    mov     [rsp + rcx + 1], dl
    shr     rax, 4
    dec     rcx
    jnz     .lp
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 18
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret
