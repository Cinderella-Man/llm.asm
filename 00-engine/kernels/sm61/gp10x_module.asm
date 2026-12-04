; ============================================================================
; gp10x_module.asm - load a module image of compiled sm_61 kernels (p106/tools/sm61/gen_module.py) onto the selected
; card, and fill launch descriptors for its kernels with every constant bank they read (p106/docs/module_loader.md).
;
;   gp10x_module_load(rdi = module image, rsi = MR_* record to fill) -> rax = 0, or <0 (1: bad image, 2: code arena
;       full, 3: global data, 4: constant buffers)
;   gp10x_module_qmd(rdi = 256-byte QMD, rsi = MR_* record, edx = kernel index, rcx = LP_* record) -> rax = 0 or -1
;       The caller sets grid, block, LP_SMEM (dynamic shared bytes), constant bank 0 and the release in the LP record;
;       this sets the program offset, registers, barriers, shared (static + dynamic) and local memory from the
;       kernel's table, fills the QMD (gp10x_fill_qmd) and binds bank 2 (the kernel's), bank 3 and bank 4 (the
;       module's) where present. The QMD is built on the stack and stored whole (only writes to the caller's
;       256 bytes, which may be card memory: LA99).
;   gp10x_module_kernel(rdi = MR_* record, esi = kernel index) -> rax = the kernel's table entry (MK_*), 0 if none
;   gp10x_module_find(rdi = MR_* record, rsi = mangled name, NUL-terminated) -> eax = kernel index, -1 if absent
;
; Loading: the code goes into the card's code arena (GPU_CODE_VA, CPU-mapped) at the next 256-byte step; the global
; data (init bytes, then the zeroed part) and the constant buffers (bank 4, bank 3, then each kernel's bank 2, each
; at a 256-byte step) go into two VRAM buffers mapped for the CPU; the relocations put the global data's GPU addresses
; (and the vprintf stub's code offset) into banks 4 and 3. Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern gpu_alloc, g_gpu_cur, gp10x_fill_qmd, gp10x_qmd_bind_cbuf

global gp10x_module_load, gp10x_module_qmd, gp10x_module_kernel, gp10x_module_find

; ---- the image (gen_module.py)
%define MI_MAGIC            0
%define MI_KERNELS          4
%define MI_RELOCS           8
%define MI_CODE_BYTES       16
%define MI_GINIT_BYTES      24
%define MI_GZERO_BYTES      32
%define MI_BANK4_BYTES      40
%define MI_BANK3_BYTES      48
%define MI_STUB             56
%define MI_CODE             64
%define MI_GINIT            72
%define MI_BANK4            80
%define MI_BANK3            88
%define MI_RELOC_TAB        96
%define MI_KERNEL_TAB       104
%define MODULE_MAGIC        0x5336314d

; ---- a kernel's table entry
%define MK_CODE_OFF         0       ; u64, from the module's code
%define MK_BANK2_OFF        8       ; u64, from the image (0: none)
%define MK_CODE_BYTES       16
%define MK_REGS             20
%define MK_BARRIERS         24
%define MK_SHARED           28      ; static shared bytes
%define MK_LOCAL            32      ; local bytes a thread (frame or stack)
%define MK_CRS              36
%define MK_PARAM_BASE       40
%define MK_PARAM_BYTES      44
%define MK_BANK0_BYTES      48
%define MK_BANK2_BYTES      52
%define MK_NAME             56      ; u32: the mangled name's offset from the image
%define MK_NAME_LEN         60      ; u32
%define MK_SIZE             64

; ---- a relocation
%define MRL_BANK            0
%define MRL_OFFSET          4
%define MRL_KIND            8       ; 0 global init, 1 global zero, 2 vprintf stub (32-bit code offset)
%define MRL_VALUE           16
%define MRL_SIZE            24

; ---- the loaded module (filled by gp10x_module_load)
%define MR_IMAGE            0       ; u64
%define MR_PROGRAM          8       ; u32: the module code's offset in the code arena (PROGRAM_OFFSET base)
%define MR_GLOBAL_VA        16      ; u64: global init data (the zeroed part follows at MR_GZERO_VA)
%define MR_GZERO_VA         24      ; u64
%define MR_CONST_VA         32      ; u64: bank 4 at +0
%define MR_BANK3_VA         40      ; u64 (0: none)
%define MR_BANK2_VA         48      ; u64: the first kernel's bank 2 slot; kernels with one take 256-byte steps
%define MR_SIZE             56

section .text

; UP256 reg: round a register up to a multiple of 256
%macro UP256 1
    add     %1, 255
    and     %1, -256
%endmacro

gp10x_module_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi                            ; image
    mov     r13, rsi                            ; record
    cmp     dword [r12 + MI_MAGIC], MODULE_MAGIC
    jne     .bad
    mov     [r13 + MR_IMAGE], r12

    ; ---- code into the arena, at the next 256-byte step
    mov     rbx, [rel g_gpu_cur]
    mov     rax, [rbx + GPU_CODE_USED]
    UP256   rax
    mov     rcx, [r12 + MI_CODE_BYTES]
    lea     rdx, [rax + rcx]
    cmp     rdx, GPU_CODE_SIZE
    ja      .code_full
    mov     [r13 + MR_PROGRAM], eax
    mov     [rbx + GPU_CODE_USED], rdx
    mov     rdi, [rbx + GPU_CODE_VA]
    add     rdi, rax
    mov     rsi, r12
    add     rsi, [r12 + MI_CODE]
    rep     movsb

    ; ---- global data: init bytes, then (at a 256-byte step) the zeroed part, in CPU-mapped VRAM
    mov     rbp, [r12 + MI_GINIT_BYTES]
    UP256   rbp                                 ; rbp = the zeroed part's offset
    mov     rdi, rbp
    add     rdi, [r12 + MI_GZERO_BYTES]
    add     rdi, 0xfff
    and     rdi, -0x1000
    jnz     .g_size
    mov     edi, 0x1000
.g_size:
    mov     [rsp], rdi
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .global_fail
    mov     [r13 + MR_GLOBAL_VA], rax
    lea     rdx, [rax + rbp]
    mov     [r13 + MR_GZERO_VA], rdx
    mov     rdi, rax                            ; zero all, then copy the init bytes
    mov     rcx, [rsp]
    xor     eax, eax
    rep     stosb
    mov     rdi, [r13 + MR_GLOBAL_VA]
    mov     rsi, r12
    add     rsi, [r12 + MI_GINIT]
    mov     rcx, [r12 + MI_GINIT_BYTES]
    rep     movsb

    ; ---- constant buffers: bank 4, bank 3, then each kernel's bank 2, each at a 256-byte step
    mov     r14, [r12 + MI_BANK4_BYTES]
    UP256   r14                                 ; r14 = bank 3's offset
    mov     r15, [r12 + MI_BANK3_BYTES]
    UP256   r15
    add     r15, r14                            ; r15 = the first bank 2's offset
    mov     rdi, r15
    mov     ecx, [r12 + MI_KERNELS]
    mov     rsi, r12
    add     rsi, [r12 + MI_KERNEL_TAB]
.sum2:
    test    ecx, ecx
    jz      .sum2_done
    mov     eax, [rsi + MK_BANK2_BYTES]
    UP256   rax
    add     rdi, rax
    add     rsi, MK_SIZE
    dec     ecx
    jmp     .sum2
.sum2_done:
    add     rdi, 0xfff
    and     rdi, -0x1000
    jnz     .c_size
    mov     edi, 0x1000
.c_size:
    mov     [rsp + 8], rdi
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .const_fail
    mov     [r13 + MR_CONST_VA], rax
    mov     rdi, rax
    mov     rcx, [rsp + 8]
    xor     eax, eax
    rep     stosb
    mov     rdi, [r13 + MR_CONST_VA]            ; bank 4
    mov     rsi, r12
    add     rsi, [r12 + MI_BANK4]
    mov     rcx, [r12 + MI_BANK4_BYTES]
    rep     movsb
    xor     eax, eax
    cmp     qword [r12 + MI_BANK3_BYTES], 0
    je      .no3
    mov     rax, [r13 + MR_CONST_VA]
    add     rax, r14
    mov     rdi, rax
    mov     rsi, r12
    add     rsi, [r12 + MI_BANK3]
    mov     rcx, [r12 + MI_BANK3_BYTES]
    rep     movsb
    mov     rax, [r13 + MR_CONST_VA]
    add     rax, r14
.no3:
    mov     [r13 + MR_BANK3_VA], rax
    mov     rax, [r13 + MR_CONST_VA]
    add     rax, r15
    mov     [r13 + MR_BANK2_VA], rax
    mov     rdi, rax                            ; each kernel's bank 2
    mov     ebx, [r12 + MI_KERNELS]
    mov     rbp, r12
    add     rbp, [r12 + MI_KERNEL_TAB]
.copy2:
    test    ebx, ebx
    jz      .relocs
    mov     ecx, [rbp + MK_BANK2_BYTES]
    test    ecx, ecx
    jz      .next2
    mov     rdx, rdi
    mov     rsi, r12
    add     rsi, [rbp + MK_BANK2_OFF]
    rep     movsb
    mov     rdi, rdx
    mov     eax, [rbp + MK_BANK2_BYTES]
    UP256   rax
    add     rdi, rax
.next2:
    add     rbp, MK_SIZE
    dec     ebx
    jmp     .copy2

    ; ---- relocations into banks 4 and 3
.relocs:
    mov     ebx, [r12 + MI_RELOCS]
    mov     rbp, r12
    add     rbp, [r12 + MI_RELOC_TAB]
.rl:
    test    ebx, ebx
    jz      .done
    mov     rdi, [r13 + MR_CONST_VA]            ; the bank's start
    cmp     dword [rbp + MRL_BANK], 3
    jne     .rl_bank
    mov     rdi, [r13 + MR_BANK3_VA]
.rl_bank:
    mov     eax, [rbp + MRL_OFFSET]
    add     rdi, rax
    mov     rax, [rbp + MRL_VALUE]
    mov     ecx, [rbp + MRL_KIND]
    cmp     ecx, 1
    jb      .rl_init
    je      .rl_zero
    ; kind 2: the vprintf stub's code offset (from SET_PROGRAM_REGION), 32 bits
    mov     eax, [r13 + MR_PROGRAM]
    add     rax, [r12 + MI_STUB]
    mov     [rdi], eax
    jmp     .rl_next
.rl_init:
    add     rax, [r13 + MR_GLOBAL_VA]
    mov     [rdi], rax
    jmp     .rl_next
.rl_zero:
    add     rax, [r13 + MR_GZERO_VA]
    mov     [rdi], rax
.rl_next:
    add     rbp, MRL_SIZE
    dec     ebx
    jmp     .rl
.done:
    sfence
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
    jmp     .ret
.code_full:
    mov     rax, -2
    jmp     .ret
.global_fail:
    mov     rax, -3
    jmp     .ret
.const_fail:
    mov     rax, -4
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gp10x_module_kernel:
    mov     rax, [rdi + MR_IMAGE]
    cmp     esi, [rax + MI_KERNELS]
    jae     .none
    mov     ecx, esi
    imul    rcx, rcx, MK_SIZE
    add     rcx, [rax + MI_KERNEL_TAB]
    add     rax, rcx
    ret
.none:
    xor     eax, eax
    ret

gp10x_module_find:
    push    rbx
    push    r12
    mov     r8, [rdi + MR_IMAGE]
    mov     r9, r8
    add     r9, [r8 + MI_KERNEL_TAB]            ; the first entry
    xor     ebx, ebx
.k:
    cmp     ebx, [r8 + MI_KERNELS]
    jae     .none
    mov     r10, r8
    mov     eax, [r9 + MK_NAME]
    add     r10, rax                            ; the name
    mov     ecx, [r9 + MK_NAME_LEN]
    xor     edx, edx
.c:
    cmp     edx, ecx
    jae     .end
    mov     al, [rsi + rdx]
    cmp     al, [r10 + rdx]
    jne     .next
    inc     edx
    jmp     .c
.end:
    cmp     byte [rsi + rdx], 0                 ; the whole name, not a prefix
    jne     .next
    mov     eax, ebx
    jmp     .ret
.next:
    add     r9, MK_SIZE
    inc     ebx
    jmp     .k
.none:
    mov     eax, -1
.ret:
    pop     r12
    pop     rbx
    ret

gp10x_module_qmd:
    ; LA99: the QMD is built in a host buffer on the stack and then stored whole: gp10x_fill_qmd and
    ; gp10x_qmd_bind_cbuf set each field by a read, a mask and a write, and a QMD in card memory (a launch slot mapped
    ; through BAR1) made each of those ~40 reads a round trip over the card's PCIe link
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 264                            ; the QMD (256 bytes; rsp stays 16-byte aligned)
    mov     rbp, rdi                            ; the caller's QMD
    mov     r12, rsp                            ; the one being built
    mov     r13, rsi                            ; module record
    mov     r14, rcx                            ; LP record
    mov     r15d, edx                           ; kernel index
    mov     rdi, rsi
    mov     esi, edx
    call    gp10x_module_kernel
    test    rax, rax
    jz      .none
    mov     rbx, rax
    mov     rax, [rbx + MK_CODE_OFF]
    add     eax, [r13 + MR_PROGRAM]
    mov     [r14 + LP_PROGRAM_OFFSET], eax
    mov     eax, [rbx + MK_REGS]
    mov     [r14 + LP_REGS], eax
    mov     eax, [rbx + MK_BARRIERS]
    mov     [r14 + LP_BARRIERS], eax
    mov     eax, [rbx + MK_SHARED]
    add     [r14 + LP_SMEM], eax                ; static + the caller's dynamic shared memory
    mov     eax, [rbx + MK_LOCAL]
    add     eax, 15
    and     eax, -16
    mov     [r14 + LP_LOCAL_LOW], eax
    mov     rdi, r12
    mov     rsi, r14
    call    gp10x_fill_qmd
    ; bank 4: the module's (always present in compiled modules)
    mov     rax, [r13 + MR_IMAGE]
    mov     ecx, [rax + MI_BANK4_BYTES]
    test    ecx, ecx
    jz      .b3
    mov     rdi, r12
    mov     esi, 4
    mov     rdx, [r13 + MR_CONST_VA]
    call    gp10x_qmd_bind_cbuf
.b3:
    mov     rax, [r13 + MR_IMAGE]
    mov     ecx, [rax + MI_BANK3_BYTES]
    test    ecx, ecx
    jz      .b2
    mov     rdi, r12
    mov     esi, 3
    mov     rdx, [r13 + MR_BANK3_VA]
    call    gp10x_qmd_bind_cbuf
.b2:
    mov     ecx, [rbx + MK_BANK2_BYTES]
    test    ecx, ecx
    jz      .ok
    ; this kernel's bank 2 slot: after the slots of the earlier kernels that have one
    mov     rax, [r13 + MR_IMAGE]
    mov     rsi, rax
    add     rsi, [rax + MI_KERNEL_TAB]
    mov     rdx, [r13 + MR_BANK2_VA]
.slot:
    cmp     rsi, rbx
    je      .bind2
    mov     eax, [rsi + MK_BANK2_BYTES]
    UP256   rax
    add     rdx, rax
    add     rsi, MK_SIZE
    jmp     .slot
.bind2:
    mov     rdi, r12
    mov     esi, 2
    mov     ecx, [rbx + MK_BANK2_BYTES]
    call    gp10x_qmd_bind_cbuf
.ok:
    mov     rdi, rbp                            ; the QMD stored whole, writes only
    mov     rsi, rsp
    mov     ecx, 32
    rep     movsq
    xor     eax, eax
    jmp     .ret
.none:
    mov     rax, -1
.ret:
    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
