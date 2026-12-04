; ============================================================================
; qemu_entry.asm - the test bench for own.bin in QEMU (QUEUES LA90; p106/docs/own_program.md)
;
; A Multiboot 1 kernel for QEMU's -kernel. It puts QEMU's standard VGA into a 1920x1080, 32-bit linear framebuffer
; (the Bochs VBE registers), copies own.bin (the Multiboot module, QEMU's -initrd) to OWN_DEST and zeroes its state,
; fills the parameter block as own_load would on a machine with no NVIDIA card (the framebuffer, the display at
; 00:02.0, System RAM from the Multiboot memory size; the fault test when the command line says "fault"), builds an
; identity map of the first 4 GiB with 2 MiB pages, enters long mode and jumps to the program's first byte with every
; general register zero but RSP and interrupts off: the state kexec_load leaves.
;
; Build: nasm -f bin -I p106/own/ -o qemu_entry.bin p106/own/qemu_entry.asm
; Run:   qemu-system-x86_64 -machine pc -cpu max -m 512 -vga std -kernel qemu_entry.bin -initrd own.bin [-append fault]
; ============================================================================
bits 32
org 0x100000

%include "own_params.inc"

%define OWN_DEST        0x2000000               ; 32 MiB (the rig's loader uses 16 MiB: the program is position free)
%define SEG_STAGE       0x10000000              ; 256 MiB: where a segments file is moved first (QEMU needs -m 1024 then)
%define MB_MAGIC        0x1badb002
%define MB_FLAGS        0x00010002              ; memory information; the load addresses below (a flat image)

section .text
mb_header:
    dd      MB_MAGIC
    dd      MB_FLAGS
    dd      -(MB_MAGIC + MB_FLAGS)
    dd      mb_header
    dd      mb_header
    dd      0
    dd      bss_end
    dd      entry32

%macro VBE 2
    mov     dx, 0x1ce
    mov     ax, %1
    out     dx, ax
    mov     dx, 0x1cf
    mov     ax, %2
    out     dx, ax
%endmacro

entry32:
    cli
    cld
    mov     esp, stack_top
    mov     [mbi], ebx
    VBE     4, 0                                ; off, then 1920 x 1080 x 32 with the linear framebuffer
    VBE     1, 1920
    VBE     2, 1080
    VBE     3, 32
    VBE     4, 0x41
    mov     eax, 0x80001010                     ; 00:02.0 BAR0: the framebuffer
    mov     dx, 0xcf8
    out     dx, eax
    mov     dx, 0xcfc
    in      eax, dx
    and     eax, 0xfffffff0
    mov     [fb], eax
    ; own.bin: the first module
    mov     ebx, [mbi]
    test    dword [ebx], 1 << 3
    jz      $
    cmp     dword [ebx + 20], 1
    jb      $
    mov     esi, [ebx + 24]
    mov     ecx, [esi + 4]
    mov     esi, [esi]
    sub     ecx, esi
    mov     [mod_size], ecx
    cmp     dword [esi], 'LA90'                 ; own_load --qemu --save-segs: the segments, each to its address
    jne     .plain
    cmp     dword [esi + 4], 'SEGS'
    je      segments
.plain:
    mov     edi, OWN_DEST
    rep     movsb
    mov     ecx, [OWN_DEST + IH_MEM_SIZE]       ; the state past the file: zero
    sub     ecx, [mod_size]
    jbe     .z
    xor     eax, eax
    rep     stosb
.z:
    ; the parameter block
    mov     dword [entry_pa], OWN_DEST
    mov     edi, OWN_DEST + PB_OFF
    mov     ecx, PB_SIZE
    xor     eax, eax
    rep     stosb
    mov     edi, OWN_DEST + PB_OFF
    mov     dword [edi + PB_MAGIC], 'LA90'
    mov     dword [edi + PB_MAGIC + 4], 'PARM'
    mov     dword [edi + PB_VERSION], OWN_VERSION
    mov     dword [edi + PB_LOAD_ADDR], OWN_DEST
patch:                                          ; edi = the parameter block: QEMU's screen and RAM
    mov     eax, [fb]
    mov     [edi + PB_FB_BASE], eax
    mov     dword [edi + PB_FB_SIZE], 1920 * 1080 * 4
    mov     dword [edi + PB_FB_WIDTH], 1920
    mov     dword [edi + PB_FB_HEIGHT], 1080
    mov     dword [edi + PB_FB_STRIDE], 1920 * 4
    mov     dword [edi + PB_FB_BPP], 32
    mov     byte [edi + PB_FB_RPOS], 16
    mov     byte [edi + PB_FB_RSIZE], 8
    mov     byte [edi + PB_FB_GPOS], 8
    mov     byte [edi + PB_FB_GSIZE], 8
    mov     byte [edi + PB_FB_BPOS], 0
    mov     byte [edi + PB_FB_BSIZE], 8
    mov     dword [edi + PB_DISP_BDF], 0x80000010
    mov     dword [edi + PB_N_RAM], 2
    mov     dword [edi + PB_RAM + 8], 0x9f000   ; [0, 636 KiB)
    mov     dword [edi + PB_RAM + 16], 0x100000 ; [1 MiB, 1 MiB + mem_upper)
    mov     eax, [ebx + 8]
    shl     eax, 10
    add     eax, 0x100000
    mov     [edi + PB_RAM + 24], eax
    mov     dword [edi + PB_TSC_HZ], 0          ; QEMU's TSC: the program's assumed rate
    mov     dword [edi + PB_TSC_HZ + 4], 0
    mov     ebx, [mbi]
    lea     esi, [note]
    lea     edi, [edi + PB_NOTE]
.n:
    lodsb
    stosb
    test    al, al
    jnz     .n
    test    dword [ebx], 1 << 2                 ; "fault" on the command line: the exception self-test
    jz      .nofault
    mov     esi, [ebx + 16]
.f:
    mov     eax, [esi]
    test    al, al
    jz      .nofault
    cmp     eax, 'faul'
    jne     .fn
    cmp     byte [esi + 4], 't'
    jne     .fn
    mov     eax, [entry_pa]
    or      dword [eax + PB_OFF + PB_FLAGS], OWN_F_FAULT
    jmp     .nofault
.fn:
    inc     esi
    jmp     .f
.nofault:
    ; identity map of the first 4 GiB: PML4 -> PDPT -> 4 page directories of 2 MiB pages
    mov     edi, pml4
    mov     ecx, (4 + 2) * 4096 / 4
    xor     eax, eax
    rep     stosd
    mov     dword [pml4], pdpt + 3
    mov     dword [pdpt], pd + 3
    mov     dword [pdpt + 8], pd + 0x1000 + 3
    mov     dword [pdpt + 16], pd + 0x2000 + 3
    mov     dword [pdpt + 24], pd + 0x3000 + 3
    xor     ecx, ecx
.pd:
    mov     eax, ecx
    shl     eax, 21
    or      eax, 0x83
    mov     [pd + ecx * 8], eax
    inc     ecx
    cmp     ecx, 2048
    jb      .pd
    mov     eax, cr4
    or      eax, 1 << 5                         ; PAE only, as kexec leaves CR4
    mov     cr4, eax
    mov     eax, pml4
    mov     cr3, eax
    mov     ecx, 0xc0000080
    rdmsr
    or      eax, 1 << 8                         ; EFER.LME
    wrmsr
    mov     eax, cr0
    or      eax, 0x80000001
    mov     cr0, eax
    lgdt    [gdt_desc]
    jmp     0x08:long64

bits 64
long64:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     rsp, stack_top
    mov     eax, [entry_pa]
    push    rax
    xor     eax, eax
    xor     ebx, ebx
    xor     ecx, ecx
    xor     edx, edx
    xor     esi, esi
    xor     edi, edi
    xor     ebp, ebp
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    xor     r15d, r15d
    ret

; the segments file (own_load --qemu --save-segs): "LA90SEGS", u64 n, u64 entry, u64 0, then n x (u64 address, u64
; bytes in memory, u64 bytes in the file, u64 offset in the file), then the bytes. The file first moves to 256 MiB, out
; of the segments' way (the program's image starts at 4 MiB); each segment is copied to its address and its rest zeroed.
bits 32
segments:
    mov     edi, SEG_STAGE
    rep     movsb
    mov     ebp, SEG_STAGE
    mov     eax, [ebp + 16]
    mov     [entry_pa], eax
    mov     edx, [ebp + 8]                      ; n
    lea     ebx, [ebp + 32]
.s:
    test    edx, edx
    jz      .done
    mov     edi, [ebx]
    mov     esi, [ebx + 24]
    add     esi, ebp
    mov     ecx, [ebx + 16]
    rep     movsb
    mov     ecx, [ebx + 8]
    sub     ecx, [ebx + 16]
    jbe     .n
    xor     eax, eax
    rep     stosb
.n:
    add     ebx, 32
    dec     edx
    jmp     .s
.done:
    mov     edi, [entry_pa]
    add     edi, PB_OFF
    mov     ebx, [mbi]
    jmp     patch

align 8
gdt:
    dq      0
    dq      0x00af9a000000ffff
    dq      0x00cf92000000ffff
gdt_desc:
    dw      gdt_desc - gdt - 1
    dd      gdt
note:
    db      "qemu_entry: the QEMU test bench, no cards", 0

section .bss
alignb 4096
pml4:       resb 4096
pdpt:       resb 4096
pd:         resb 4 * 4096
stack:      resb 16384
stack_top:
mbi:        resd 1
fb:         resd 1
mod_size:   resd 1
entry_pa:   resd 1
alignb 16
bss_end:
