; ============================================================================
; own.asm - our own program, entered by a kexec in place of a Linux kernel (QUEUES LA90, step 1; p106/docs/own_program.md)
;
; Linux with NVIDIA's driver sets the nine P106 cards up (clocks, memory map, channels); a holder leaves a kernel
; launch prepared in each card's memory; our module stops the cards' PMUs after the driver's shutdown; then the kexec
; jumps here instead of into a Linux kernel. From then on nothing but this program runs.
;
; Entered as kexec_load() leaves the CPU: long mode, paging on with the old kernel's identity map of RAM, interrupts
; off, every general register zero but RSP, CR4 = PAE only. The program:
;   1. takes the CPU over: its own stack, GDT and TSS, an IDT whose handlers print any exception and the registers on
;      the screen, PAT, and its own page tables (identity, 2 MiB pages below 8 GiB, 1 GiB pages up to 512 GiB; RAM
;      write-back, the framebuffer write-combining, everything else uncached);
;   2. turns the display's bus mastering back on (Linux's shutdown clears it on every PCI device for a kexec) and
;      writes text on the firmware's framebuffer (base, size, stride and format from the parameter block);
;   3. turns the IOMMU's translation off if the old kernel left it on;
;   4. for each card: bus mastering back on (and on every bridge above it), MSI off, a flush page of its own (register
;      0x100c10), BOOT_0, the PMU's state, the clock words against the values read before the switch, the holder's
;      channel found by its ring, the card's own page tables walked to the holder's buffer and ring, their markers
;      read and a word written and read back through the PRAMIN window; then the prepared launch submitted through
;      the channel's doorbell (BAR1) and its output compared word for word with the run under the driver;
;   5. one summary line, PASS or FAIL in large letters, and halts.
;
; The image is position independent (every reference RIP-relative); the parameter block (own_params.inc) sits at a
; fixed offset and is filled by the loader (own_load) before kexec_load. own_load --hosted calls hosted_entry from a
; Linux process instead, under the driver: the same card code, no CPU or PCI setup, no flush page, text into a buffer.
;
; Build: nasm -f bin -I p106/own/ -I 02-baremetal-os/ -o own.bin p106/own/own.asm
; ============================================================================
bits 64
default rel
org 0

%include "own_params.inc"
%include "own_disk.inc"                         ; LA91: the disk record, FK_DISK

%define C_BG            0
%define C_TEXT          1
%define C_OK            2
%define C_BAD           3
%define C_WARN          4
%define C_HEAD          5
%define C_DIM           6

%define COM1            0x3f8
%ifndef LOW_GB
%define LOW_GB          8                       ; GiBs mapped with 2 MiB pages (the QEMU bench also builds it with 2)
%endif
%define SHADOW          0x10000                 ; text cells kept for scrolling
%define TSC_DEFAULT     2200000000

; ---- printing helpers (each keeps every register)
%macro PS 1                                     ; a string literal: PS "text" or PS {"text", 10}
    jmp     %%go
%%s:    db %1, 0
%%go:
    push    rsi
    lea     rsi, [rel %%s]
    call    pr_str
    pop     rsi
%endmacro
%macro PHEX 2                                   ; a 64-bit value, digits
    push    rax
    push    rcx
    mov     rax, %1
    mov     ecx, %2
    call    pr_hex
    pop     rcx
    pop     rax
%endmacro
%macro PHEXD 2                                  ; a 32-bit value, digits
    push    rax
    push    rcx
    mov     eax, %1
    mov     ecx, %2
    call    pr_hex
    pop     rcx
    pop     rax
%endmacro
%macro PDEC 1
    push    rax
    mov     rax, %1
    call    pr_dec
    pop     rax
%endmacro
%macro PDECD 1
    push    rax
    mov     eax, %1
    call    pr_dec
    pop     rax
%endmacro
%macro COLOR 1
    mov     byte [rel cur_color], %1
%endmacro
%macro NL 0
    call    pr_nl
%endmacro

section .text

; ============================================================================
; the image header and the parameter block
; ============================================================================
image_base:
    jmp     near start
    times IH_MAGIC - ($ - $$) db 0
    db      'LA90OWN1'
    dd      PB_OFF, PB_SIZE, PC_SIZE, OWN_MAXCARD
    dq      file_end
    dq      mem_end
    dd      OWN_VERSION
    dd      hosted_entry
    dd      hosted_text
    dd      hosted_len
    dd      HTEXT_SIZE
    dd      layer_hosted
    times IH_SIZE - ($ - $$) db 0
params:
    times PB_SIZE db 0

; ============================================================================
; entry from kexec
; ============================================================================
start:
    cli
    cld
    lea     rsp, [rel stack_top]
    lea     r15, [rel params]
    call    now
    mov     [rel t_entry], rax
    call    serial_init
    PS      {10, "own.bin (LA90): entered", 10}
    mov     rax, 'LA90PARM'
    cmp     [r15 + PB_MAGIC], rax
    jne     .bad
    cmp     dword [r15 + PB_VERSION], OWN_VERSION
    jne     .bad
    call    cpu_setup
    call    main_body
    jmp     halt_forever
.bad:
    PS      {"no parameter block: halted", 10}
    jmp     halt_forever

; ============================================================================
; entry from a Linux process (own_load --hosted): System V call, returns the verdict (0 PASS, 1 FAIL, 2 no card)
; ============================================================================
hosted_entry:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     byte [rel g_hosted], 1
    mov     dword [rel hosted_len], 0
    lea     r15, [rel params]
    call    now
    mov     [rel t_entry], rax
    mov     rax, 'LA90PARM'
    cmp     [r15 + PB_MAGIC], rax
    jne     .bad
    test    dword [r15 + PB_FLAGS], OWN_F_HOSTED
    jz      .bad
    call    main_body
    jmp     .out
.bad:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

halt_forever:
    cli
.h:
    hlt
    jmp     .h

; ============================================================================
; the CPU: CR0/CR4, GDT and TSS, IDT, PAT, page tables
; ============================================================================
cpu_setup:
    mov     rax, cr0
    and     eax, ~(1 << 2)                      ; EM off
    or      eax, (1 << 1)                       ; MP on
    mov     cr0, rax
    mov     rax, cr4
    or      eax, (1 << 9) | (1 << 10)           ; OSFXSR, OSXMMEXCPT (kexec leaves CR4 = PAE only)
    mov     cr4, rax
    call    gdt_setup
    call    idt_setup
    call    pat_setup
    call    paging_setup
    ret

gdt_setup:
    lea     rbx, [rel gdt]
    mov     qword [rbx], 0
    mov     rax, 0x00af9a000000ffff             ; 0x08: 64-bit code
    mov     [rbx + 8], rax
    mov     rax, 0x00cf92000000ffff             ; 0x10: data
    mov     [rbx + 16], rax
    lea     rdi, [rel tss]
    lea     rax, [rel stack_top]
    mov     [rdi + 0x04], rax                   ; RSP0
    lea     rax, [rel ist1_top]
    mov     [rdi + 0x24], rax                   ; IST1: #DF, #MC
    lea     rax, [rel ist2_top]
    mov     [rdi + 0x2c], rax                   ; IST2: NMI
    mov     word [rdi + 0x66], 104              ; no I/O bitmap
    mov     rax, rdi                            ; 0x18: the TSS (16 bytes)
    mov     rdx, rax
    and     edx, 0xffffff
    shl     rdx, 16
    or      rdx, 103
    mov     rcx, 0x89
    shl     rcx, 40
    or      rdx, rcx
    mov     rcx, rax
    shr     rcx, 24
    and     ecx, 0xff
    shl     rcx, 56
    or      rdx, rcx
    mov     [rbx + 0x18], rdx
    shr     rax, 32
    mov     [rbx + 0x20], rax
    lea     rax, [rel gdtr]
    mov     word [rax], 0x27
    mov     [rax + 2], rbx
    lgdt    [rax]
    lea     rax, [rel .reload]
    push    0x08
    push    rax
    o64 retf
.reload:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax
    mov     ax, 0x18
    ltr     ax
    ret

idt_setup:
    lea     rdi, [rel idt]
    lea     rsi, [rel isr_table]
    lea     r8, [rel image_base]
    xor     ecx, ecx
.e:
    mov     eax, [rsi + rcx * 4]
    add     rax, r8                             ; the stub's address
    mov     rdx, rax
    and     edx, 0xffff
    or      edx, 0x08 << 16                     ; selector
    mov     r9, 0x8e                            ; present, interrupt gate
    shl     r9, 40
    or      rdx, r9
    xor     r9d, r9d
    cmp     ecx, 8
    je      .ist1
    cmp     ecx, 18
    je      .ist1
    cmp     ecx, 2
    jne     .ist
    mov     r9d, 2
    jmp     .ist
.ist1:
    mov     r9d, 1
.ist:
    shl     r9, 32
    or      rdx, r9
    mov     r9, rax
    shr     r9, 16
    and     r9d, 0xffff
    shl     r9, 48
    or      rdx, r9
    mov     [rdi], rdx
    shr     rax, 32
    mov     [rdi + 8], rax
    add     rdi, 16
    inc     ecx
    cmp     ecx, 256
    jb      .e
    lea     rax, [rel idtr]
    mov     word [rax], 256 * 16 - 1
    lea     rdx, [rel idt]
    mov     [rax + 2], rdx
    lidt    [rax]
    ret

pat_setup:                                      ; Linux's own PAT: 0 WB, 1 WC, 2 UC-, 3 UC, 4 WB, 5 WP, 6 UC-, 7 WT
    wbinvd
    mov     ecx, 0x277
    mov     eax, 0x00070106
    mov     edx, 0x04070506
    wrmsr
    ret

; page tables: PML4[0] -> PDPT; PDPT[0..7] -> 8 page directories of 2 MiB pages; PDPT[8..511] 1 GiB pages, but the GiB
; that holds the framebuffer gets a page directory of its own, so only the framebuffer is write-combining (on rig 2 a
; card's BAR1 shares that GiB)
paging_setup:
    lea     rdi, [rel pd0]
    xor     ebx, ebx
.pd:
    mov     rax, rbx
    shl     rax, 21
    mov     esi, 0x200000
    call    page_bits
    or      rdx, rax
    mov     [rdi + rbx * 8], rdx
    inc     ebx
    cmp     ebx, LOW_GB * 512
    jb      .pd
    lea     rdi, [rel pdpt]
    xor     ebx, ebx
.pp:
    cmp     ebx, LOW_GB
    jae     .big
    lea     rax, [rel pd0]
    mov     rdx, rbx
    shl     rdx, 12
    add     rax, rdx
    or      rax, 3
    mov     [rdi + rbx * 8], rax
    jmp     .next
.big:
    mov     rax, rbx
    shl     rax, 30
    mov     r8, [r15 + PB_FB_BASE]
    test    r8, r8
    jz      .gib
    shr     r8, 30
    cmp     r8, rbx
    jne     .gib
    push    rdi                                 ; the framebuffer's GiB: 2 MiB pages
    push    rbx
    mov     r9, rax
    lea     rdi, [rel pd_fb]
    xor     ebx, ebx
.fbp:
    mov     rax, rbx
    shl     rax, 21
    add     rax, r9
    mov     esi, 0x200000
    call    page_bits
    or      rdx, rax
    mov     [rdi + rbx * 8], rdx
    inc     ebx
    cmp     ebx, 512
    jb      .fbp
    pop     rbx
    pop     rdi
    lea     rax, [rel pd_fb]
    or      rax, 3
    mov     [rdi + rbx * 8], rax
    mov     byte [rel pdfb_used], 1
    jmp     .next
.gib:
    mov     esi, 0x40000000
    call    page_bits
    or      rdx, rax
    mov     [rdi + rbx * 8], rdx
.next:
    inc     ebx
    cmp     ebx, 512
    jb      .pp
    lea     rdi, [rel pml4]
    lea     rax, [rel pdpt]
    or      rax, 3
    mov     [rdi], rax
    lea     rax, [rel pml4]
    mov     cr3, rax
    ret

; page_bits(rax = start, rsi = size) -> rdx: present, writable, large, and the memory type (PAT index 0 WB, 1 WC, 3 UC)
page_bits:
    push    rcx
    push    r8
    push    r9
    mov     r8, [r15 + PB_FB_BASE]
    test    r8, r8
    jz      .ram
    mov     r9, r8
    add     r9, [r15 + PB_FB_SIZE]
    cmp     rax, r9
    jae     .ram
    lea     rcx, [rax + rsi]
    cmp     r8, rcx
    jae     .ram
    mov     edx, 0x8b                           ; P RW PWT PS: write-combining
    jmp     .out
.ram:
    mov     ecx, [r15 + PB_N_RAM]
    cmp     ecx, OWN_MAXRAM
    jbe     .n
    mov     ecx, OWN_MAXRAM
.n:
    lea     r8, [r15 + PB_RAM]
.r:
    test    ecx, ecx
    jz      .uc
    cmp     rax, [r8]
    jb      .nr
    lea     r9, [rax + rsi]
    cmp     r9, [r8 + 8]
    ja      .nr
    mov     edx, 0x83                           ; P RW PS: write-back
    jmp     .out
.nr:
    add     r8, 16
    dec     ecx
    jmp     .r
.uc:
    mov     edx, 0x9b                           ; P RW PWT PCD PS: uncached
.out:
    pop     r9
    pop     r8
    pop     rcx
    ret

; ============================================================================
; the program
; ============================================================================
main_body:
    mov     rax, [r15 + PB_TSC_HZ]
    test    rax, rax
    jnz     .hz
    mov     rax, TSC_DEFAULT
.hz:
    mov     [rel g_tsc_hz], rax
    call    display_bm
    call    con_init
    COLOR   C_HEAD
    PS      "llm.asm P106: our own program after the switch (QUEUES LA90). No Linux, no NVIDIA driver."
    NL
    COLOR   C_DIM
    PS      "image at "
    lea     rax, [rel image_base]
    PHEX    rax, 10
    cmp     byte [rel g_hosted], 0
    je      .nh
    PS      " (hosted: a Linux process under the driver)"
.nh:
    PS      ", up "
    call    now
    sub     rax, [rel t_entry]
    call    pr_ms
    PS      "; loader: "
    lea     rsi, [r15 + PB_NOTE]
    mov     byte [rsi + 95], 0
    call    pr_str
    NL
    PS      "screen "
    PDECD   [r15 + PB_FB_WIDTH]
    PS      "x"
    PDECD   [r15 + PB_FB_HEIGHT]
    PS      " at "
    PHEX    [r15 + PB_FB_BASE], 10
    PS      ", stride "
    PDECD   [r15 + PB_FB_STRIDE]
    cmp     byte [rel pdfb_used], 0
    je      .nfb
    PS      " (its GiB in 2 MiB pages)"
.nfb:
    cmp     byte [rel disp_done], 0
    je      .nd
    PS      "; display "
    mov     eax, [r15 + PB_DISP_BDF]
    call    pr_bdf
    PS      " PCI command "
    movzx   eax, word [rel disp_cmd0]
    PHEXD   eax, 4
    PS      ">"
    movzx   eax, word [rel disp_cmd1]
    PHEXD   eax, 4
.nd:
    PS      "; TSC "
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    PDEC    rax
    PS      " MHz"
    NL
    COLOR   C_TEXT
    test    dword [r15 + PB_FLAGS], OWN_F_FAULT
    jz      .nf
    cmp     byte [rel g_hosted], 0
    jne     .nf
    call    fault_test
.nf:
    call    dmar_check
    test    dword [r15 + PB_FLAGS], OWN_F_NET   ; LA103: the network without a program: own.bin's echo, no card touched
    jz      .cards0
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      net_main                            ; returns the verdict to main_body's caller
.cards0:
    ; the cards
    mov     ecx, [r15 + PB_N_CARD]
    cmp     ecx, OWN_MAXCARD
    jbe     .nc
    mov     ecx, OWN_MAXCARD
.nc:
    mov     [rel n_cards], ecx
    test    ecx, ecx
    jnz     .cards
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      .nocard
    COLOR   C_WARN
    PS      "no card (the QEMU bench): the reply program runs anyway, and stops at its first card"
    NL
    COLOR   C_TEXT
    jmp     reply_run
.nocard:
    COLOR   C_WARN
    PS      "no card: the parameter block lists none, so there is nothing to check"
    NL
    mov     dword [rel verdict], 2
    jmp     .summary
.cards:
    lea     rbp, [r15 + PB_CARD]
    xor     ebx, ebx
    xor     r8d, r8d
.card:
    call    card_check
    add     r8d, eax
    add     rbp, PC_SIZE
    inc     ebx
    cmp     ebx, [rel n_cards]
    jb      .card
    mov     [rel n_ok], r8d
    mov     dword [rel verdict], 1
    cmp     r8d, [rel n_cards]
    jne     .notall
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jnz     reply_run                           ; LA90 step 2: the reply (does not return)
    mov     dword [rel verdict], 0
    jmp     .summary
.notall:
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      .summary
    COLOR   C_BAD
    PS      "the reply needs every card set up: not run"
    NL
.summary:
    cmp     dword [rel verdict], 0
    jne     .s1
    COLOR   C_OK
    jmp     .s3
.s1:
    cmp     dword [rel verdict], 1
    jne     .s2
    COLOR   C_BAD
    jmp     .s3
.s2:
    COLOR   C_WARN
.s3:
    PS      "summary: "
    PDECD   [rel n_ok]
    PS      " of "
    PDECD   [rel n_cards]
    PS      " cards pass (BOOT_0, PRAMIN window, markers, the prepared kernel's output as under the driver)"
    NL
    COLOR   C_DIM
    PS      "done "
    call    now
    sub     rax, [rel t_entry]
    call    pr_ms
    PS      " after entry; NMIs "
    PDECD   [rel nmi_count]
    cmp     byte [rel g_hosted], 0
    jne     .nhalt
    PS      "; halted: hold the power button to switch the rig off"
.nhalt:
    NL
    mov     eax, [rel verdict]
    lea     rsi, [rel s_pass]
    mov     r9d, C_OK
    test    eax, eax
    jz      .big
    lea     rsi, [rel s_fail]
    mov     r9d, C_BAD
    cmp     eax, 1
    je      .big
    lea     rsi, [rel s_nocard]
    mov     r9d, C_WARN
.big:
    call    ser_str
    call    big_line
    mov     al, 10
    call    ser_char
    call    beep_verdict
    mov     eax, [rel verdict]
    ret

; ============================================================================
; the display's bus mastering (Linux's shutdown clears it for a kexec), before the first pixel
; ============================================================================
display_bm:
    cmp     byte [rel g_hosted], 0
    jne     .r
    mov     edi, [r15 + PB_DISP_BDF]
    test    edi, edi
    jns     .r
    and     edi, 0xffff
    mov     esi, 4
    call    pci_rd16
    mov     [rel disp_cmd0], ax
    or      eax, 6
    mov     edx, eax
    call    pci_wr16
    call    pci_rd16
    mov     [rel disp_cmd1], ax
    mov     byte [rel disp_done], 1
.r:
    ret

; ============================================================================
; the IOMMU: translation off (the old kernel's tables do not map this program's flush pages)
; ============================================================================
dmar_check:
    mov     ecx, [r15 + PB_N_DMAR]
    test    ecx, ecx
    jnz     .some
    COLOR   C_DIM
    PS      "IOMMU: the loader listed no unit"
    NL
    COLOR   C_TEXT
    ret
.some:
    cmp     ecx, OWN_MAXDMAR
    jbe     .n
    mov     ecx, OWN_MAXDMAR
.n:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    xor     ebx, ebx
    COLOR   C_TEXT
    PS      "IOMMU:"
.u:
    mov     rdi, [r15 + PB_DMAR + rbx * 8]
    PS      " unit "
    PHEX    rdi, 8
    cmp     byte [rel g_hosted], 0
    je      .rd
    PS      " (hosted: not read)"
    jmp     .nx
.rd:
    mov     eax, [rdi + 0x1c]                   ; GSTS
    PS      " GSTS "
    PHEXD   eax, 8
    bt      eax, 31
    jc      .on
    PS      " translation off"
    jmp     .nx
.on:
    and     eax, 0x96ffffff                     ; the one-shot bits cleared, then TE off
    and     eax, 0x7fffffff
    mov     [rdi + 0x18], eax                   ; GCMD
    call    now
    mov     rsi, rax
.w:
    mov     eax, [rdi + 0x1c]
    bt      eax, 31
    jnc     .off
    call    now
    sub     rax, rsi
    mov     rdx, [rel g_tsc_hz]
    shr     rdx, 3                              ; 125 ms
    cmp     rax, rdx
    jb      .w
    COLOR   C_BAD
    PS      " translation on and would not turn off"
    COLOR   C_TEXT
    jmp     .nx
.off:
    PS      " translation was on, now off (GSTS "
    PHEXD   eax, 8
    PS      ")"
.nx:
    inc     ebx
    cmp     ebx, ecx
    jb      .u
    NL
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; ============================================================================
; one card: rbp = its record, ebx = its index -> eax = 1 if it passes
; r12 = BAR0, r13 = BAR1, r14 = failure bits
; ============================================================================
card_check:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    mov     r12, [rbp + PC_BAR0]
    mov     r13, [rbp + PC_BAR1]
    xor     r14d, r14d
    mov     dword [rel cur_win], -1
    mov     dword [rel bad_reads], 0
    mov     byte [rel win_saved], 0
    COLOR   C_HEAD
    PS      "card "
    PDECD   ebx
    PS      " "
    mov     eax, [rbp + PC_BDF]
    call    pr_bdf
    COLOR   C_TEXT
    test    dword [rbp + PC_FLAGS], PCF_PRESENT
    jnz     .present
    COLOR   C_BAD
    PS      ": not in the parameter block"
    NL
    or      r14d, 1
    jmp     .verdict
.present:
    mov     eax, [r12]
    PS      " BOOT_0 "
    PHEXD   eax, 8
    cmp     eax, 0xffffffff
    jne     .alive
    COLOR   C_BAD
    PS      ": the card does not answer"
    NL
    or      r14d, 1
    jmp     .verdict
.alive:
    test    dword [rbp + PC_FLAGS], PCF_CLK
    jz      .pmc
    cmp     eax, [rbp + PC_BOOT0]
    je      .pmc
    COLOR   C_BAD
    PS      " (before: "
    PHEXD   [rbp + PC_BOOT0], 8
    PS      ")"
    COLOR   C_TEXT
    or      r14d, 1
.pmc:
    mov     eax, [r12 + 0x1700]
    mov     [rel saved_win], eax
    mov     byte [rel win_saved], 1
    mov     eax, [r12 + 0x200]
    PS      " PMC_ENABLE "
    PHEXD   eax, 8
    bt      eax, 13
    jc      .pmurun
    PS      " PMU in reset"
    jmp     .temp
.pmurun:
    PS      " PMU running"
.temp:
    mov     eax, [r12 + 0x20460]
    bt      eax, 29
    jnc     .pci
    and     eax, 0x1fff8
    shr     eax, 8
    PS      " "
    PDECD   eax
    PS      " C"
.pci:
    cmp     byte [rel g_hosted], 0
    jne     .nopci
    call    card_pci
    jmp     .l2
.nopci:
    PS      " | hosted: no PCI writes"
.l2:
    NL
    PS      "  flush page "
    mov     eax, [r12 + 0x100c10]
    PHEXD   eax, 8
    cmp     byte [rel g_hosted], 0
    jne     .fph
    lea     rax, [rel flush_pages]
    mov     edx, ebx
    shl     rdx, 12
    add     rax, rdx
    shr     rax, 8
    mov     [r12 + 0x100c10], eax
    mov     eax, [r12 + 0x100c10]
    PS      ">"
    PHEXD   eax, 8
    jmp     .intr
.fph:
    PS      " (hosted: kept)"
.intr:
    PS      " | intr PMC "
    PHEXD   [r12 + 0x100], 8
    PS      " PFIFO "
    PHEXD   [r12 + 0x2100], 8
    PS      " PBDMA0 "
    PHEXD   [r12 + 0x40108], 8
    call    clk_compare
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      .step1
    COLOR   C_DIM                               ; LA90 step 2: the card's state is the reply test's, its holder's
    PS      "  the reply mode: the card's state is the reply test's (its holder's, handed over); no launch here"
    NL
    COLOR   C_TEXT
    jmp     .verdict
.step1:
    test    dword [rbp + PC_FLAGS], PCF_HOLDER
    jnz     .holder
    COLOR   C_WARN
    PS      "  no holder on this card: no marker or prepared launch to check"
    NL
    or      r14d, 2
    jmp     .verdict
.holder:
    call    holder_check
.verdict:
    cmp     dword [rel bad_reads], 0
    je      .v2
    COLOR   C_BAD
    PS      "  card memory reads failed: "
    PDECD   [rel bad_reads]
    PS      " reads gave 0xbad0fb.."
    NL
    or      r14d, 4
.v2:
    cmp     byte [rel win_saved], 0
    je      .v3
    mov     eax, [rel saved_win]
    mov     [r12 + 0x1700], eax
.v3:
    test    r14d, r14d
    jnz     .bad
    COLOR   C_OK
    PS      "  card "
    PDECD   ebx
    PS      ": PASS"
    NL
    mov     eax, 1
    jmp     .out
.bad:
    COLOR   C_BAD
    PS      "  card "
    PDECD   ebx
    PS      ": FAIL"
    NL
    xor     eax, eax
.out:
    COLOR   C_TEXT
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; the card's PCI side: bus mastering on every bridge above it and on the card, MSI off (prints, never fails)
card_pci:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    mov     ecx, [rbp + PC_N_BRIDGE]
    cmp     ecx, OWN_MAXBRIDGE
    jbe     .nb
    mov     ecx, OWN_MAXBRIDGE
.nb:
    xor     r8d, r8d                            ; bridges whose bus mastering was off
    xor     r9d, r9d
.b:
    cmp     r9d, ecx
    jae     .bd
    mov     edi, [rbp + PC_BRIDGE + r9 * 4]
    mov     esi, 4
    call    pci_rd16
    mov     edx, eax
    and     edx, 6
    cmp     edx, 6
    je      .bn
    or      eax, 6
    mov     edx, eax
    call    pci_wr16
    inc     r8d
.bn:
    inc     r9d
    jmp     .b
.bd:
    PS      " | bridges "
    PDECD   ecx
    PS      " ("
    PDECD   r8d
    PS      " set) cmd "
    mov     edi, [rbp + PC_BDF]
    mov     esi, 4
    call    pci_rd16
    mov     r10d, eax
    or      eax, 6
    mov     edx, eax
    call    pci_wr16
    call    pci_rd16
    PHEXD   r10d, 4
    PS      ">"
    PHEXD   eax, 4
    ; MSI off
    mov     esi, 0x34
    call    pci_rd8
    and     eax, 0xfc
    mov     r8d, 48
.c:
    test    eax, eax
    jz      .nomsi
    mov     r9d, eax
    mov     esi, eax
    call    pci_rd8
    cmp     eax, 5
    je      .msi
    lea     esi, [r9 + 1]
    call    pci_rd8
    and     eax, 0xfc
    dec     r8d
    jnz     .c
.nomsi:
    PS      " no MSI"
    jmp     .r
.msi:
    lea     esi, [r9 + 2]
    call    pci_rd16
    test    eax, 1
    jz      .msioff
    and     eax, 0xfffe
    mov     edx, eax
    call    pci_wr16
    PS      " MSI on>off"
    jmp     .r
.msioff:
    PS      " MSI off"
.r:
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; the clock words against the loader's reading before the switch; ends the line
clk_compare:
    test    dword [rbp + PC_FLAGS], PCF_CLK
    jnz     .go
    PS      " | clock words not read before"
    NL
    ret
.go:
    push    rax
    push    rdx
    push    rdi
    push    r8
    push    r9
    push    r10
    xor     r8d, r8d
    xor     r9d, r9d
.l:
    call    clk_off
    mov     eax, [r12 + rdi]
    cmp     eax, [rbp + PC_CLK + r8 * 4]
    je      .s
    inc     r9d
.s:
    inc     r8d
    cmp     r8d, OWN_NCLK
    jb      .l
    PS      " | clock words "
    mov     eax, OWN_NCLK
    sub     eax, r9d
    PDECD   eax
    PS      " of "
    PDECD   OWN_NCLK
    PS      " as before"
    NL
    test    r9d, r9d
    jz      .r
    COLOR   C_DIM
    PS      "  differ (before>now):"
    xor     r8d, r8d
    xor     r10d, r10d
.l2:
    call    clk_off
    mov     eax, [r12 + rdi]
    mov     edx, [rbp + PC_CLK + r8 * 4]
    cmp     eax, edx
    je      .s2
    PS      " "
    PHEXD   edi, 6
    PS      " "
    PHEXD   edx, 8
    PS      ">"
    PHEXD   eax, 8
    inc     r10d
    cmp     r10d, 4
    jae     .e
.s2:
    inc     r8d
    cmp     r8d, OWN_NCLK
    jb      .l2
.e:
    NL
    COLOR   C_TEXT
.r:
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rdx
    pop     rax
    ret

; clk_off(r8d = word index) -> edi = register: 0x137000 + 4i for i < 256, then 0x132000 + 4(i - 256)
clk_off:
    mov     edi, r8d
    cmp     edi, 256
    jae     .m
    shl     edi, 2
    add     edi, 0x137000
    ret
.m:
    sub     edi, 256
    shl     edi, 2
    add     edi, 0x132000
    ret

; ============================================================================
; the holder: channel, page tables, markers, the window's write test, then the launch
; ============================================================================
holder_check:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     r8, [rbp + PC_RING_VA]
    xor     ecx, ecx
.ch:
    mov     eax, [r12 + 0x800000 + rcx * 8]
    bt      eax, 31
    jnc     .chn
    mov     edx, eax
    shr     edx, 28
    and     edx, 3
    jnz     .chn                                ; the instance block in card memory only
    and     eax, 0x0fffffff
    shl     rax, 12
    mov     r9, rax
    lea     rdi, [r9 + 0x48]
    call    vram_rd
    cmp     eax, r8d
    jne     .chn
    lea     rdi, [r9 + 0x4c]
    call    vram_rd
    mov     r10d, eax
    mov     rdx, r8
    shr     rdx, 32
    xor     eax, edx
    test    eax, 0xff
    jz      .found
.chn:
    inc     ecx
    cmp     ecx, 512
    jb      .ch
    COLOR   C_BAD
    PS      "  no channel has the holder's ring "
    PHEX    r8, 10
    or      r14d, 8
    jmp     .nl
.found:
    mov     [rel ch_id], ecx
    PS      "  chan "
    PDECD   ecx
    PS      " inst "
    PHEX    r9, 9
    lea     rdi, [r9 + 0x200]
    call    vram_rd
    mov     r11d, eax
    lea     rdi, [r9 + 0x204]
    call    vram_rd
    shl     rax, 32
    mov     edx, r11d
    and     edx, 0xfffff000
    or      rax, rdx
    mov     [rel pdb], rax
    mov     dword [rel big_shift], 17
    bt      r11d, 11
    jnc     .b17
    mov     dword [rel big_shift], 16
.b17:
    PS      " pd "
    PHEX    [rel pdb], 9
    mov     rdi, [rbp + PC_BUF_VA]
    call    xlate
    jc      .xbuf
    mov     [rel buf_pa], rax
    PS      " | buf "
    PHEX    rax, 9
    mov     rdi, rax
    xor     ecx, ecx
.mk:
    call    vram_rd
    cmp     eax, [rbp + PC_MARK + rcx * 4]
    jne     .mkbad
    add     rdi, 4
    inc     ecx
    cmp     ecx, 4
    jb      .mk
    PS      " marker ok"
    mov     rdi, [rel buf_pa]                   ; the window's write test on a word nothing uses
    mov     eax, [rbp + PC_SCRATCH_OFF]
    add     rdi, rax
    call    vram_rd
    mov     r11d, eax
    mov     esi, ebx
    or      esi, 0x5a5a0000
    call    vram_wr
    call    vram_rd
    cmp     eax, esi
    jne     .wbad
    mov     esi, r11d
    call    vram_wr
    call    vram_rd
    cmp     eax, r11d
    jne     .wbad
    PS      ", write ok"
    mov     rdi, [rbp + PC_RING_VA]
    mov     eax, [rbp + PC_RMARK_OFF]
    add     rdi, rax
    call    xlate
    jc      .xring
    mov     rdi, rax
    xor     ecx, ecx
.rk:
    call    vram_rd
    cmp     eax, [rbp + PC_RMARK + rcx * 4]
    jne     .rkbad
    add     rdi, 4
    inc     ecx
    cmp     ecx, 4
    jb      .rk
    PS      " | ring marker ok"
    mov     eax, [r12 + 0x2254]                 ; the channels' USERD area in BAR1
    bt      eax, 28
    jnc     .nouserd
    and     eax, 0x0fffffff
    shl     rax, 12
    mov     edx, [rel ch_id]
    shl     edx, 9
    add     rax, rdx
    mov     [rel userd], rax
    lea     rdx, [rax + 0x200]
    cmp     rdx, [rbp + PC_BAR1_SIZE]
    ja      .nouserd
    mov     ecx, [r13 + rax + 0x88]             ; GPGet
    mov     edx, [r13 + rax + 0x8c]             ; GPPut
    PS      " | GPGet "
    PDECD   ecx
    PS      " GPPut "
    PDECD   edx
    cmp     ecx, edx
    jne     .busy
    mov     [rel slot], edx
    cmp     edx, [rbp + PC_PUT]
    je      .slotok
    COLOR   C_WARN
    PS      " (holder: "
    PDECD   [rbp + PC_PUT]
    PS      ")"
    COLOR   C_TEXT
.slotok:
    mov     ecx, r10d
    shr     ecx, 16
    and     ecx, 0x1f
    mov     eax, 1
    shl     eax, cl
    mov     [rel ring_n], eax
    NL
    call    launch
    jmp     .out
.xbuf:
    COLOR   C_BAD
    PS      " | the page tables do not map the buffer "
    jmp     .xcode
.xring:
    COLOR   C_BAD
    PS      " | the page tables do not map the ring "
.xcode:
    PHEX    rdi, 10
    PS      " (step "
    PDECD   eax
    PS      ")"
    or      r14d, 16
    jmp     .nl
.mkbad:
    COLOR   C_BAD
    PS      " marker word "
    PDECD   ecx
    PS      " is "
    PHEXD   eax, 8
    or      r14d, 16
    jmp     .nl
.wbad:
    COLOR   C_BAD
    PS      " the window's write test read "
    PHEXD   eax, 8
    or      r14d, 16
    jmp     .nl
.rkbad:
    COLOR   C_BAD
    PS      " | ring marker word "
    PDECD   ecx
    PS      " is "
    PHEXD   eax, 8
    or      r14d, 16
    jmp     .nl
.nouserd:
    COLOR   C_BAD
    PS      " | no USERD area (0x2254 "
    PHEXD   [r12 + 0x2254], 8
    PS      ")"
    or      r14d, 32
    jmp     .nl
.busy:
    COLOR   C_BAD
    PS      ": the channel is not idle"
    or      r14d, 32
.nl:
    NL
    COLOR   C_TEXT
.out:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; the prepared launch through the doorbell, waited for and compared (prints one line)
launch:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     rdi, [rel buf_pa]                   ; before: the done word, the completion word, the output
    mov     eax, [rbp + PC_DONE_OFF]
    add     rdi, rax
    call    vram_rd
    mov     r9d, eax
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_REL_OFF]
    add     rdi, rax
    call    vram_rd
    mov     r10d, eax
    call    count_written
    mov     r11d, eax
    PS      "  before: done "
    PHEXD   r9d, 2
    PS      " compl "
    PHEXD   r10d, 4
    PS      " written "
    PDECD   r11d
    cmp     r9d, [rbp + PC_DONE_VAL]
    je      .stale
    test    r11d, r11d
    jnz     .stale
    test    dword [r15 + PB_FLAGS], OWN_F_NOLAUNCH
    jz      .go
    PS      " | launch not submitted (no-launch run)"
    jmp     .nl
.stale:
    COLOR   C_BAD
    PS      ": the holder's launch has run already"
    or      r14d, 64
    jmp     .nl
.go:
    mov     rdi, [rbp + PC_RING_VA]
    mov     eax, [rel slot]
    lea     rdi, [rdi + rax * 8]
    call    xlate
    jc      .xf
    mov     rdi, rax
    mov     rax, [rbp + PC_ENTRY]
    mov     esi, eax
    call    vram_wr
    add     rdi, 4
    shr     rax, 32
    mov     esi, eax
    call    vram_wr
    sub     rdi, 4
    call    vram_rd                             ; the entry is in card memory before the doorbell
    mfence
    call    now
    mov     r8, rax
    mov     eax, [rel slot]
    inc     eax
    mov     ecx, [rel ring_n]
    dec     ecx
    jnz     .mask
    mov     ecx, 0xffff
.mask:
    and     eax, ecx
    mov     rdx, [rel userd]
    mov     [r13 + rdx + 0x8c], eax             ; the doorbell: GPPut
    mfence
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_DONE_OFF]
    add     rdi, rax
.w:
    call    vram_rd
    cmp     eax, [rbp + PC_DONE_VAL]
    je      .done
    call    now
    sub     rax, r8
    mov     rdx, [rel g_tsc_hz]
    imul    rdx, rdx, 10
    cmp     rax, rdx
    jb      .w
    call    vram_rd
    COLOR   C_BAD
    PS      " | launch: done "
    PHEXD   eax, 8
    PS      " after 10 s: not finished"
    mov     rdx, [rel userd]
    PS      " (GPGet "
    PDECD   [r13 + rdx + 0x88]
    PS      ")"
    or      r14d, 128
    jmp     .nl
.done:
    call    now
    sub     rax, r8
    mov     r8, rax
    PS      " | launch: done "
    PHEXD   [rbp + PC_DONE_VAL], 2
    PS      " in "
    mov     rax, r8
    call    pr_ms
    ; the output against the run under the driver
    xor     ecx, ecx                            ; byte offset
    xor     r9d, r9d                            ; differ
    xor     r10d, r10d                          ; not written
.cmp:
    cmp     ecx, [rbp + PC_N_BYTES]
    jae     .cmpd
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_DST_OFF]
    add     rdi, rax
    add     rdi, rcx
    call    vram_rd
    mov     esi, eax
    cmp     eax, [rbp + PC_UNWRITTEN]
    jne     .wr
    inc     r10d
.wr:
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_REF_OFF]
    add     rdi, rax
    add     rdi, rcx
    call    vram_rd
    cmp     eax, esi
    je      .same
    inc     r9d
.same:
    add     ecx, 4
    jmp     .cmp
.cmpd:
    mov     eax, [rbp + PC_N_BYTES]
    shr     eax, 2
    PS      ", "
    PDECD   eax
    PS      " outputs: "
    PDECD   r9d
    PS      " differ, "
    PDECD   r10d
    PS      " unwritten"
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_REL_OFF]
    add     rdi, rax
    call    vram_rd
    PS      ", compl "
    PHEXD   eax, 4
    cmp     eax, [rbp + PC_REL_VAL]
    je      .rel
    or      r14d, 256
.rel:
    PS      " | intr "
    PHEXD   [r12 + 0x100], 8
    PS      " "
    PHEXD   [r12 + 0x2100], 8
    PS      " "
    PHEXD   [r12 + 0x40108], 8
    test    r9d, r9d
    jnz     .cbad
    test    r10d, r10d
    jz      .nl
.cbad:
    or      r14d, 256
    jmp     .nl
.xf:
    COLOR   C_BAD
    PS      " | the page tables do not map the ring's slot"
    or      r14d, 16
.nl:
    NL
    COLOR   C_TEXT
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; count_written -> eax: output words that no longer hold the "unwritten" value
count_written:
    push    rcx
    push    rdx
    push    rdi
    xor     ecx, ecx
    xor     edx, edx
.l:
    cmp     ecx, [rbp + PC_N_BYTES]
    jae     .d
    mov     rdi, [rel buf_pa]
    mov     eax, [rbp + PC_DST_OFF]
    add     rdi, rax
    add     rdi, rcx
    call    vram_rd
    cmp     eax, [rbp + PC_UNWRITTEN]
    je      .n
    inc     edx
.n:
    add     ecx, 4
    jmp     .l
.d:
    mov     eax, edx
    pop     rdi
    pop     rdx
    pop     rcx
    ret

; ============================================================================
; card memory through BAR0's PRAMIN window (register 0x1700: the window's address >> 16, 1 MiB at BAR0 + 0x700000)
; ============================================================================
vram_rd:                                        ; rdi = card address -> eax
    push    rdx
    mov     rdx, rdi
    shr     rdx, 20
    cmp     edx, [rel cur_win]
    je      .in
    mov     [rel cur_win], edx
    shl     edx, 4
    mov     [r12 + 0x1700], edx
    mov     edx, [r12 + 0x1700]
.in:
    mov     edx, edi
    and     edx, 0xfffff
    mov     eax, [r12 + 0x700000 + rdx]
    mov     edx, eax
    shr     edx, 8
    cmp     edx, 0xbad0fb
    jne     .ok
    inc     dword [rel bad_reads]
.ok:
    pop     rdx
    ret

vram_wr:                                        ; rdi = card address, esi = value
    push    rax
    push    rdx
    call    vram_rd
    mov     edx, edi
    and     edx, 0xfffff
    mov     [r12 + 0x700000 + rdx], esi
    pop     rdx
    pop     rax
    ret

vram_rd64:                                      ; rdi -> rax
    push    rdx
    push    rdi
    call    vram_rd
    mov     edx, eax
    add     rdi, 4
    call    vram_rd
    shl     rax, 32
    or      rax, rdx
    pop     rdi
    pop     rdx
    ret

; xlate(rdi = GPU address) -> rax = card address, CF clear; CF set and eax = the failing step on failure.
; The card's page tables (version 2, as nouveau's gp100): levels by VA bits 48:47, 46:38, 37:29, then a dual entry for
; bits 28:21 (a 2 MiB page, or a table of big pages, or a table of 4 KiB pages); a table entry's aperture 1 = card
; memory, a page's 0 = card memory.
xlate:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    mov     r8, rdi
    mov     rbx, [rel pdb]
    mov     rcx, r8
    shr     rcx, 47
    and     ecx, 3
    mov     esi, 10
    call    .pde
    jc      .fail
    mov     rcx, r8
    shr     rcx, 38
    and     ecx, 0x1ff
    mov     esi, 11
    call    .pde
    jc      .fail
    mov     rcx, r8
    shr     rcx, 29
    and     ecx, 0x1ff
    mov     esi, 12
    call    .pde
    jc      .fail
    mov     rcx, r8
    shr     rcx, 21
    and     ecx, 0xff
    shl     rcx, 4
    lea     rdi, [rbx + rcx]
    call    vram_rd64
    mov     rsi, rax                            ; the low half (big pages or a 2 MiB page)
    lea     rdi, [rbx + rcx + 8]
    call    vram_rd64
    mov     rdx, rax                            ; the high half (4 KiB pages)
    test    sil, 1
    jz      .not2m
    mov     rax, rsi
    shr     rax, 1
    and     eax, 3
    jnz     .f20
    mov     rax, rsi
    shr     rax, 8
    and     eax, 0x1ffffff
    shl     rax, 12
    mov     rcx, r8
    and     ecx, 0x1fffff
    add     rax, rcx
    jmp     .ok
.not2m:
    mov     rax, rdx
    shr     rax, 1
    and     eax, 3
    cmp     eax, 1
    jne     .big
    mov     rax, rdx                            ; a table of 4 KiB pages
    shr     rax, 8
    and     eax, 0x1ffffff
    shl     rax, 12
    mov     rcx, r8
    shr     rcx, 12
    and     ecx, 0x1ff
    lea     rdi, [rax + rcx * 8]
    call    vram_rd64
    test    al, 1
    jz      .big
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    jnz     .f21
    shr     rax, 8
    and     eax, 0x1ffffff
    shl     rax, 12
    mov     rcx, r8
    and     ecx, 0xfff
    add     rax, rcx
    jmp     .ok
.big:
    mov     rax, rsi
    shr     rax, 1
    and     eax, 3
    cmp     eax, 1
    jne     .f23
    mov     rax, rsi                            ; a table of big pages: address bits 35:4 << 8
    shr     rax, 4
    mov     ecx, eax
    mov     rax, rcx
    shl     rax, 8
    mov     rdx, r8
    and     edx, 0x1fffff
    mov     ecx, [rel big_shift]
    shr     rdx, cl
    lea     rdi, [rax + rdx * 8]
    call    vram_rd64
    test    al, 1
    jz      .f23
    mov     rdx, rax
    shr     rdx, 1
    and     edx, 3
    jnz     .f22
    shr     rax, 8
    and     eax, 0x1ffffff
    shl     rax, 12
    mov     ecx, [rel big_shift]
    mov     edx, 1
    shl     rdx, cl
    dec     rdx
    and     rdx, r8
    add     rax, rdx
.ok:
    clc
    jmp     .out
.f20:
    mov     eax, 20
    jmp     .fail
.f21:
    mov     eax, 21
    jmp     .fail
.f22:
    mov     eax, 22
    jmp     .fail
.f23:
    mov     eax, 23
.fail:
    stc
.out:
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret
.pde:                                           ; rbx = table, ecx = index, esi = step -> rbx = next table
    lea     rdi, [rbx + rcx * 8]
    call    vram_rd64
    test    al, 1
    jnz     .pdebad
    mov     rdx, rax
    shr     rdx, 1
    and     edx, 3
    cmp     edx, 1
    jne     .pdebad
    shr     rax, 8
    and     eax, 0x1ffffff
    shl     rax, 12
    mov     rbx, rax
    clc
    ret
.pdebad:
    mov     eax, esi
    stc
    ret

; ============================================================================
; PCI configuration through ports 0xcf8/0xcfc
; ============================================================================
pci_rd16:                                       ; edi = bus << 8 | dev << 3 | fn, esi = offset -> eax
    push    rdx
    call    pci_sel
    mov     edx, esi
    and     edx, 2
    add     edx, 0xcfc
    in      ax, dx
    movzx   eax, ax
    pop     rdx
    ret

pci_rd8:
    push    rdx
    call    pci_sel
    mov     edx, esi
    and     edx, 3
    add     edx, 0xcfc
    in      al, dx
    movzx   eax, al
    pop     rdx
    ret

pci_wr16:                                       ; edi, esi, edx = value
    push    rax
    push    rcx
    push    rdx
    mov     ecx, edx
    call    pci_sel
    mov     edx, esi
    and     edx, 2
    add     edx, 0xcfc
    mov     eax, ecx
    out     dx, ax
    pop     rdx
    pop     rcx
    pop     rax
    ret

pci_sel:
    push    rax
    push    rdx
    mov     eax, edi
    shl     eax, 8
    mov     edx, esi
    and     edx, 0xfc
    or      eax, edx
    or      eax, 0x80000000
    mov     dx, 0xcf8
    out     dx, eax
    pop     rdx
    pop     rax
    ret

; ============================================================================
; the fault test and the exception handlers
; ============================================================================
fault_test:
    COLOR   C_WARN
    PS      "fault test: reading address 0x10000000000 (1 TiB), which no page maps; the handler should show it"
    NL
    mov     rax, 0xaaaaaaaaaaaaaaaa
    mov     rbx, 0xbbbbbbbbbbbbbbbb
    mov     rcx, 0xcccccccccccccccc
    mov     rdx, 0xdddddddddddddddd
    mov     rsi, 0x5151515151515151
    mov     rdi, 0xd1d1d1d1d1d1d1d1
    mov     rbp, 0xb0b0b0b0b0b0b0b0
    mov     r8, 0x0808080808080808
    mov     r10, 0x1010101010101010
    mov     r11, 0x1111111111111111
    mov     r12, 0x1212121212121212
    mov     r13, 0x1313131313131313
    mov     r14, 0x1414141414141414
    mov     r15, 0x1515151515151515
    mov     r9, 0x10000000000
    mov     rax, [r9]
    jmp     halt_forever

%assign v 0
%rep 256
isr_ %+ v:
%if v = 8 || (v >= 10 && v <= 14) || v = 17 || v = 21 || v = 29 || v = 30
%else
    push    0
%endif
    push    v
    jmp     isr_common
%assign v v + 1
%endrep

isr_table:
%assign v 0
%rep 256
    dd      isr_ %+ v
%assign v v + 1
%endrep

; the frame: r15 +0 .. rax +112, vector +120, error code +128, RIP +136, CS +144, RFLAGS +152, RSP +160, SS +168
isr_common:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    rbp
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rsp
    cld
    cmp     qword [rbp + 120], 2
    je      .nmi
    inc     dword [rel exc_depth]
    cmp     dword [rel exc_depth], 1
    jne     .nested
    mov     dword [rel scroll_by], 1
    lea     r15, [rel params]
    call    exc_dump
    jmp     halt_forever
.nested:
    PS      {10, "an exception inside the exception handler: halted", 10}
    jmp     halt_forever
.nmi:
    inc     dword [rel nmi_count]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rbp
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    add     rsp, 16
    iretq

exc_dump:
    COLOR   C_BAD
    NL
    PS      "EXCEPTION "
    PDEC    [rbp + 120]
    PS      " "
    mov     rax, [rbp + 120]
    cmp     rax, 22
    jae     .noname
    lea     rsi, [rel exc_names]
    lea     rsi, [rsi + rax * 4]
    mov     ecx, 4
.nm:
    lodsb
    call    put_char
    dec     ecx
    jnz     .nm
.noname:
    PS      " error code "
    PHEX    [rbp + 128], 16
    PS      ", "
    call    now
    sub     rax, [rel t_entry]
    call    pr_ms
    PS      " after entry"
    NL
    PS      "RIP "
    PHEX    [rbp + 136], 16
    PS      " = image + "
    mov     rax, [rbp + 136]
    lea     rdx, [rel image_base]
    sub     rax, rdx
    PHEX    rax, 6
    PS      "  CS "
    PHEX    [rbp + 144], 4
    PS      "  RFLAGS "
    PHEX    [rbp + 152], 8
    PS      "  RSP "
    PHEX    [rbp + 160], 16
    PS      "  SS "
    PHEX    [rbp + 168], 4
    NL
    PS      "CR0 "
    mov     rax, cr0
    PHEX    rax, 8
    PS      "  CR2 "
    mov     rax, cr2
    PHEX    rax, 16
    PS      "  CR3 "
    mov     rax, cr3
    PHEX    rax, 16
    PS      "  CR4 "
    mov     rax, cr4
    PHEX    rax, 8
    NL
    lea     rbx, [rel reg_names]
    xor     ecx, ecx
.reg:
    mov     rsi, rbx
    call    pr_str
    PS      " "
    movzx   eax, byte [rbx + 4]                 ; the register's place in the frame
    PHEX    [rbp + rax], 16
    add     rbx, 5
    inc     ecx
    test    ecx, 3
    jnz     .sp
    NL
    jmp     .nx
.sp:
    PS      "  "
.nx:
    cmp     ecx, 15
    jb      .reg
    NL
    PS      "halted: the program stops here; hold the power button to switch the rig off"
    NL
    lea     rsi, [rel s_fault]
    call    ser_str
    mov     al, 10
    call    ser_char
    mov     r9d, C_BAD
    call    big_line
    ret

; ============================================================================
; the console: the firmware framebuffer, 8x8 glyphs scaled, cells 8s x 10s, a shadow of the text for scrolling;
; every character also goes to COM1 (or, hosted, into the text buffer)
; ============================================================================
con_init:
    cmp     byte [rel g_hosted], 0
    jne     .off
    mov     rax, [r15 + PB_FB_BASE]
    test    rax, rax
    jz      .off
    cmp     dword [r15 + PB_FB_BPP], 32
    jne     .off
    cmp     dword [r15 + PB_FB_WIDTH], 320
    jb      .off
    cmp     dword [r15 + PB_FB_HEIGHT], 200
    jb      .off
    mov     eax, [r15 + PB_FB_WIDTH]
    shl     eax, 2
    cmp     [r15 + PB_FB_STRIDE], eax
    jb      .off
    mov     rax, [r15 + PB_FB_BASE]
    mov     [rel fb_base], rax
    mov     eax, [r15 + PB_FB_WIDTH]
    mov     [rel fb_w], eax
    mov     eax, [r15 + PB_FB_HEIGHT]
    mov     [rel fb_h], eax
    mov     eax, [r15 + PB_FB_STRIDE]
    mov     [rel fb_stride], eax
    mov     eax, [rel fb_w]                     ; scale = max(1, min(width / 960, height / 540))
    xor     edx, edx
    mov     ecx, 960
    div     ecx
    mov     r8d, eax
    mov     eax, [rel fb_h]
    xor     edx, edx
    mov     ecx, 540
    div     ecx
    cmp     eax, r8d
    cmova   eax, r8d
    test    eax, eax
    jnz     .s
    mov     eax, 1
.s:
    mov     [rel scale], eax
    lea     ecx, [rax * 4]
    mov     [rel org_x], ecx                    ; a margin of half a cell
    mov     [rel org_y], ecx
    lea     ecx, [rax * 8]
    mov     [rel cell_w], ecx
    imul    ecx, eax, 10
    mov     [rel cell_h], ecx
    mov     eax, [rel fb_w]
    sub     eax, [rel org_x]
    sub     eax, [rel org_x]
    xor     edx, edx
    div     dword [rel cell_w]
    mov     [rel cols], eax
    mov     ecx, eax
    mov     eax, [rel fb_h]
    sub     eax, [rel org_y]
    sub     eax, [rel org_y]
    xor     edx, edx
    div     dword [rel cell_h]
    mov     [rel rows], eax
    mov     eax, SHADOW                         ; rows * cols within the shadow
    xor     edx, edx
    div     ecx
    cmp     [rel rows], eax
    jbe     .rk
    mov     [rel rows], eax
.rk:
    call    make_palette
    call    fb_clear
    lea     rdi, [rel sh_chr]
    mov     ecx, SHADOW
    mov     al, ' '
    rep     stosb
    lea     rdi, [rel sh_attr]
    mov     ecx, SHADOW
    mov     al, C_TEXT
    rep     stosb
    mov     dword [rel cx_], 0
    mov     dword [rel cy_], 0
    mov     byte [rel con_on], 1
    ret
.off:
    mov     byte [rel con_on], 0
    ret

make_palette:
    push    rbx
    xor     ebx, ebx
.c:
    lea     rsi, [rel pal_rgb]
    mov     eax, [rsi + rbx * 4]
    xor     edx, edx
    movzx   ecx, byte [r15 + PB_FB_RPOS]
    mov     edi, eax
    shr     edi, 16
    and     edi, 0xff
    shl     edi, cl
    or      edx, edi
    movzx   ecx, byte [r15 + PB_FB_GPOS]
    mov     edi, eax
    shr     edi, 8
    and     edi, 0xff
    shl     edi, cl
    or      edx, edi
    movzx   ecx, byte [r15 + PB_FB_BPOS]
    mov     edi, eax
    and     edi, 0xff
    shl     edi, cl
    or      edx, edi
    lea     rsi, [rel pal_px]
    mov     [rsi + rbx * 4], edx
    inc     ebx
    cmp     ebx, 8
    jb      .c
    pop     rbx
    ret

fb_clear:
    push    rbx
    mov     rbx, [rel fb_base]
    xor     edx, edx
.y:
    mov     rdi, rbx
    mov     ecx, [rel fb_w]
    mov     eax, [rel pal_px]
    rep     stosd
    mov     eax, [rel fb_stride]
    add     rbx, rax
    inc     edx
    cmp     edx, [rel fb_h]
    jb      .y
    pop     rbx
    ret

; put_char(al)
put_char:
    call    ser_char
    cmp     byte [rel con_on], 0
    je      .r
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    cmp     al, 10
    jne     .ch
    mov     dword [rel cx_], 0
    inc     dword [rel cy_]
    call    fixrow
    jmp     .done
.ch:
    mov     ecx, [rel cx_]
    cmp     ecx, [rel cols]
    jb      .in
    mov     dword [rel cx_], 0
    inc     dword [rel cy_]
    call    fixrow
.in:
    mov     ecx, [rel cx_]
    mov     edx, [rel cy_]
    mov     edi, edx
    imul    edi, [rel cols]
    add     edi, ecx                            ; the cell
    lea     rsi, [rel sh_chr]
    mov     [rsi + rdi], al
    lea     rsi, [rel sh_attr]
    mov     al, [rel cur_color]
    mov     [rsi + rdi], al
    call    draw_cell
    inc     dword [rel cx_]
.done:
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
.r:
    ret

fixrow:                                         ; scroll when the cursor has left the screen
    push    rdx
    mov     edx, [rel cy_]
    cmp     edx, [rel rows]
    jb      .fr
    call    scroll
.fr:
    pop     rdx
    ret

; scroll the text up one row and draw it all again
scroll:                                         ; by scroll_by rows (1 unless the reply's program is writing: half a
    push    rax                                 ; screen at a time then, one redraw for many lines)
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    mov     r8d, [rel scroll_by]
    test    r8d, r8d
    jz      .one
    cmp     r8d, [rel rows]
    jb      .nok
.one:
    mov     r8d, 1
.nok:
    mov     ecx, [rel rows]
    sub     ecx, r8d
    imul    ecx, [rel cols]                     ; cells kept
    mov     eax, r8d
    imul    eax, [rel cols]                     ; cells dropped
    lea     rdi, [rel sh_chr]
    lea     rsi, [rdi + rax]
    push    rcx
    rep     movsb
    pop     rcx
    lea     rdi, [rel sh_attr]
    lea     rsi, [rdi + rax]
    push    rcx
    rep     movsb
    pop     rcx
    lea     rdi, [rel sh_chr]
    add     rdi, rcx
    push    rcx
    push    rax
    mov     ecx, eax
    mov     al, ' '
    rep     stosb
    pop     rax
    pop     rcx
    lea     rdi, [rel sh_attr]
    add     rdi, rcx
    mov     ecx, eax
    mov     al, C_TEXT
    rep     stosb
    mov     eax, [rel rows]
    sub     eax, r8d
    mov     [rel cy_], eax
    xor     edx, edx
.y:
    xor     ecx, ecx
.x:
    call    draw_cell
    inc     ecx
    cmp     ecx, [rel cols]
    jb      .x
    inc     edx
    cmp     edx, [rel rows]
    jb      .y
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; draw_cell(ecx = column, edx = row) from the shadow
draw_cell:
    push    rax
    push    rbx
    push    rcx
    push    rsi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    mov     eax, edx
    imul    eax, [rel cols]
    add     eax, ecx
    lea     rsi, [rel sh_chr]
    movzx   r8d, byte [rsi + rax]
    lea     rsi, [rel sh_attr]
    movzx   r9d, byte [rsi + rax]
    mov     eax, ecx
    imul    eax, [rel cell_w]
    add     eax, [rel org_x]
    mov     r10d, eax
    mov     eax, edx
    imul    eax, [rel cell_h]
    add     eax, [rel org_y]
    mov     r11d, eax
    call    glyph_ptr
    lea     rax, [rel pal_px]
    mov     r12d, [rax + r9 * 4]
    mov     r13d, [rax]
    mov     ecx, [rel scale]
    lea     ebx, [rcx + rcx]                    ; 2s blank rows under the glyph
    call    blit_glyph
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rsi
    pop     rcx
    pop     rbx
    pop     rax
    ret

glyph_ptr:                                      ; r8d = character -> rsi = its 8 bytes
    mov     eax, r8d
    cmp     eax, 0x20
    jb      .q
    cmp     eax, 0x7e
    jbe     .k
.q:
    mov     eax, '?'
.k:
    sub     eax, 0x20
    lea     rsi, [rel font8x8]
    lea     rsi, [rsi + rax * 8]
    ret

; blit_glyph: rsi = glyph, r10d = x, r11d = y, ecx = scale, r12d = foreground, r13d = background, ebx = blank rows
blit_glyph:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rdi
    push    r8
    push    r9
    push    r14
    mov     eax, r11d
    mov     edx, [rel fb_stride]
    imul    rax, rdx
    mov     rdi, [rel fb_base]
    add     rdi, rax
    mov     eax, r10d
    lea     rdi, [rdi + rax * 4]
    xor     r8d, r8d
.row:
    movzx   r9d, byte [rsi + r8]
    mov     edx, ecx
.rep:
    push    rdi
    xor     r14d, r14d
.bit:
    bt      r9d, r14d
    mov     eax, r13d
    cmovc   eax, r12d
    push    rcx
    rep     stosd
    pop     rcx
    inc     r14d
    cmp     r14d, 8
    jb      .bit
    pop     rdi
    mov     eax, [rel fb_stride]
    add     rdi, rax
    dec     edx
    jnz     .rep
    inc     r8d
    cmp     r8d, 8
    jb      .row
.blank:
    test    ebx, ebx
    jz      .r
    push    rdi
    push    rcx
    shl     ecx, 3
    mov     eax, r13d
    rep     stosd
    pop     rcx
    pop     rdi
    mov     eax, [rel fb_stride]
    add     rdi, rax
    dec     ebx
    jmp     .blank
.r:
    pop     r14
    pop     r9
    pop     r8
    pop     rdi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; big_line: rsi = text, r9d = colour; drawn under the last line of text, scaled so it is large
big_line:
    cmp     byte [rel con_on], 0
    je      .r
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    r8
    push    r10
    push    r11
    push    r12
    push    r13
    mov     eax, [rel scale]
    imul    eax, eax, 6                         ; 48 px a letter at scale 1, 96 at scale 2
    mov     [rel big_s], eax
    shl     eax, 3
    mov     ebx, eax                            ; its height in pixels
.fit:                                           ; the cursor's row is the first free one
    mov     eax, [rel cy_]
    imul    eax, [rel cell_h]
    add     eax, [rel org_y]
    add     eax, ebx
    cmp     eax, [rel fb_h]
    jbe     .ok
    cmp     dword [rel cy_], 0
    je      .ok
    mov     eax, [rel cy_]
    push    rax
    call    scroll
    pop     rax
    dec     eax
    mov     [rel cy_], eax
    jmp     .fit
.ok:
    mov     eax, [rel cy_]
    imul    eax, [rel cell_h]
    add     eax, [rel org_y]
    mov     r11d, eax
    mov     r10d, [rel cell_w]
    add     r10d, [rel org_x]
    lea     rax, [rel pal_px]
    mov     r12d, [rax + r9 * 4]
    mov     r13d, [rax]
.ch:
    lodsb
    test    al, al
    jz      .done
    movzx   r8d, al
    push    rsi
    call    glyph_ptr
    mov     ecx, [rel big_s]
    xor     ebx, ebx
    call    blit_glyph
    pop     rsi
    mov     eax, [rel big_s]
    shl     eax, 3
    add     r10d, eax
    mov     eax, r10d
    add     eax, [rel big_s]
    cmp     eax, [rel fb_w]
    jb      .ch
.done:
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r8
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
.r:
    ret

; ---- text out
pr_str:                                         ; rsi = zero-terminated text
    push    rax
    push    rsi
.l:
    lodsb
    test    al, al
    jz      .d
    call    put_char
    jmp     .l
.d:
    pop     rsi
    pop     rax
    ret

pr_nl:
    push    rax
    mov     al, 10
    call    put_char
    pop     rax
    ret

pr_hex:                                         ; rax = value, ecx = digits
    push    rax
    push    rcx
    push    rdx
    mov     rdx, rax
.l:
    dec     ecx
    js      .d
    mov     rax, rdx
    push    rcx
    shl     ecx, 2
    shr     rax, cl
    pop     rcx
    and     eax, 0xf
    cmp     al, 10
    jb      .dig
    add     al, 'a' - 10 - '0'
.dig:
    add     al, '0'
    call    put_char
    jmp     .l
.d:
    pop     rdx
    pop     rcx
    pop     rax
    ret

pr_dec:                                         ; rax = value
    push    rax
    push    rcx
    push    rdx
    push    rsi
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     byte [rsi], 0
    mov     ecx, 10
.l:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    call    pr_str
    add     rsp, 32
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

pr_bdf:                                         ; eax = bus << 8 | dev << 3 | fn: "bb:dd.f"
    push    rax
    push    rcx
    push    rdx
    mov     edx, eax
    shr     eax, 8
    and     eax, 0xff
    mov     ecx, 2
    call    pr_hex
    push    rax
    mov     al, ':'
    call    put_char
    pop     rax
    mov     eax, edx
    shr     eax, 3
    and     eax, 0x1f
    call    pr_hex
    push    rax
    mov     al, '.'
    call    put_char
    pop     rax
    mov     eax, edx
    and     eax, 7
    mov     ecx, 1
    call    pr_hex
    pop     rdx
    pop     rcx
    pop     rax
    ret

pr_ms:                                          ; rax = TSC ticks: "12.345 ms"
    push    rax
    push    rcx
    push    rdx
    mov     ecx, 1000000
    mul     rcx
    div     qword [rel g_tsc_hz]                ; microseconds
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    call    pr_dec
    push    rax
    mov     al, '.'
    call    put_char
    pop     rax
    mov     eax, edx
    mov     ecx, 100
    xor     edx, edx
    div     ecx
    add     al, '0'
    call    put_char
    mov     eax, edx
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    add     al, '0'
    call    put_char
    mov     al, dl
    add     al, '0'
    call    put_char
    pop     rdx
    pop     rcx
    pop     rax
    PS      " ms"
    ret

ser_str:                                        ; rsi -> COM1 (or the hosted buffer) only
    push    rax
    push    rsi
.l:
    lodsb
    test    al, al
    jz      .d
    call    ser_char
    jmp     .l
.d:
    pop     rsi
    pop     rax
    ret

serial_init:
    cmp     byte [rel g_hosted], 0
    jne     .r
    push    rax
    push    rdx
    mov     dx, COM1 + 1
    xor     al, al
    out     dx, al                              ; no interrupts
    mov     dx, COM1 + 3
    mov     al, 0x80
    out     dx, al
    mov     dx, COM1
    mov     al, 1                               ; 115200 baud
    out     dx, al
    mov     dx, COM1 + 1
    xor     al, al
    out     dx, al
    mov     dx, COM1 + 3
    mov     al, 3                               ; 8N1
    out     dx, al
    mov     dx, COM1 + 2
    mov     al, 0xc7
    out     dx, al
    mov     dx, COM1 + 4
    mov     al, 3
    out     dx, al
    pop     rdx
    pop     rax
.r:
    ret

ser_char:                                       ; al
    cmp     byte [rel g_hosted], 0
    jne     .host
    push    rax
    push    rcx
    push    rdx
    cmp     al, 10
    jne     .one
    push    rax
    mov     al, 13
    call    .tx
    pop     rax
.one:
    call    .tx
    pop     rdx
    pop     rcx
    pop     rax
    ret
.tx:
    push    rax
    mov     ecx, 100000
    mov     dx, COM1 + 5
.w:
    in      al, dx
    test    al, 0x20
    jnz     .go
    pause
    dec     ecx
    jnz     .w
.go:
    pop     rax
    mov     dx, COM1
    out     dx, al
    ret
.host:
    cmp     byte [rel host_live], 0
    je      .hbuf
    jmp     host_line_char                      ; the hosted reply: each line to the loader as it is written
.hbuf:
    push    rdx
    push    rdi
    mov     edx, [rel hosted_len]
    cmp     edx, HTEXT_SIZE - 1
    jae     .full
    lea     rdi, [rel hosted_text]
    mov     [rdi + rdx], al
    inc     edx
    mov     [rel hosted_len], edx
.full:
    pop     rdi
    pop     rdx
    ret

; ---- time
now:                                            ; -> rax = TSC
    push    rdx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    pop     rdx
    ret

delay_ms:                                       ; ecx = milliseconds
    push    rax
    push    rdx
    push    rsi
    push    rdi
    call    now
    mov     rsi, rax
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     edi, 1000
    div     rdi
    mov     edi, ecx
    imul    rdi, rax
.w:
    call    now
    sub     rax, rsi
    cmp     rax, rdi
    jb      .w
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rax
    ret

; beeps: PASS two short, FAIL one long (the PC speaker, PIT channel 2), in case the screen stays dark
beep_verdict:
    cmp     byte [rel g_hosted], 0
    jne     .r
    mov     eax, [rel verdict]
    cmp     eax, 2
    je      .r
    test    eax, eax
    jnz     .fail
    mov     edx, 1356                           ; 880 Hz
    mov     ecx, 150
    call    beep
    mov     ecx, 150
    call    delay_ms
    mov     ecx, 150
    call    beep
    ret
.fail:
    mov     edx, 5423                           ; 220 Hz
    mov     ecx, 900
    call    beep
.r:
    ret

beep:                                           ; edx = PIT divisor, ecx = milliseconds
    push    rax
    push    rdx
    mov     al, 0xb6
    out     0x43, al
    mov     eax, edx
    out     0x42, al
    mov     al, ah
    out     0x42, al
    in      al, 0x61
    or      al, 3
    out     0x61, al
    call    delay_ms
    in      al, 0x61
    and     al, 0xfc
    out     0x61, al
    pop     rdx
    pop     rax
    ret

; ============================================================================
; constant data
%include "own_layer.asm"
%include "own_disk.asm"                         ; LA91: the n-gram table read from the SSD
%include "own_kbd.asm"                         ; the keyboard after the switch (LA93): stdin of the layer's program
%include "own_net.asm"                         ; the network after the switch (LA103): an address, ping, a TCP console
%include "own_chat.asm"                        ; the chat program's calls after the switch (LA100): its console, Ctrl-C

; ============================================================================
s_pass:     db "PASS", 0
s_fail:     db "FAIL", 0
s_nocard:   db "NO CARD", 0
s_fault:    db "FAULT", 0
exc_names:  db "#DE #DB NMI #BP #OF #BR #UD #NM #DF CSO #TS #NP #SS #GP #PF ?15 #MF #AC #MC #XM #VE #CP "
reg_names:  db "RAX", 0, 112, "RBX", 0, 104, "RCX", 0, 96, "RDX", 0, 88, "RSI", 0, 80, "RDI", 0, 72
            db "RBP", 0, 64, "R8 ", 0, 56, "R9 ", 0, 48, "R10", 0, 40, "R11", 0, 32, "R12", 0, 24
            db "R13", 0, 16, "R14", 0, 8, "R15", 0, 0
align 4
pal_rgb:    dd 0x101018, 0xd8d8d8, 0x40e050, 0xff5050, 0xffd040, 0x60c0ff, 0x909090, 0xffffff
font8x8:
%include "font8x8.inc"
file_end:

; ============================================================================
; state (zeroed: kexec_load fills the image's memory size past the file with zeros)
; ============================================================================
section .bss align=4096
alignb 4096
pml4:           resb 4096
pdpt:           resb 4096
pd0:            resb 4096 * 8
pd_fb:          resb 4096
idt:            resb 4096
flush_pages:    resb 4096 * OWN_MAXCARD
stack:          resb 65536
stack_top:
ist1:           resb 16384
ist1_top:
ist2:           resb 16384
ist2_top:
sh_chr:         resb SHADOW
sh_attr:        resb SHADOW
hosted_text:    resb HTEXT_SIZE
alignb 16
gdt:            resq 6
gdtr:           resb 16
idtr:           resb 16
tss:            resb 128
t_entry:        resq 1
g_tsc_hz:       resq 1
fb_base:        resq 1
pdb:            resq 1
buf_pa:         resq 1
userd:          resq 1
hosted_len:     resd 1
fb_w:           resd 1
fb_h:           resd 1
fb_stride:      resd 1
scale:          resd 1
cell_w:         resd 1
cell_h:         resd 1
org_x:          resd 1
org_y:          resd 1
cols:           resd 1
rows:           resd 1
cx_:            resd 1
cy_:            resd 1
big_s:          resd 1
pal_px:         resd 8
cur_win:        resd 1
saved_win:      resd 1
bad_reads:      resd 1
big_shift:      resd 1
ch_id:          resd 1
slot:           resd 1
ring_n:         resd 1
n_cards:        resd 1
n_ok:           resd 1
verdict:        resd 1
nmi_count:      resd 1
exc_depth:      resd 1
disp_cmd0:      resw 1
disp_cmd1:      resw 1
g_hosted:       resb 1
con_on:         resb 1
cur_color:      resb 1
disp_done:      resb 1
win_saved:      resb 1
pdfb_used:      resb 1
; the reply mode (own_layer.asm)
alignb 16
blob:           resq 1
va_next:        resq 1
prog_rsp:       resq 1
sc_rsp:         resq 1
t_prog:         resq 1
t_ran:          resq 1
temp_last:      resq 1
temp_period:    resq 1
cap_len:        resq 1
pool_cur:       resq 1
pool_used:      resq 1
bytes_written:  resq 1
n_calls:        resq 1
n_pages:        resq 1
n_tables:       resq 1
n_temp:         resq 1
pool_i:         resd 1
split_level:    resd 1
exit_code:      resd 1
n_unserved:     resd 1
n_missing:      resd 1
n_opened:       resd 1
n_written:      resd 1
n_absent:       resd 1
n_tok:          resd 1
line_len:       resd 1
temp_max:       resd OWN_MAXCARD
tok_ids:        resd 64
ml_ids:         resd 64
n_ml:           resd 1
n_agree:        resd 1
scroll_by:      resd 1
host_live:      resb 1
too_hot:        resb 1
preflight_stop: resb 1
alignb 16
npath:          resb 512
line_buf:       resb LINE_MAX + 16
fds:            resb MAXFD * FD_SIZE
fd_paths:       resb MAXFD * 256
alignb 16
sc_stack:       resb 65536
sc_stack_top:
cap_buf:        resb CAP_SIZE
    DISK_BSS                                    ; LA91 (own_disk.asm)
KBD_BSS                                         ; the keyboard's state and the USB controller's structures (LA93)
NET_BSS                                         ; the network's state, its rings and TCP's buffers (LA103)
CHAT_BSS                                        ; the chat's console and Ctrl-C (LA100)
alignb 4096
mem_end:
