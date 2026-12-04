; ============================================================================
; own_xhci.asm - the USB controller (xHCI) for own.bin's keyboard (QUEUES LA93; p106/docs/own_keyboard.md), included by
; own_kbd.asm (one flat image, every reference RIP-relative).
;
; After the kexec nothing drives the rig's USB: Linux's xHCI driver halted the controller at its shutdown and Linux's
; PCI shutdown cleared its bus mastering. This file takes the controller over and finds a keyboard, the first time
; the program reads its stdin (own_kbd.asm), never before and never hosted (under Linux the controller is Linux's):
;   1. the controller: the first PCI function of class 0c0330 (xHCI); power state D0, memory space and bus mastering
;      on (and on every bridge above it), legacy INTx off; the firmware's ownership handed over (USB Legacy Support
;      capability: the OS-owned semaphore, the BIOS-owned one waited for, its SMIs off); halted, reset, its own
;      device context array, scratchpad buffers, command ring and one event ring (interrupter 0, interrupts off: the
;      event ring is polled); run; the ports powered if the controller switches their power;
;   2. the USB 2 ports only (from the Supported Protocol capabilities; the USB 3 ports, where the rig's model sticks
;      sit, are never touched): a port with a device is reset, a slot enabled, the device addressed and its device and
;      configuration descriptors read; a hub (class 9) is configured, its ports powered and reset one by one, and the
;      devices on them handled the same way (low and full speed devices under a high speed hub through its TT);
;   3. the first interface of class 3 (HID), subclass 1 (boot), protocol 1 (keyboard) with an interrupt IN endpoint:
;      the endpoint configured (Configure Endpoint), the device's configuration set, the boot protocol and an infinite
;      idle rate asked for, and XH_KBD_OUT transfers of one report each queued; each report that comes back goes to
;      own_kbd.asm (kbd_report) and a new transfer is queued in its place.
; Any other device is left unconfigured: its descriptors read, then its slot disabled; no class request, no
; SET_CONFIGURATION and nothing else is ever sent to it (so a USB stick on a USB 2 port gets no mass-storage command).
;
; Every structure the controller reads or writes is in own.bin's own memory (KBD_BSS), below 4 GiB and mapped one to
; one, so its address is its physical address. Every wait has a timeout; a failure is said on the screen and the
; keyboard is then given up (read returns 0) or, once a keyboard ran, the controller is reset and the keyboard looked
; for again.
; ============================================================================

%define XH_MAXDEV       8                       ; device records (a hub or two, the keyboard, what was looked at)
%define XH_MAXSLOTS     16                      ; device slots enabled in the controller (CONFIG.MaxSlotsEn)
%define XH_CMD_N        64                      ; TRBs in the command ring (the last is the link back)
%define XH_EVT_N        256                     ; TRBs in the event ring (one segment)
%define XH_EP0_N        64                      ; TRBs in each device's control ring
%define XH_KBD_N        256                     ; TRBs in the keyboard's interrupt ring
%define XH_KBD_OUT      32                      ; reports asked for at once (keys typed while the program is busy wait
                                                ; in them)
%define XH_SPAD_MAX     64                      ; scratchpad pages own.bin has room for
%define XH_CTLBUF       1024                    ; the control transfers' data

; a ring the program fills (command ring, a control ring, the keyboard's ring): not seen by the controller
%define RG_BASE         0                       ; u64: its TRBs
%define RG_IDX          8                       ; u32: the next TRB to fill
%define RG_CYC          12                      ; u32: the producer's cycle bit
%define RG_N            16                      ; u32: TRBs in it, the last one the link back to the first
%define RG_SZ           24

; a device record
%define XD_USED         0                       ; u32: 1 in use
%define XD_SLOT         4                       ; u32: its slot ID (0: none yet)
%define XD_SPEED        8                       ; u32: the port speed ID: 1 full, 2 low, 3 high, 4 super
%define XD_PORT         12                      ; u32: the root port it is under (1-based)
%define XD_ROUTE        16                      ; u32: the route string (a hub port a tier)
%define XD_DEPTH        20                      ; u32: hubs above it
%define XD_TTSLOT       24                      ; u32: a low or full speed device under a high speed hub: the hub's slot,
%define XD_TTPORT       28                      ; u32:   and its port
%define XD_MPS0         32                      ; u32: the control endpoint's packet size
%define XD_HUB          36                      ; u32: 1: a hub (told to the controller)
%define XD_NPORTS       40                      ; u32: a hub's ports
%define XD_TTT          44                      ; u32: a high speed hub's TT think time
%define XD_CTX          48                      ; u64: its device context (the controller's)
%define XD_RING         56                      ; RG_SZ: its control ring
%define XD_VIDPID       80                      ; u32: vendor | product << 16
%define XD_CLASS        84                      ; u32: the device class
%define XD_SIZE         96

; ============================================================================
; PCI: the controller
; ============================================================================
; xpci_rd32(edi = bus << 8 | dev << 3 | fn, esi = offset) -> eax
xpci_rd32:
    push    rdx
    call    pci_sel
    mov     dx, 0xcfc
    in      eax, dx
    pop     rdx
    ret

; xpci_wr32(edi, esi, edx = value)
xpci_wr32:
    push    rax
    push    rdx
    mov     eax, edx
    call    pci_sel
    mov     dx, 0xcfc
    out     dx, eax
    pop     rdx
    pop     rax
    ret

; xh_find_pci() -> eax = the first xHCI controller (class 0c0330) as bus << 8 | dev << 3 | fn, or -1; the bridges
; seen on the way are kept (xh_br: bdf, secondary bus | subordinate bus << 8)
xh_find_pci:
    push    rbx
    push    r12
    mov     dword [rel xh_nbr], 0
    xor     ebx, ebx
.l:
    mov     edi, ebx
    xor     esi, esi
    call    xpci_rd32
    cmp     ax, 0xffff
    je      .absent
    mov     esi, 0x08
    call    xpci_rd32
    shr     eax, 8
    cmp     eax, 0x0c0330
    je      .found
    mov     esi, 0x0c
    call    xpci_rd32
    mov     r12d, eax                           ; the header type in bits 23:16
    shr     eax, 16
    and     eax, 0x7f
    cmp     eax, 1
    jne     .mf
    mov     esi, 0x18                           ; a bridge: its bus numbers
    call    xpci_rd32
    mov     ecx, [rel xh_nbr]
    cmp     ecx, 16
    jae     .mf
    lea     rdx, [rel xh_br]
    mov     [rdx + rcx * 8], ebx
    shr     eax, 8
    and     eax, 0xffff
    mov     [rdx + rcx * 8 + 4], eax
    inc     dword [rel xh_nbr]
.mf:
    test    ebx, 7
    jnz     .next
    test    r12d, 0x800000                      ; function 0 of a single-function device: skip 1..7
    jnz     .next
    or      ebx, 7
    jmp     .next
.absent:
    test    ebx, 7
    jnz     .next
    or      ebx, 7
.next:
    inc     ebx
    cmp     ebx, 0x10000
    jb      .l
    mov     eax, -1
    jmp     .r
.found:
    mov     eax, ebx
.r:
    pop     r12
    pop     rbx
    ret

; xh_pci_on(edi = bdf): memory space, bus mastering, INTx off (Linux's shutdown cleared bus mastering for the kexec)
; -> eax = the command word before | after << 16
xh_pci_on:
    push    rbx
    push    rdx
    push    rsi
    mov     esi, 4
    call    pci_rd16
    mov     ebx, eax
    mov     edx, eax
    or      edx, (1 << 1) | (1 << 2) | (1 << 10)
    call    pci_wr16
    call    pci_rd16
    shl     eax, 16
    or      eax, ebx
    pop     rsi
    pop     rdx
    pop     rbx
    ret

; ============================================================================
; xh_init() -> eax = 1: the controller is ours and runs, its rings set up; 0: not (said)
; ============================================================================
xh_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    call    now
    mov     [rel xh_t0], rax
    COLOR   C_HEAD
    PS      "keyboard (QUEUES LA93): the USB controller"
    NL
    COLOR   C_TEXT
    call    xh_find_pci
    cmp     eax, -1
    jne     .pci
    COLOR   C_BAD
    PS      "  no xHCI controller (PCI class 0c0330) on any bus"
    jmp     .fail
.pci:
    mov     [rel xh_bdf], eax
    mov     ebx, eax
    PS      "  xHCI "
    call    pr_bdf
    mov     edi, ebx
    xor     esi, esi
    call    xpci_rd32
    PS      " "
    PHEXD   eax, 4
    PS      ":"
    shr     eax, 16
    PHEXD   eax, 4
    ; the bridges above it (a controller on bus 0 has none)
    mov     r12d, ebx
    shr     r12d, 8                             ; its bus
    xor     r13d, r13d
.br:
    cmp     r13d, [rel xh_nbr]
    jae     .br_done
    lea     rdx, [rel xh_br]
    mov     eax, [rdx + r13 * 8 + 4]
    movzx   ecx, al                             ; secondary
    movzx   eax, ah                             ; subordinate
    cmp     r12d, ecx
    jb      .br_n
    cmp     r12d, eax
    ja      .br_n
    mov     edi, [rdx + r13 * 8]
    call    xh_pci_on
    PS      "; bridge "
    mov     eax, edi
    call    pr_bdf
.br_n:
    inc     r13d
    jmp     .br
.br_done:
    ; the power state: D0
    mov     edi, ebx
    mov     esi, 6
    call    pci_rd16
    test    eax, 0x10
    jz      .pm_done
    mov     esi, 0x34
    call    pci_rd8
    mov     r12d, eax
    mov     r13d, 48
.cap:
    and     r12d, 0xfc
    jz      .pm_done
    dec     r13d
    jz      .pm_done
    mov     esi, r12d
    call    pci_rd8
    cmp     eax, 1
    je      .pm
    lea     esi, [r12 + 1]
    call    pci_rd8
    mov     r12d, eax
    jmp     .cap
.pm:
    lea     esi, [r12 + 4]
    call    pci_rd16
    PS      ", power D"
    mov     ecx, eax
    and     ecx, 3
    PDECD   ecx
    test    ecx, ecx
    jz      .pm_done
    mov     edx, eax
    and     edx, ~0x8003
    call    pci_wr16                            ; D0
    mov     ecx, 10
    call    delay_ms
    call    pci_rd16
    and     eax, 3
    PS      ">D"
    PDECD   eax
.pm_done:
    mov     edi, ebx
    call    xh_pci_on
    PS      ", PCI command "
    movzx   ecx, ax
    PHEXD   ecx, 4
    PS      ">"
    shr     eax, 16
    PHEXD   eax, 4
    ; the registers (BAR0, 64 bits)
    mov     edi, ebx
    mov     esi, 0x10
    call    xpci_rd32
    mov     r12d, eax
    xor     r13d, r13d
    and     eax, 6
    cmp     eax, 4
    jne     .bar32
    mov     esi, 0x14
    call    xpci_rd32
    mov     r13d, eax
.bar32:
    shl     r13, 32
    and     r12d, ~0xf
    or      r12, r13
%ifdef XH_TEST_BAR
    ; the QEMU bench's "high" run only: the registers moved above 4 GiB, where rig 2's firmware puts them
    mov     edi, ebx
    mov     esi, 4
    call    pci_rd16
    push    rax
    mov     edx, eax
    and     edx, ~2                             ; memory space off while the BAR changes
    call    pci_wr16
    mov     esi, 0x10
    mov     edx, XH_TEST_BAR & 0xfffffff0
    call    xpci_wr32
    mov     esi, 0x14
    mov     edx, XH_TEST_BAR >> 32
    call    xpci_wr32
    pop     rdx
    mov     esi, 4
    call    pci_wr16
    PS      ", registers moved from "
    PHEX    r12, 10
    mov     r12, XH_TEST_BAR
%endif
    PS      ", registers at "
    PHEX    r12, 10
    NL
    test    r12, r12
    jz      .nobar
    mov     rax, 0x100000000                    ; above 4 GiB: not in the map below 4 GiB, so mapped here (uncached)
    cmp     r12, rax
    jb      .mapped
    cmp     byte [rel g_hosted], 0
    jne     .nobar
    mov     rdi, r12
    mov     rsi, r12
    mov     edx, 0x10000
    mov     ecx, ATTR_UC
    call    pt_map
    test    rax, rax
    jnz     .nobar
.mapped:
    mov     [rel xh_mmio], r12
    ; the capability registers
    mov     eax, [r12]
    cmp     eax, 0xffffffff
    je      .dead
    movzx   ecx, al
    lea     rax, [r12 + rcx]
    mov     [rel xh_op], rax
    mov     eax, [r12 + 0x14]
    and     eax, ~3
    lea     rax, [r12 + rax]
    mov     [rel xh_db], rax
    mov     eax, [r12 + 0x18]
    and     eax, ~0x1f
    lea     rax, [r12 + rax + 0x20]             ; interrupter 0
    mov     [rel xh_ir], rax
    mov     eax, [r12 + 4]
    mov     [rel xh_hcs1], eax
    mov     eax, [r12 + 8]
    mov     [rel xh_hcs2], eax
    mov     eax, [r12 + 0x10]
    mov     [rel xh_hcc1], eax
    mov     dword [rel xh_csz], 32
    test    eax, 4
    jz      .c32
    mov     dword [rel xh_csz], 64
.c32:
    mov     eax, [rel xh_hcs1]
    shr     eax, 24
    mov     [rel xh_nports], eax
    mov     eax, [rel xh_hcs2]                  ; scratchpad pages: Hi (25:21) << 5 | Lo (31:27)
    mov     ecx, eax
    shr     eax, 21
    and     eax, 0x1f
    shl     eax, 5
    shr     ecx, 27
    or      eax, ecx
    mov     [rel xh_nspad], eax
    PS      "  version "
    mov     eax, [r12]                          ; HCIVERSION: the upper half of the first dword (as Linux reads it)
    shr     eax, 16
    PHEXD   eax, 4
    PS      ", "
    movzx   eax, byte [rel xh_hcs1]
    PDECD   eax
    PS      " slots, "
    PDECD   [rel xh_nports]
    PS      " ports, contexts of "
    PDECD   [rel xh_csz]
    PS      " bytes, "
    PDECD   [rel xh_nspad]
    PS      " scratchpad pages, 64-bit addresses "
    mov     eax, [rel xh_hcc1]
    and     eax, 1
    PDECD   eax
    PS      ", port power switched "
    mov     eax, [rel xh_hcc1]
    shr     eax, 3
    and     eax, 1
    PDECD   eax
    NL
    ; the extended capabilities: legacy support (the firmware's handover), the supported protocols (which ports are
    ; USB 2)
    mov     dword [rel xh_p2_first], 1
    mov     eax, [rel xh_nports]
    mov     [rel xh_p2_n], eax
    mov     byte [rel xh_p2_seen], 0
    mov     eax, [rel xh_hcc1]
    shr     eax, 16
    shl     eax, 2
    jz      .xecp_done
    lea     r13, [r12 + rax]
    mov     r14d, 64
.xecp:
    mov     eax, [r13]
    movzx   ecx, al
    cmp     ecx, 1
    jne     .x2
    call    xh_legacy
    jmp     .xn
.x2:
    cmp     ecx, 2
    jne     .xn
    call    xh_protocol
.xn:
    mov     eax, [r13]
    shr     eax, 8
    and     eax, 0xff
    jz      .xecp_done
    lea     r13, [r13 + rax * 4]
    dec     r14d
    jnz     .xecp
.xecp_done:
    ; halted, then reset
    mov     r13, [rel xh_op]
    mov     eax, [r13 + 4]
    PS      "  USBCMD "
    PHEXD   [r13], 8
    PS      " USBSTS "
    PHEXD   eax, 8
    test    eax, 1
    jnz     .halted
    and     dword [r13], ~1
    mov     ecx, 100
    call    xh_deadline
    mov     r14, rax
.hw:
    test    dword [r13 + 4], 1
    jnz     .halted
    call    now
    cmp     rax, r14
    jb      .hw
    COLOR   C_BAD
    PS      ": it does not halt"
    jmp     .fail
.halted:
    or      dword [r13], 2                      ; HCRST
    mov     ecx, 2                              ; Intel's controllers: no register access for 1 ms after it
    call    delay_ms
    mov     ecx, 1000
    call    xh_deadline
    mov     r14, rax
.rw:
    mov     eax, [r13]
    test    eax, 2
    jnz     .rw_n
    test    dword [r13 + 4], 1 << 11            ; CNR
    jz      .reset
.rw_n:
    call    now
    cmp     rax, r14
    jb      .rw
    COLOR   C_BAD
    PS      ": the reset does not end"
    jmp     .fail
.reset:
    PS      "; halted and reset"
    ; the structures
    mov     eax, [rel xh_hcs1]
    and     eax, 0xff
    cmp     eax, XH_MAXSLOTS
    jbe     .ms
    mov     eax, XH_MAXSLOTS
.ms:
    mov     [rel xh_maxslots], eax
    mov     ecx, [r13 + 0x38]
    and     ecx, ~0xff
    or      ecx, eax
    mov     [r13 + 0x38], ecx
    lea     rdi, [rel xh_dcbaa]
    mov     ecx, 4096 / 8
    xor     eax, eax
    rep     stosq
    mov     ecx, [rel xh_nspad]
    test    ecx, ecx
    jz      .spad_done
    test    dword [r13 + 8], 1                  ; PAGESIZE: 4 KiB pages
    jz      .spad_big
    lea     r14, [rel xh_spad]                  ; the pages: own.bin's own, or the layer's RAM when more are asked for
    lea     r8, [rel xh_spadarr]
    cmp     ecx, XH_SPAD_MAX
    jbe     .sp_own
    test    dword [rel xh_hcc1], 1              ; the layer's RAM may be above 4 GiB: 64-bit addresses needed
    jz      .spad_big
    push    rcx
    shl     ecx, 12
    call    pool_alloc                          ; zeroed, page-aligned
    pop     rcx
    test    rax, rax
    jz      .spad_big
    mov     r14, rax
    push    rcx
    shl     ecx, 3
    call    pool_alloc
    pop     rcx
    test    rax, rax
    jz      .spad_big
    mov     r8, rax
    jmp     .sp_fill
.sp_own:
    mov     rdi, r14
    push    rcx
    shl     ecx, 9                              ; pages * 4096 / 8
    xor     eax, eax
    rep     stosq
    pop     rcx
.sp_fill:
    mov     rdi, r8
    mov     rax, r14
.sp:
    mov     [rdi], rax
    add     rdi, 8
    add     rax, 4096
    dec     ecx
    jnz     .sp
    mov     [rel xh_dcbaa], r8
    jmp     .spad_done
.spad_big:
    COLOR   C_BAD
    NL
    PS      "  the controller wants "
    PDECD   [rel xh_nspad]
    PS      " scratchpad pages (own.bin has room for "
    PDECD   XH_SPAD_MAX
    PS      " of 4 KiB, more from the program's RAM with 64-bit addresses; PAGESIZE "
    PHEXD   [r13 + 8], 4
    PS      ")"
    jmp     .fail
.spad_done:
    lea     rax, [rel xh_dcbaa]
    mov     [r13 + 0x30], eax
    shr     rax, 32
    mov     [r13 + 0x34], eax
    lea     r8, [rel xh_cmdring]
    lea     rdi, [rel xh_cmdtrb]
    mov     esi, XH_CMD_N
    call    ring_init
    lea     rax, [rel xh_cmdtrb]
    or      rax, 1                              ; RCS
    mov     [r13 + 0x18], eax
    shr     rax, 32
    mov     [r13 + 0x1c], eax
    ; the event ring: one segment, interrupter 0 with its interrupt off
    lea     rdi, [rel xh_evt]
    mov     ecx, XH_EVT_N * 2
    xor     eax, eax
    rep     stosq
    lea     rdi, [rel xh_erst]
    lea     rax, [rel xh_evt]
    mov     [rdi], rax
    mov     dword [rdi + 8], XH_EVT_N
    mov     dword [rdi + 12], 0
    mov     dword [rel xh_evt_idx], 0
    mov     dword [rel xh_evt_ccs], 1
    mov     r14, [rel xh_ir]
    mov     dword [r14], 1                      ; IMAN: IP cleared, IE off
    mov     dword [r14 + 4], 0                  ; IMOD
    mov     dword [r14 + 8], 1                  ; ERSTSZ
    lea     rax, [rel xh_evt]
    mov     [r14 + 0x18], eax                   ; ERDP
    shr     rax, 32
    mov     [r14 + 0x1c], eax
    lea     rax, [rel xh_erst]
    mov     [r14 + 0x10], eax                   ; ERSTBA last
    shr     rax, 32
    mov     [r14 + 0x14], eax
    mov     dword [r13 + 4], 0x41c              ; USBSTS: HSE, EINT, PCD, SRE cleared
    ; the device records
    lea     rdi, [rel xh_dev]
    mov     ecx, XH_MAXDEV * XD_SIZE / 8
    xor     eax, eax
    rep     stosq
    lea     rdi, [rel xh_pdone]
    mov     ecx, 256 / 8
    rep     stosq
    mov     dword [rel xh_kbd_on], 0
    mov     dword [rel xh_kbd_fail], 0
    ; run (interrupts off: INTE 0)
    mov     dword [r13], 1
    mov     ecx, 100
    call    xh_deadline
    mov     r14, rax
.run:
    test    dword [r13 + 4], 1
    jz      .running
    call    now
    cmp     rax, r14
    jb      .run
    COLOR   C_BAD
    PS      "; it does not run (USBSTS "
    PHEXD   [r13 + 4], 8
    PS      ")"
    jmp     .fail
.running:
    PS      "; running, "
    PDECD   [rel xh_maxslots]
    PS      " slots, rings at "
    lea     rax, [rel xh_dcbaa]
    PHEX    rax, 9
    ; the ports' power, where the controller switches it
    test    dword [rel xh_hcc1], 8
    jz      .pp_done
    xor     r14d, r14d
.pp:
    inc     r14d
    cmp     r14d, [rel xh_nports]
    ja      .pp_wait
    mov     ecx, r14d
    call    xh_portsc
    mov     eax, [rdx]
    test    eax, 1 << 9
    jnz     .pp
    and     eax, 0x4e00ffe9                     ; nothing written back that would change by itself
    or      eax, 1 << 9
    mov     [rdx], eax
    jmp     .pp
.pp_wait:
    mov     ecx, 20
    call    delay_ms
    PS      "; ports powered"
.pp_done:
    PS      " ("
    call    now
    sub     rax, [rel xh_t0]
    call    pr_ms
    PS      ")"
    NL
    mov     dword [rel xh_up], 1
    mov     eax, 1
    jmp     .out
.dead:
    COLOR   C_BAD
    PS      "  its registers read all ones: the controller does not answer"
    jmp     .fail
.nobar:
    COLOR   C_BAD
    PS      "  no register address it can be reached at"
.fail:
    NL
    COLOR   C_TEXT
    mov     dword [rel xh_up], 0
    xor     eax, eax
.out:
    COLOR   C_TEXT
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; xh_legacy(r13 = the USB Legacy Support capability): the firmware's ownership handed over, its SMIs off
xh_legacy:
    push    r14
    mov     eax, [r13]
    PS      "  legacy support "
    PHEXD   eax, 8
    or      eax, 1 << 24                        ; OS owned
    mov     [r13], eax
    mov     ecx, 1000
    call    xh_deadline
    mov     r14, rax
.w:
    test    dword [r13], 1 << 16                ; BIOS owned
    jz      .owned
    call    now
    cmp     rax, r14
    jb      .w
    PS      " (the firmware did not let go in 1 s: taken)"
    and     dword [r13], ~(1 << 16)
.owned:
    mov     eax, [r13 + 4]
    and     eax, 0x000e1fee                     ; every SMI enable off (Linux's mask),
    or      eax, 0xe0000000                     ; its events cleared
    mov     [r13 + 4], eax
    PS      " > "
    PHEXD   [r13], 8
    PS      ", SMI control "
    PHEXD   [r13 + 4], 8
    NL
    pop     r14
    ret

; xh_protocol(r13 = a Supported Protocol capability): the USB 2 ports' range kept, both said
xh_protocol:
    mov     eax, [r13]
    shr     eax, 24                             ; the major revision
    mov     ecx, [r13 + 8]
    movzx   edx, cl                             ; the first port
    shr     ecx, 8
    and     ecx, 0xff                           ; how many
    PS      "  USB "
    PDECD   eax
    PS      " ports "
    PDECD   edx
    PS      ".."
    push    rdx
    lea     edx, [rdx + rcx - 1]
    PDECD   edx
    pop     rdx
    NL
    cmp     eax, 2
    jne     .r
    cmp     byte [rel xh_p2_seen], 0
    jne     .r
    mov     byte [rel xh_p2_seen], 1
    mov     [rel xh_p2_first], edx
    mov     [rel xh_p2_n], ecx
.r:
    ret

; xh_portsc(ecx = port, 1-based) -> rdx = its PORTSC register's address
xh_portsc:
    mov     rdx, rcx
    dec     rdx
    shl     rdx, 4
    add     rdx, [rel xh_op]
    add     rdx, 0x400
    ret

; xh_deadline(ecx = milliseconds) -> rax = the TSC then
xh_deadline:
    push    rdx
    push    rcx
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    push    rdi
    mov     edi, 1000
    div     rdi
    pop     rdi
    pop     rcx
    push    rcx
    mov     ecx, ecx
    imul    rax, rcx
    mov     rcx, rax
    call    now
    add     rax, rcx
    pop     rcx
    pop     rdx
    ret

; ============================================================================
; rings and events
; ============================================================================
; ring_init(r8 = ring, rdi = its TRBs, esi = how many): zeroed, the last one a link back to the first
ring_init:
    push    rax
    push    rcx
    push    rdi
    mov     [r8 + RG_BASE], rdi
    mov     dword [r8 + RG_IDX], 0
    mov     dword [r8 + RG_CYC], 1
    mov     [r8 + RG_N], esi
    mov     ecx, esi
    shl     ecx, 1
    xor     eax, eax
    rep     stosq
    pop     rdi
    mov     eax, esi
    dec     eax
    shl     eax, 4
    mov     [rdi + rax], rdi                    ; the link's pointer (its type and cycle written when it is reached)
    pop     rcx
    pop     rax
    ret

; ring_push(r8 = ring, rdi = parameter, esi = status, edx = control without the cycle bit) -> rax = the TRB's address
ring_push:
    push    rcx
    push    rdx
    push    r9
    mov     ecx, [r8 + RG_IDX]
    mov     r9, [r8 + RG_BASE]
    shl     rcx, 4
    lea     rax, [r9 + rcx]
    mov     [rax], rdi
    mov     [rax + 8], esi
    or      edx, [r8 + RG_CYC]
    mov     [rax + 12], edx                     ; the cycle bit last (x86 keeps the stores in order)
    mov     ecx, [r8 + RG_IDX]
    inc     ecx
    mov     edx, [r8 + RG_N]
    dec     edx
    cmp     ecx, edx
    jb      .k
    shl     rdx, 4                              ; the link: type 6, toggle cycle, the current cycle
    add     rdx, r9
    mov     ecx, (6 << 10) | 2
    or      ecx, [r8 + RG_CYC]
    mov     [rdx + 12], ecx
    xor     dword [r8 + RG_CYC], 1
    xor     ecx, ecx
.k:
    mov     [r8 + RG_IDX], ecx
    pop     r9
    pop     rdx
    pop     rcx
    ret

; xh_event_get() -> eax = 1 and the event in xh_ev, or 0: none
xh_event_get:
    push    rcx
    push    rdx
    mov     ecx, [rel xh_evt_idx]
    lea     rax, [rel xh_evt]
    shl     rcx, 4
    add     rax, rcx
    mov     edx, [rax + 12]
    and     edx, 1
    cmp     edx, [rel xh_evt_ccs]
    jne     .none
    mov     rcx, [rax]
    mov     [rel xh_ev], rcx
    mov     rcx, [rax + 8]
    mov     [rel xh_ev + 8], rcx
    mov     ecx, [rel xh_evt_idx]
    inc     ecx
    cmp     ecx, XH_EVT_N
    jb      .k
    xor     ecx, ecx
    xor     dword [rel xh_evt_ccs], 1
.k:
    mov     [rel xh_evt_idx], ecx
    lea     rax, [rel xh_evt]                   ; ERDP: the next place, the busy bit cleared
    shl     rcx, 4
    add     rax, rcx
    or      rax, 8
    mov     rdx, [rel xh_ir]
    mov     [rdx + 0x18], eax
    shr     rax, 32
    mov     [rdx + 0x1c], eax
    inc     qword [rel xh_nev]
    mov     eax, 1
    jmp     .r
.none:
    xor     eax, eax
.r:
    pop     rdx
    pop     rcx
    ret

; xh_dispatch(): an event nobody waits for: the keyboard's reports, port changes (counted)
xh_dispatch:
    push    rax
    push    rcx
    mov     eax, [rel xh_ev + 12]
    shr     eax, 10
    and     eax, 0x3f
    cmp     eax, 32
    jne     .np
    cmp     dword [rel xh_kbd_on], 0
    je      .r
    movzx   ecx, byte [rel xh_ev + 15]
    cmp     ecx, [rel xh_kbd_slot]
    jne     .r
    mov     ecx, [rel xh_ev + 12]
    shr     ecx, 16
    and     ecx, 0x1f
    cmp     ecx, [rel xh_kbd_dci]
    jne     .r
    call    xh_kbd_event
    jmp     .r
.np:
    cmp     eax, 34
    jne     .r
    inc     dword [rel xh_npsc]
.r:
    pop     rcx
    pop     rax
    ret

; xh_poll(): every event there is, dispatched
xh_poll:
    push    rax
.l:
    call    xh_event_get
    test    eax, eax
    jz      .r
    call    xh_dispatch
    jmp     .l
.r:
    pop     rax
    ret

; xh_wait_cmd(rdi = the command's TRB) -> eax = its completion code (-1: no answer in 3 s), edx = the slot ID
xh_wait_cmd:
    push    rbx
    mov     ecx, 3000
    call    xh_deadline
    mov     rbx, rax
.l:
    call    xh_event_get
    test    eax, eax
    jz      .idle
    mov     eax, [rel xh_ev + 12]
    shr     eax, 10
    and     eax, 0x3f
    cmp     eax, 33
    jne     .other
    cmp     [rel xh_ev], rdi
    jne     .other
    movzx   eax, byte [rel xh_ev + 11]
    movzx   edx, byte [rel xh_ev + 15]
    jmp     .r
.other:
    call    xh_dispatch
    jmp     .l
.idle:
    call    now
    cmp     rax, rbx
    jae     .tmo
    pause
    jmp     .l
.tmo:
    mov     eax, -1
    xor     edx, edx
.r:
    pop     rbx
    ret

; xh_wait_xfer(rdi = the TD's last TRB, esi = slot, edx = endpoint ID) -> eax = its completion code (-1: no answer in
; 1 s; an error on an earlier TRB of the TD ends the wait with that code)
xh_wait_xfer:
    push    rbx
    push    r12
    mov     r12d, edx
    mov     ecx, 1000
    call    xh_deadline
    mov     rbx, rax
.l:
    call    xh_event_get
    test    eax, eax
    jz      .idle
    mov     eax, [rel xh_ev + 12]
    shr     eax, 10
    and     eax, 0x3f
    cmp     eax, 32
    jne     .other
    movzx   eax, byte [rel xh_ev + 15]
    cmp     eax, esi
    jne     .other
    mov     eax, [rel xh_ev + 12]
    shr     eax, 16
    and     eax, 0x1f
    cmp     eax, r12d
    jne     .other
    movzx   eax, byte [rel xh_ev + 11]
    cmp     [rel xh_ev], rdi
    je      .r
    cmp     eax, 1
    je      .l
    cmp     eax, 13
    je      .l
    jmp     .r
.other:
    call    xh_dispatch
    jmp     .l
.idle:
    call    now
    cmp     rax, rbx
    jae     .tmo
    pause
    jmp     .l
.tmo:
    mov     eax, -1
.r:
    pop     r12
    pop     rbx
    ret

; xh_cmd(rdi = parameter, esi = status, edx = control: type and fields, no cycle) -> eax = completion code (1 success,
; -1 no answer), edx = slot ID
xh_cmd:
    push    r8
    push    rcx
    lea     r8, [rel xh_cmdring]
    call    ring_push
    mov     rdi, rax
    mov     rcx, [rel xh_db]
    mov     dword [rcx], 0                      ; the controller's doorbell
    call    xh_wait_cmd
    pop     rcx
    pop     r8
    ret

; xh_doorbell(ecx = slot, edx = endpoint ID)
xh_doorbell:
    push    rax
    mov     rax, [rel xh_db]
    mov     [rax + rcx * 4], edx
    pop     rax
    ret

; ============================================================================
; control transfers
; ============================================================================
; xh_ctl(rbx = device, rdi = the setup packet as a u64: bmRequestType, bRequest, wValue, wIndex, wLength) -> eax =
; completion code (1 success, 13 short; anything else: the endpoint made ready again); the data in xh_ctlbuf
xh_ctl:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    lea     r8, [rbx + XD_RING]
    mov     r13, r12
    shr     r13, 48                             ; wLength
    xor     r14d, r14d                          ; the transfer type: none
    test    r13, r13
    jz      .trt
    mov     r14d, 2                             ; OUT
    test    r12b, 0x80
    jz      .trt
    mov     r14d, 3                             ; IN
.trt:
    mov     rdi, r12
    mov     esi, 8
    mov     edx, r14d
    shl     edx, 16
    or      edx, (2 << 10) | (1 << 6)           ; Setup Stage, the packet in the TRB
    call    ring_push
    test    r13, r13
    jz      .status
    lea     rdi, [rel xh_ctlbuf]
    mov     esi, r13d
    mov     edx, 3 << 10                        ; Data Stage
    test    r12b, 0x80
    jz      .dout
    or      edx, 1 << 16
.dout:
    call    ring_push
.status:
    xor     edi, edi
    xor     esi, esi
    mov     edx, (4 << 10) | (1 << 5)           ; Status Stage, an event when it is done
    test    r13, r13
    jz      .sin
    test    r12b, 0x80
    jnz     .sout
.sin:
    or      edx, 1 << 16                        ; IN when there is no data or it went out
.sout:
    call    ring_push
    mov     rdi, rax
    mov     ecx, [rbx + XD_SLOT]
    mov     edx, 1
    call    xh_doorbell
    mov     esi, ecx
    call    xh_wait_xfer
    cmp     eax, 1
    je      .r
    cmp     eax, 13
    je      .r
    inc     dword [rel xh_nctlerr]
    mov     [rel xh_lastcc], eax
    push    rax
    mov     edx, 1
    call    xh_ep_ready
    pop     rax
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; xh_ep_ready(rbx = device, edx = endpoint ID, r8 = its ring, eax = the code it failed with): a halted endpoint reset
; (a transfer that got no answer: stopped), its dequeue pointer moved to the ring's next free TRB
xh_ep_ready:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    mov     ecx, [rbx + XD_SLOT]
    shl     ecx, 24
    shl     edx, 16
    or      edx, ecx
    push    rdx
    xor     edi, edi
    xor     esi, esi
    or      edx, 14 << 10                       ; Reset Endpoint
    cmp     eax, -1
    jne     .c
    xor     edx, (14 << 10) ^ (15 << 10)        ; Stop Endpoint
.c:
    call    xh_cmd
    pop     rdx
    mov     ecx, [r8 + RG_IDX]
    mov     rdi, [r8 + RG_BASE]
    shl     rcx, 4
    add     rdi, rcx
    mov     eax, [r8 + RG_CYC]
    or      rdi, rax                            ; DCS
    xor     esi, esi
    or      edx, 16 << 10                       ; Set TR Dequeue Pointer
    call    xh_cmd
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; xh_get_desc(rbx = device, esi = type << 8 | index, edx = bytes) -> eax = completion code; the descriptor in xh_ctlbuf
xh_get_desc:
    push    rdi
    mov     edi, esi
    shl     rdi, 16
    or      rdi, 0x0680                         ; device to host, standard, GET_DESCRIPTOR
    mov     eax, edx
    shl     rax, 48
    or      rdi, rax
    call    xh_ctl
    pop     rdi
    ret

; ============================================================================
; device records and slots
; ============================================================================
; xd_new() -> rbx = a fresh record (its device context and control ring zeroed), or 0
xd_new:
    push    rax
    push    rcx
    push    rdi
    push    rsi
    push    r8
    lea     rbx, [rel xh_dev]
    xor     ecx, ecx
.f:
    cmp     dword [rbx + XD_USED], 0
    je      .got
    add     rbx, XD_SIZE
    inc     ecx
    cmp     ecx, XH_MAXDEV
    jb      .f
    xor     ebx, ebx
    jmp     .r
.got:
    mov     rdi, rbx
    push    rcx
    mov     ecx, XD_SIZE / 8
    xor     eax, eax
    rep     stosq
    pop     rcx
    mov     dword [rbx + XD_USED], 1
    lea     rdi, [rel xh_devctx]
    mov     eax, ecx
    shl     eax, 11                             ; 2 KiB each
    add     rdi, rax
    mov     [rbx + XD_CTX], rdi
    push    rcx
    mov     ecx, 2048 / 8
    xor     eax, eax
    rep     stosq
    pop     rcx
    lea     rdi, [rel xh_ep0]
    mov     eax, ecx
    shl     eax, 10                             ; 1 KiB each (64 TRBs)
    add     rdi, rax
    lea     r8, [rbx + XD_RING]
    mov     esi, XH_EP0_N
    call    ring_init
.r:
    pop     r8
    pop     rsi
    pop     rdi
    pop     rcx
    pop     rax
    ret

; xd_free(rbx = device): its slot disabled, the record free
xd_free:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    mov     ecx, [rbx + XD_SLOT]
    test    ecx, ecx
    jz      .nf
    xor     edi, edi
    xor     esi, esi
    mov     edx, ecx
    shl     edx, 24
    or      edx, 10 << 10                       ; Disable Slot
    call    xh_cmd
    mov     ecx, [rbx + XD_SLOT]
    lea     rax, [rel xh_dcbaa]
    mov     qword [rax + rcx * 8], 0
.nf:
    mov     dword [rbx + XD_USED], 0
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; xh_in_ctx(rbx = device, ecx = add flags, edx = context entries) -> rdi = the input context, zeroed but for its
; control context and slot context (from the record)
xh_in_ctx:
    push    rax
    push    rcx
    push    rsi
    lea     rdi, [rel xh_inctx]
    push    rcx
    push    rdi
    mov     ecx, 4096 / 8
    xor     eax, eax
    rep     stosq
    pop     rdi
    pop     rcx
    mov     [rdi + 4], ecx                      ; add flags
    mov     esi, [rel xh_csz]
    add     rsi, rdi                            ; the slot context
    mov     eax, [rbx + XD_ROUTE]
    and     eax, 0xfffff
    mov     ecx, [rbx + XD_SPEED]
    shl     ecx, 20
    or      eax, ecx
    mov     ecx, [rbx + XD_HUB]
    shl     ecx, 26
    or      eax, ecx
    mov     ecx, edx
    shl     ecx, 27
    or      eax, ecx
    mov     [rsi], eax
    mov     eax, [rbx + XD_PORT]
    shl     eax, 16
    mov     ecx, [rbx + XD_NPORTS]
    shl     ecx, 24
    or      eax, ecx
    mov     [rsi + 4], eax
    mov     eax, [rbx + XD_TTSLOT]
    mov     ecx, [rbx + XD_TTPORT]
    shl     ecx, 8
    or      eax, ecx
    mov     ecx, [rbx + XD_TTT]
    shl     ecx, 16
    or      eax, ecx
    mov     [rsi + 8], eax
    pop     rsi
    pop     rcx
    pop     rax
    ret

; xh_ep0_ctx(rbx = device, rdi = input context): its control endpoint's context (DCI 1)
xh_ep0_ctx:
    push    rax
    push    rcx
    push    rsi
    mov     esi, [rel xh_csz]
    lea     rsi, [rdi + rsi * 2]
    mov     eax, [rbx + XD_MPS0]
    shl     eax, 16
    or      eax, (3 << 1) | (4 << 3)            ; three errors allowed, a control endpoint
    mov     [rsi + 4], eax
    mov     rax, [rbx + XD_RING + RG_BASE]
    mov     ecx, [rbx + XD_RING + RG_CYC]
    or      rax, rcx
    mov     [rsi + 8], rax
    mov     dword [rsi + 16], 8                 ; average TRB length
    pop     rsi
    pop     rcx
    pop     rax
    ret

; ============================================================================
; finding the keyboard
; ============================================================================
; xh_port_reset(ecx = root port) -> eax = the device's speed ID, or 0 (said)
xh_port_reset:
    push    rbx
    push    rdx
    push    r12
    call    xh_portsc
    mov     r12, rdx
    mov     eax, [r12]
    and     eax, 0x4e00ffe9
    or      eax, 1 << 4                         ; PR
    mov     [r12], eax
    push    rcx
    mov     ecx, 500
    call    xh_deadline
    pop     rcx
    mov     rbx, rax
.w:
    test    dword [r12], 1 << 21                ; PRC
    jnz     .done
    call    now
    cmp     rax, rbx
    jb      .w
    PS      "  port "
    PDECD   ecx
    PS      ": its reset did not end (PORTSC "
    PHEXD   [r12], 8
    PS      ")"
    NL
    xor     eax, eax
    jmp     .r
.done:
    mov     eax, [r12]
    and     eax, 0x4e00ffe9
    or      eax, 0x00fe0000                     ; every change bit cleared
    mov     [r12], eax
    push    rcx
    mov     ecx, 10                             ; reset recovery
    call    delay_ms
    pop     rcx
    mov     eax, [r12]
    test    eax, 2                              ; PED
    jnz     .en
    PS      "  port "
    PDECD   ecx
    PS      ": not enabled after its reset (PORTSC "
    PHEXD   eax, 8
    PS      ")"
    NL
    xor     eax, eax
    jmp     .r
.en:
    shr     eax, 10
    and     eax, 0xf
.r:
    pop     r12
    pop     rdx
    pop     rbx
    ret

; xh_scan() -> eax = 1: a keyboard found and set up; 0: none (the ports with a device were each looked at once, until
; their connection changes)
xh_scan:
    push    rbx
    push    r12
    push    r13
    mov     r12d, [rel xh_p2_first]
    mov     r13d, [rel xh_p2_n]
.p:
    test    r13d, r13d
    jz      .none
    mov     ecx, r12d
    call    xh_portsc
    mov     eax, [rdx]
    lea     rsi, [rel xh_pdone]
    test    eax, 1 << 17                        ; CSC: a new connection or a removal
    jz      .nc
    mov     byte [rsi + r12], 0
.nc:
    test    eax, 1                              ; CCS
    jnz     .conn
    mov     byte [rsi + r12], 0
    jmp     .n
.conn:
    shr     eax, 10
    and     eax, 0xf
    cmp     eax, 4                              ; a SuperSpeed device on a port listed as USB 2: not ours
    jae     .n
    cmp     byte [rsi + r12], 0
    jne     .n
    mov     byte [rsi + r12], 1
    mov     ecx, r12d
    call    xh_port_reset
    test    eax, eax
    jz      .n
    mov     r8d, eax
    call    xd_new
    test    rbx, rbx
    jz      .nodev
    mov     [rbx + XD_SPEED], r8d
    mov     [rbx + XD_PORT], r12d
    call    xh_enum
    test    eax, eax
    jnz     .r
.n:
    inc     r12d
    dec     r13d
    jmp     .p
.nodev:
    PS      "  no device record left"
    NL
.none:
    xor     eax, eax
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; xh_where(rbx = device): "port P" and the hub ports on the way
xh_where:
    push    rax
    push    rcx
    PS      "port "
    PDECD   [rbx + XD_PORT]
    mov     eax, [rbx + XD_ROUTE]
    mov     ecx, [rbx + XD_DEPTH]
.t:
    test    ecx, ecx
    jz      .r
    PS      "."
    push    rax
    and     eax, 0xf
    PDECD   eax
    pop     rax
    shr     eax, 4
    dec     ecx
    jmp     .t
.r:
    pop     rcx
    pop     rax
    ret

; xh_speed_name(eax = speed ID)
xh_speed_name:
    cmp     eax, 1
    jne     .l
    PS      "full speed"
    ret
.l:
    cmp     eax, 2
    jne     .h
    PS      "low speed"
    ret
.h:
    cmp     eax, 3
    jne     .s
    PS      "high speed"
    ret
.s:
    PS      "speed "
    PDECD   eax
    ret

; xh_enum(rbx = a new device record: speed, port, route, depth, TT filled) -> eax = 1: it is (or holds) the keyboard,
; now set up; 0: not (its slot disabled, the record free; a hub stays as it is)
xh_enum:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; a slot
    xor     edi, edi
    xor     esi, esi
    mov     edx, 9 << 10                        ; Enable Slot
    call    xh_cmd
    cmp     eax, 1
    jne     .noslot
    mov     [rbx + XD_SLOT], edx
    lea     rax, [rel xh_dcbaa]
    mov     rcx, [rbx + XD_CTX]
    mov     [rax + rdx * 8], rcx
    ; the control endpoint's first packet size
    mov     eax, [rbx + XD_SPEED]
    mov     ecx, 8
    cmp     eax, 3
    jne     .m1
    mov     ecx, 64
.m1:
    cmp     eax, 4
    jne     .m2
    mov     ecx, 512
.m2:
    mov     [rbx + XD_MPS0], ecx
    ; Address Device
    mov     ecx, 3                              ; the slot and the control endpoint
    mov     edx, 1
    call    xh_in_ctx
    call    xh_ep0_ctx
    xor     esi, esi
    mov     edx, [rbx + XD_SLOT]
    shl     edx, 24
    or      edx, 11 << 10
    call    xh_cmd
    cmp     eax, 1
    jne     .noaddr
    mov     ecx, 3
    call    delay_ms
    ; the device descriptor: its first 8 bytes (the control endpoint's packet size), then all of it
    mov     esi, 0x0100
    mov     edx, 8
    call    xh_get_desc
    cmp     eax, 1
    jne     .nodesc
    lea     rsi, [rel xh_ctlbuf]
    movzx   eax, byte [rsi + 7]
    cmp     dword [rbx + XD_SPEED], 3
    jae     .mps_ok
    cmp     eax, [rbx + XD_MPS0]
    je      .mps_ok
    cmp     eax, 8
    jb      .mps_ok
    cmp     eax, 64
    ja      .mps_ok
    mov     [rbx + XD_MPS0], eax
    mov     ecx, 2                              ; Evaluate Context: the control endpoint
    mov     edx, 1
    call    xh_in_ctx
    call    xh_ep0_ctx
    xor     esi, esi
    mov     edx, [rbx + XD_SLOT]
    shl     edx, 24
    or      edx, 13 << 10
    call    xh_cmd
.mps_ok:
    mov     esi, 0x0100
    mov     edx, 18
    call    xh_get_desc
    cmp     eax, 1
    je      .dd
    cmp     eax, 13
    jne     .nodesc
.dd:
    lea     rsi, [rel xh_ctlbuf]
    mov     eax, [rsi + 8]                      ; vendor, product
    mov     [rbx + XD_VIDPID], eax
    movzx   eax, byte [rsi + 4]
    mov     [rbx + XD_CLASS], eax
    PS      "  "
    call    xh_where
    PS      ": "
    movzx   eax, word [rel xh_ctlbuf + 8]
    PHEXD   eax, 4
    PS      ":"
    movzx   eax, word [rel xh_ctlbuf + 10]
    PHEXD   eax, 4
    PS      " class "
    PHEXD   [rbx + XD_CLASS], 2
    PS      ", USB "
    movzx   eax, word [rel xh_ctlbuf + 2]
    PHEXD   eax, 4
    PS      ", "
    mov     eax, [rbx + XD_SPEED]
    call    xh_speed_name
    PS      ", slot "
    PDECD   [rbx + XD_SLOT]
    ; its first configuration
    mov     esi, 0x0200
    mov     edx, 9
    call    xh_get_desc
    cmp     eax, 1
    je      .c9
    cmp     eax, 13
    jne     .nocfg
.c9:
    movzx   r12d, word [rel xh_ctlbuf + 2]      ; the total length
    cmp     r12d, XH_CTLBUF
    jbe     .cl
    mov     r12d, XH_CTLBUF
.cl:
    cmp     r12d, 9
    jb      .nocfg
    mov     esi, 0x0200
    mov     edx, r12d
    call    xh_get_desc
    cmp     eax, 1
    je      .call
    cmp     eax, 13
    jne     .nocfg
.call:
    movzx   eax, byte [rel xh_ctlbuf + 5]
    mov     [rel xh_cfgval], eax
    cmp     dword [rbx + XD_CLASS], 9
    jne     .parse
    NL
    call    xh_hub                              ; a hub: the devices on it
    jmp     .out
.parse:
    ; the boot keyboard's interface and its interrupt IN endpoint
    lea     rsi, [rel xh_ctlbuf]
    lea     rdi, [rsi + r12]
    xor     r13d, r13d                          ; in a boot keyboard interface
.d:
    lea     rax, [rsi + 2]
    cmp     rax, rdi
    ja      .notkbd
    movzx   ecx, byte [rsi]
    cmp     ecx, 2
    jb      .notkbd
    movzx   eax, byte [rsi + 1]
    cmp     eax, 4                              ; an interface
    jne     .ep
    xor     r13d, r13d
    cmp     byte [rsi + 3], 0                   ; its first setting only
    jne     .dn
    cmp     byte [rsi + 5], 3
    jne     .dn
    cmp     byte [rsi + 6], 1
    jne     .dn
    cmp     byte [rsi + 7], 1
    jne     .dn
    mov     r13d, 1
    movzx   eax, byte [rsi + 2]
    mov     [rel xh_kbd_iface], eax
    jmp     .dn
.ep:
    cmp     eax, 5
    jne     .dn
    test    r13d, r13d
    jz      .dn
    movzx   eax, byte [rsi + 2]
    test    al, 0x80
    jz      .dn
    movzx   edx, byte [rsi + 3]
    and     edx, 3
    cmp     edx, 3
    jne     .dn
    mov     [rel xh_kbd_ep], eax
    movzx   eax, word [rsi + 4]
    and     eax, 0x7ff
    mov     [rel xh_kbd_mps], eax
    movzx   eax, byte [rsi + 6]
    mov     [rel xh_kbd_ival], eax
    NL
    call    xh_kbd_setup
    test    eax, eax
    jnz     .out
    jmp     .drop
.dn:
    add     rsi, rcx
    jmp     .d
.notkbd:
    PS      ": no boot keyboard, left unconfigured"
    NL
    jmp     .drop
.noslot:
    PS      "  "
    call    xh_where
    PS      ": no slot (completion code "
    PDECD   eax
    PS      ")"
    NL
    jmp     .drop
.noaddr:
    PS      "  "
    call    xh_where
    PS      ": Address Device failed (completion code "
    PDECD   eax
    PS      ")"
    NL
    jmp     .drop
.nodesc:
    PS      "  "
    call    xh_where
    PS      ": its device descriptor could not be read (completion code "
    PDECD   eax
    PS      ")"
    NL
    jmp     .drop
.nocfg:
    PS      ": its configuration descriptor could not be read (completion code "
    PDECD   eax
    PS      ")"
    NL
.drop:
    call    xd_free
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; xh_hub(rbx = a hub, addressed, its configuration descriptor read) -> eax = 1: the keyboard is on it (or deeper)
xh_hub:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     dword [rbx + XD_DEPTH], 4
    jae     .deep
    mov     edi, [rel xh_cfgval]                ; SET_CONFIGURATION
    shl     rdi, 16
    or      rdi, 0x0900
    call    xh_ctl
    cmp     eax, 1
    jne     .err
    mov     rdi, 0x00090000290006a0             ; GET_DESCRIPTOR, class, hub descriptor, 9 bytes
    call    xh_ctl
    cmp     eax, 1
    je      .hd
    cmp     eax, 13
    jne     .err
.hd:
    movzx   r12d, byte [rel xh_ctlbuf + 2]      ; ports
    cmp     r12d, 15
    jbe     .np
    mov     r12d, 15
.np:
    movzx   eax, word [rel xh_ctlbuf + 3]
    shr     eax, 5
    and     eax, 3
    mov     [rbx + XD_TTT], eax
    movzx   r13d, byte [rel xh_ctlbuf + 5]      ; power on to power good, 2 ms units
    shl     r13d, 1
    add     r13d, 100                           ; and the connections' debounce
    mov     [rbx + XD_NPORTS], r12d
    mov     dword [rbx + XD_HUB], 1
    cmp     dword [rbx + XD_SPEED], 3
    je      .tt
    mov     dword [rbx + XD_TTT], 0
.tt:
    mov     ecx, 1                              ; the slot context says it is a hub (Configure Endpoint, slot only)
    mov     edx, 1
    call    xh_in_ctx
    xor     esi, esi
    mov     edx, [rbx + XD_SLOT]
    shl     edx, 24
    or      edx, 12 << 10
    call    xh_cmd
    PS      "    a hub of "
    PDECD   r12d
    PS      " ports (the controller told: code "
    PDECD   eax
    PS      ")"
    NL
    ; every port powered
    mov     r14d, 1
.pw:
    cmp     r14d, r12d
    ja      .pw_done
    mov     rdi, r14
    shl     rdi, 32
    or      rdi, 0x00080323                     ; SET_FEATURE(PORT_POWER)
    call    xh_ctl
    inc     r14d
    jmp     .pw
.pw_done:
    mov     ecx, r13d
    call    delay_ms
    mov     r14d, 1
.port:
    cmp     r14d, r12d
    ja      .none
    call    .status
    test    eax, 1                              ; connected
    jz      .pn
    mov     rdi, r14
    shl     rdi, 32
    or      rdi, 0x00040323                     ; SET_FEATURE(PORT_RESET)
    call    xh_ctl
    mov     ecx, 500
    call    xh_deadline
    mov     r15, rax
.rw:
    mov     ecx, 10
    call    delay_ms
    call    .status
    test    eax, 0x100000                       ; C_PORT_RESET
    jnz     .rdone
    call    now
    cmp     rax, r15
    jb      .rw
    PS      "    hub port "
    PDECD   r14d
    PS      ": its reset did not end"
    NL
    jmp     .pn
.rdone:
    mov     rdi, r14
    shl     rdi, 32
    or      rdi, 0x00140123                     ; CLEAR_FEATURE(C_PORT_RESET)
    call    xh_ctl
    mov     rdi, r14
    shl     rdi, 32
    or      rdi, 0x00100123                     ; CLEAR_FEATURE(C_PORT_CONNECTION)
    call    xh_ctl
    mov     ecx, 10
    call    delay_ms
    call    .status
    test    eax, 2                              ; enabled
    jz      .pn
    mov     r15d, 1                             ; full speed
    test    eax, 0x200
    jz      .nl
    mov     r15d, 2                             ; low
.nl:
    test    eax, 0x400
    jz      .nh
    mov     r15d, 3                             ; high
.nh:
    mov     r13, rbx
    call    xd_new
    test    rbx, rbx
    jz      .nodev
    mov     [rbx + XD_SPEED], r15d
    mov     eax, [r13 + XD_PORT]
    mov     [rbx + XD_PORT], eax
    mov     ecx, [r13 + XD_DEPTH]
    lea     eax, [rcx + 1]
    mov     [rbx + XD_DEPTH], eax
    shl     ecx, 2
    mov     eax, r14d
    shl     eax, cl
    or      eax, [r13 + XD_ROUTE]
    mov     [rbx + XD_ROUTE], eax
    mov     eax, [r13 + XD_TTSLOT]              ; under a TT already: the same one
    mov     [rbx + XD_TTSLOT], eax
    mov     eax, [r13 + XD_TTPORT]
    mov     [rbx + XD_TTPORT], eax
    cmp     r15d, 3
    je      .nott
    cmp     dword [r13 + XD_SPEED], 3
    jne     .nott
    mov     eax, [r13 + XD_SLOT]                ; low or full speed under a high speed hub: its TT
    mov     [rbx + XD_TTSLOT], eax
    mov     [rbx + XD_TTPORT], r14d
.nott:
    call    xh_enum
    mov     rbx, r13
    test    eax, eax
    jnz     .out
.pn:
    inc     r14d
    jmp     .port
.nodev:
    mov     rbx, r13
    PS      "    no device record left"
    NL
    jmp     .none
.deep:
    PS      "    a hub too deep: not used"
    NL
    jmp     .none
.err:
    PS      "    the hub could not be set up (completion code "
    PDECD   eax
    PS      ")"
    NL
.none:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
; .status: GET_STATUS(port r14) -> eax = wPortStatus | wPortChange << 16 (0 if it failed)
.status:
    push    rdi
    mov     rdi, r14
    shl     rdi, 32
    mov     rax, 0x00040000000000a3             ; GET_STATUS, class, other (a port), 4 bytes
    or      rdi, rax
    call    xh_ctl
    cmp     eax, 1
    mov     eax, 0
    jne     .s_r
    mov     eax, [rel xh_ctlbuf]
.s_r:
    pop     rdi
    ret

; xh_kbd_setup(rbx = the keyboard, xh_cfgval, xh_kbd_iface, xh_kbd_ep, xh_kbd_mps, xh_kbd_ival) -> eax = 1 (0: said)
xh_kbd_setup:
    push    r12
    push    r13
    mov     eax, [rel xh_kbd_ep]
    and     eax, 0xf
    lea     r12d, [rax * 2 + 1]                 ; its endpoint ID (DCI)
    ; the interval: 2^n x 125 us
    mov     eax, [rel xh_kbd_ival]
    cmp     dword [rbx + XD_SPEED], 3
    jae     .hs
    test    eax, eax
    jnz     .fs1
    mov     eax, 1
.fs1:
    shl     eax, 3                              ; frames to microframes, n = floor(log2), 3..10
    bsr     eax, eax
    cmp     eax, 3
    jae     .fs2
    mov     eax, 3
.fs2:
    cmp     eax, 10
    jbe     .ival
    mov     eax, 10
    jmp     .ival
.hs:
    dec     eax                                 ; high speed: bInterval - 1, 0..15
    jns     .hs1
    xor     eax, eax
.hs1:
    cmp     eax, 15
    jbe     .ival
    mov     eax, 15
.ival:
    mov     r13d, eax
    mov     [rel xh_kbd_n], eax
    mov     eax, [rel xh_kbd_mps]
    test    eax, eax
    jz      .m8
    cmp     eax, 16
    jbe     .mk
.m8:
    mov     eax, 8
.mk:
    mov     [rel xh_kbd_len], eax
    ; its ring
    push    r8
    lea     r8, [rel xh_kbdring]
    lea     rdi, [rel xh_kbdtrb]
    mov     esi, XH_KBD_N
    call    ring_init
    pop     r8
    ; Configure Endpoint: the slot (context entries = this endpoint) and the interrupt IN endpoint
    mov     ecx, 1
    bts     ecx, r12d
    mov     edx, r12d
    call    xh_in_ctx
    mov     eax, [rel xh_csz]
    lea     ecx, [r12 + 1]
    imul    eax, ecx
    lea     rsi, [rdi + rax]                    ; its endpoint context
    mov     eax, r13d
    shl     eax, 16
    mov     [rsi], eax
    mov     eax, [rel xh_kbd_mps]
    shl     eax, 16
    or      eax, (3 << 1) | (7 << 3)            ; three errors allowed, interrupt IN
    mov     [rsi + 4], eax
    lea     rax, [rel xh_kbdtrb]
    or      rax, 1
    mov     [rsi + 8], rax
    mov     eax, [rel xh_kbd_mps]
    shl     eax, 16
    or      eax, 8                              ; average TRB length, the max ESIT payload
    mov     [rsi + 16], eax
    xor     esi, esi
    mov     edx, [rbx + XD_SLOT]
    shl     edx, 24
    or      edx, 12 << 10
    call    xh_cmd
    cmp     eax, 1
    jne     .cfgerr
    ; the device: its configuration, the boot protocol, no repeated reports
    mov     edi, [rel xh_cfgval]
    shl     rdi, 16
    or      rdi, 0x0900                         ; SET_CONFIGURATION
    call    xh_ctl
    cmp     eax, 1
    jne     .seterr
    mov     edi, [rel xh_kbd_iface]
    shl     rdi, 32
    or      rdi, 0x0b21                         ; SET_PROTOCOL(boot)
    call    xh_ctl
    mov     [rel xh_kbd_proto], eax
    mov     edi, [rel xh_kbd_iface]
    shl     rdi, 32
    or      rdi, 0x0a21                         ; SET_IDLE(0): a report only when something changes
    call    xh_ctl
    mov     [rel xh_kbd_idle], eax
    ; the reports asked for
    mov     eax, [rbx + XD_SLOT]
    mov     [rel xh_kbd_slot], eax
    mov     [rel xh_kbd_dci], r12d
    mov     [rel xh_kbd_dev], rbx
    mov     dword [rel xh_kbd_fail], 0
    mov     ecx, XH_KBD_OUT
.q:
    call    xh_kbd_queue
    dec     ecx
    jnz     .q
    mov     ecx, [rel xh_kbd_slot]
    mov     edx, r12d
    call    xh_doorbell
    mov     dword [rel xh_kbd_on], 1
    COLOR   C_OK
    PS      "  keyboard: ready, "
    movzx   eax, word [rbx + XD_VIDPID]
    PHEXD   eax, 4
    PS      ":"
    movzx   eax, word [rbx + XD_VIDPID + 2]
    PHEXD   eax, 4
    PS      " on "
    call    xh_where
    PS      ", interface "
    PDECD   [rel xh_kbd_iface]
    PS      ", endpoint "
    PHEXD   [rel xh_kbd_ep], 2
    PS      " every "
    mov     ecx, r13d
    mov     eax, 125
    shl     eax, cl
    PDECD   eax
    PS      " us ("
    call    now
    sub     rax, [rel xh_t0]
    call    pr_ms
    PS      ")"
    cmp     dword [rel xh_kbd_proto], 1
    je      .pk
    PS      "; SET_PROTOCOL: code "
    PDECD   [rel xh_kbd_proto]
.pk:
    NL
    COLOR   C_TEXT
    mov     eax, 1
    jmp     .r
.cfgerr:
    PS      "  keyboard: Configure Endpoint failed (completion code "
    PDECD   eax
    PS      ")"
    NL
    xor     eax, eax
    jmp     .r
.seterr:
    PS      "  keyboard: SET_CONFIGURATION failed (completion code "
    PDECD   eax
    PS      ")"
    NL
    xor     eax, eax
.r:
    pop     r13
    pop     r12
    ret

; xh_kbd_queue(): one more report asked for (not rung)
xh_kbd_queue:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    lea     r8, [rel xh_kbdring]
    mov     ecx, [r8 + RG_IDX]
    lea     rdi, [rel xh_kbdbuf]
    shl     ecx, 4
    add     rdi, rcx                            ; its buffer: 16 bytes for each TRB of the ring
    mov     esi, [rel xh_kbd_len]
    mov     edx, (1 << 10) | (1 << 5) | (1 << 2)    ; Normal, IOC, ISP
    call    ring_push
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; xh_kbd_event(): a transfer event of the keyboard's endpoint (xh_ev): its report to kbd_report, a new one asked for
xh_kbd_event:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    movzx   eax, byte [rel xh_ev + 11]
    cmp     eax, 1
    je      .ok
    cmp     eax, 13
    je      .ok
    mov     [rel xh_kbd_fail], eax
    jmp     .r
.ok:
    inc     dword [rel xh_kbd_nrep]
    mov     rax, [rel xh_ev]
    lea     rsi, [rel xh_kbdtrb]
    sub     rax, rsi
    cmp     rax, XH_KBD_N * 16
    jae     .again
    lea     rsi, [rel xh_kbdbuf]
    add     rsi, rax
    mov     ecx, [rel xh_kbd_len]
    mov     edx, [rel xh_ev + 8]
    and     edx, 0xffffff                       ; bytes not transferred
    sub     ecx, edx
    cmp     ecx, 3
    jb      .again
    call    kbd_report
.again:
    call    xh_kbd_queue
    mov     ecx, [rel xh_kbd_slot]
    mov     edx, [rel xh_kbd_dci]
    call    xh_doorbell
.r:
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; xh_kbd_alive() -> eax = 1 while the keyboard answers and its root port still holds a device
xh_kbd_alive:
    push    rcx
    push    rdx
    xor     eax, eax
    cmp     dword [rel xh_kbd_on], 0
    je      .r
    cmp     dword [rel xh_kbd_fail], 0
    jne     .r
    mov     rdx, [rel xh_kbd_dev]
    mov     ecx, [rdx + XD_PORT]
    call    xh_portsc
    mov     eax, [rdx]
    and     eax, 1
.r:
    pop     rdx
    pop     rcx
    ret

; xh_keyboard() -> eax = 1: a keyboard is set up (the controller taken over first if it is not yet ours); waits for
; one for ever (the cards' temperature still watched), saying so after 2 s; 0: the controller could not be used
xh_keyboard:
    push    rbx
    push    r12
    cmp     dword [rel xh_up], 0
    jne     .up
    call    xh_init
    test    eax, eax
    jz      .r
    mov     ecx, 100                            ; the attach debounce (USB 2.0: TATTDB, 100 ms) after the reset
    call    delay_ms
.up:
    mov     ecx, 2000
    call    xh_deadline
    mov     rbx, rax
    xor     r12d, r12d
.l:
    call    xh_scan
    test    eax, eax
    jnz     .r
    test    r12d, r12d
    jnz     .w
    call    now
    cmp     rax, rbx
    jb      .w
    mov     r12d, 1
    COLOR   C_WARN
    PS      "  no keyboard on the USB 2 ports: plug one in (they are looked at every half second)"
    NL
    COLOR   C_TEXT
.w:
    call    temp_watch
    mov     ecx, 100
    test    r12d, r12d
    jz      .d
    mov     ecx, 500
.d:
    call    delay_ms
    jmp     .l
.r:
    pop     r12
    pop     rbx
    ret

; xh_restart(): the controller reset again and the keyboard looked for again (after it stopped answering)
xh_restart:
    mov     dword [rel xh_kbd_on], 0
    mov     dword [rel xh_up], 0
    jmp     xh_keyboard

; ============================================================================
; the state (in own.bin's zeroed memory; KBD_BSS in own.asm's .bss)
; ============================================================================
%macro XH_BSS 0
alignb 4096
xh_dcbaa:       resb 4096                       ; the device context array (entry 0: the scratchpad array)
xh_cmdtrb:      resb 4096                       ; the command ring (XH_CMD_N TRBs)
xh_evt:         resb 4096                       ; the event ring (XH_EVT_N TRBs)
xh_spadarr:     resb 4096                       ; the scratchpad pages' addresses
xh_inctx:       resb 4096                       ; the input context
xh_devctx:      resb 2048 * XH_MAXDEV           ; the device contexts
xh_ep0:         resb 1024 * XH_MAXDEV           ; the control rings
xh_kbdtrb:      resb XH_KBD_N * 16              ; the keyboard's ring
xh_kbdbuf:      resb XH_KBD_N * 16              ; its reports
xh_ctlbuf:      resb 4096                       ; the control transfers' data
xh_spad:        resb 4096 * XH_SPAD_MAX         ; the scratchpad pages
xh_erst:        resb 64                         ; the event ring's segment table
xh_ev:          resb 16                         ; the event just taken
xh_cmdring:     resb RG_SZ
xh_kbdring:     resb RG_SZ
alignb 8
xh_dev:         resb XD_SIZE * XH_MAXDEV
xh_br:          resq 16
xh_pdone:       resb 256
xh_mmio:        resq 1
xh_op:          resq 1
xh_db:          resq 1
xh_ir:          resq 1
xh_t0:          resq 1
xh_nev:         resq 1
xh_kbd_dev:     resq 1
xh_bdf:         resd 1
xh_nbr:         resd 1
xh_hcs1:        resd 1
xh_hcs2:        resd 1
xh_hcc1:        resd 1
xh_csz:         resd 1
xh_nports:      resd 1
xh_nspad:       resd 1
xh_maxslots:    resd 1
xh_p2_first:    resd 1
xh_p2_n:        resd 1
xh_evt_idx:     resd 1
xh_evt_ccs:     resd 1
xh_npsc:        resd 1
xh_nctlerr:     resd 1
xh_lastcc:      resd 1
xh_up:          resd 1
xh_cfgval:      resd 1
xh_kbd_on:      resd 1
xh_kbd_fail:    resd 1
xh_kbd_slot:    resd 1
xh_kbd_dci:     resd 1
xh_kbd_iface:   resd 1
xh_kbd_ep:      resd 1
xh_kbd_mps:     resd 1
xh_kbd_ival:    resd 1
xh_kbd_n:       resd 1
xh_kbd_len:     resd 1
xh_kbd_proto:   resd 1
xh_kbd_idle:    resd 1
xh_kbd_nrep:    resd 1
xh_p2_seen:     resb 1
%endmacro
