; ============================================================================
; own_r8168.asm - the Realtek RTL8111/8168 network chip for own.bin (QUEUES LA103; p106/docs/own_network.md), included
; by own_net.asm (one flat image, every reference RIP-relative). It sits behind upstream llm.asm's NIC seam
; (00-engine/baremetal/hal/net_ops.inc: init, rx_poll, tx_send, get_mac, link_status), so upstream's ARP, IPv4, ICMP,
; UDP, DHCP and TCP code runs on it unchanged, as it runs on upstream's Intel e1000 driver.
;
; Written from the chip's register behaviour (the register map and the start-up order of the 8168E-VL, the rigs'
; chip: PCI 10ec:8168 rev 07, chip id XID 2c9, as Linux names it at boot). No interrupts: the receive ring is polled.
; After the kexec nothing drives the chip: Linux stopped its receiver and transmitter at its shutdown and its PCI
; shutdown cleared bus mastering on the chip and on the root port above it. r8_init:
;   1. PCI (after the switch only; hosted, the loader did it through VFIO): power state D0, memory space and bus
;      mastering on (and on every bridge above it), legacy INTx, MSI and MSI-X off; the register BAR (the first memory
;      BAR: BAR2 on the 8168), mapped by the layer when it is above 4 GiB and the layer pruned the map;
;   2. the chip: its id (TxConfig bits 30:20), the MAC address the firmware loaded (IDR0..5), interrupts masked and
;      acknowledged, the receiver closed and the transmitter drained (StopReq; the 8168E-VL family says so in
;      TxConfig's "empty" bit), a software reset (ChipCmd bit 4, which clears itself);
;   3. the configuration registers unlocked (Cfg9346), clock requests and ASPM off in the chip, C+ mode without VLAN
;      tag stripping, the 8168E-VL's own settings (its out-of-band management mode off, its FIFO sizes, its packet
;      filter reset, the early transmit size, no interrupt moderation), the largest frame taken, the two rings' addresses;
;      locked again; transmitter and receiver on; receive: our address and broadcast (no multicast, no promiscuous);
;      transmit: unlimited DMA burst, the shortest inter-frame gap, the automatic FIFO of the 8168E-VL family;
;   4. the PHY (MII registers through PHYAR): page 0, a soft reset, then power on with autonegotiation enabled and
;      restarted (Linux's shutdown can leave it powered down; the reset clears whatever a driver left).
; The rings are own.bin's own memory: RX_N descriptors of 16 bytes (own bit 31, ring end 30, first 29, last 28,
; buffer size or frame length in 13:0) with a 2 KiB buffer each, TX_N the same; an address in them is the buffer's
; DMA address (nt_dma: the address itself after the switch, where own.bin's memory is mapped one to one and the IOMMU
; is off; hosted, the loader maps the image into the chip's IOMMU domain at its own virtual address).
; ============================================================================

; ---- registers (BAR offsets)
%define R8_IDR          0x00                    ; the MAC address, 6 bytes
%define R8_MAR          0x08                    ; the multicast filter, 8 bytes
%define R8_TNPDS        0x20                    ; the transmit ring's address (normal priority): low, then high at 0x24
%define R8_CMD          0x37                    ; u8 ChipCmd
%define R8_TPPOLL       0x38                    ; u8: a write of NPQ makes the chip look at the transmit ring
%define R8_IMR          0x3c                    ; u16 interrupt mask
%define R8_ISR          0x3e                    ; u16 interrupt status (write 1 to clear)
%define R8_TCR          0x40                    ; u32 TxConfig
%define R8_RCR          0x44                    ; u32 RxConfig
%define R8_9346         0x50                    ; u8 Cfg9346: 0xc0 unlocks the configuration registers, 0 locks them
%define R8_CONFIG2      0x53
%define R8_CONFIG5      0x56
%define R8_PHYAR        0x60                    ; u32 MII access: bit 31 write / done, register in 20:16, data in 15:0
%define R8_PHYSTAT      0x6c                    ; u8: link bit 1, full duplex bit 0, 10/100/1000 in bits 2/3/4
%define R8_ERIDR        0x70                    ; u32 the extended registers' data,
%define R8_ERIAR        0x74                    ;   and their access word (bit 31 write / done, byte mask 15:12)
%define R8_MCU          0xd3                    ; u8: bit 7 the out-of-band (management) mode
%define R8_DLLPR        0xd0                    ; u8: bit 6 PFM
%define R8_RMS          0xda                    ; u16 the largest frame received
%define R8_CPCR         0xe0                    ; u16 C+ command
%define R8_IMRT         0xe2                    ; u16 interrupt moderation
%define R8_RDSAR        0xe4                    ; the receive ring's address: low, then high at 0xe8
%define R8_MTPS         0xec                    ; u8 early transmit size (8168: 128-byte units)
%define R8_MISC         0xf0                    ; u32

%define R8_CMD_RST      0x10
%define R8_CMD_RE       0x08
%define R8_CMD_TE       0x04
%define R8_CMD_STOP     0x80
%define R8_NPQ          0x40
%define R8_TCR_EMPTY    (1 << 11)
%define R8_TCR_AUTOFIFO (1 << 7)
%define R8_RCR_ACCEPT   0x3f                    ; accept bits: error, runt, broadcast, multicast, my address, all
%define R8_RCR_AB       0x08
%define R8_RCR_APM      0x02
%define R8_DESC_OWN     (1 << 31)
%define R8_DESC_EOR     (1 << 30)
%define R8_DESC_FS      (1 << 29)
%define R8_DESC_LS      (1 << 28)
%define R8_RX_RES       (1 << 21)               ; a receive error (CRC, runt, too long)
%define R8_BUF          2048                    ; bytes a buffer
%define R8_RX_N         128                     ; descriptors (upstream's ring sizes: the same memory as its e1000's)
%define R8_TX_N         32

%define R8_XID_EVL      0x2c8                   ; the 8168E-VL: (XID & 0x7c8) == 0x2c8

; ============================================================================
; small helpers
; ============================================================================
; nt_udelay(ecx = microseconds)
nt_udelay:
    push    rax
    push    rdx
    push    rsi
    push    rdi
    call    now
    mov     rsi, rax
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     edi, 1000000
    div     rdi
    mov     edi, ecx
    imul    rdi, rax
.w:
    pause
    call    now
    sub     rax, rsi
    cmp     rax, rdi
    jb      .w
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rax
    ret

; nt_dma(rdi = address in own.bin's memory) -> rax = the address the chip uses for it
nt_dma:
    mov     rax, [r15 + PB_NET_V2P]
    test    rax, rax
    jnz     .cb
    mov     rax, rdi
    ret
.cb:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    call    rax
    mov     rsp, rbp
    pop     rbp
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; r8_eri_wait(edx = 0: wait for bit 31 low (a write done), 1: high (a read done)) -> CF set on a timeout; rbx = BAR
r8_eri_wait:
    push    rcx
    mov     ecx, 100
.l:
    mov     eax, [rbx + R8_ERIAR]
    shr     eax, 31
    cmp     eax, edx
    je      .ok
    push    rcx
    mov     ecx, 100
    call    nt_udelay
    pop     rcx
    dec     ecx
    jnz     .l
    pop     rcx
    stc
    ret
.ok:
    pop     rcx
    clc
    ret

; r8_eri_wr(esi = address, edi = byte mask << 12, edx = value); rbx = BAR
r8_eri_wr:
    push    rdx
    mov     [rbx + R8_ERIDR], edx
    mov     eax, esi
    or      eax, edi
    or      eax, 0x80000000
    mov     [rbx + R8_ERIAR], eax
    xor     edx, edx
    call    r8_eri_wait
    pop     rdx
    ret

; r8_eri_rd(esi = address) -> eax (all ones on a timeout); rbx = BAR
r8_eri_rd:
    push    rdx
    mov     eax, esi
    or      eax, 0xf000
    mov     [rbx + R8_ERIAR], eax
    mov     edx, 1
    call    r8_eri_wait
    mov     eax, -1
    jc      .r
    mov     eax, [rbx + R8_ERIDR]
.r:
    pop     rdx
    ret

; r8_eri_mod(esi = address, edx = bits to set, ecx = bits to clear); rbx = BAR (a whole word read, changed, written)
r8_eri_mod:
    push    rdi
    push    rdx
    call    r8_eri_rd
    pop     rdx
    not     ecx
    and     eax, ecx
    or      edx, eax
    mov     edi, 0xf000
    call    r8_eri_wr
    pop     rdi
    ret

; r8_mdio_wr(esi = register, edx = value); rbx = BAR. The chip wants 20 us between two accesses.
r8_mdio_wr:
    push    rcx
    mov     eax, esi
    and     eax, 0x1f
    shl     eax, 16
    movzx   ecx, dx
    or      eax, ecx
    or      eax, 0x80000000
    mov     [rbx + R8_PHYAR], eax
    mov     ecx, 100
.l:
    push    rcx
    mov     ecx, 25
    call    nt_udelay
    pop     rcx
    test    dword [rbx + R8_PHYAR], 0x80000000
    jz      .d
    dec     ecx
    jnz     .l
.d:
    mov     ecx, 20
    call    nt_udelay
    pop     rcx
    ret

; r8_mdio_rd(esi = register) -> eax = value, or -1; rbx = BAR
r8_mdio_rd:
    push    rcx
    mov     eax, esi
    and     eax, 0x1f
    shl     eax, 16
    mov     [rbx + R8_PHYAR], eax
    mov     ecx, 100
.l:
    push    rcx
    mov     ecx, 25
    call    nt_udelay
    pop     rcx
    mov     eax, [rbx + R8_PHYAR]
    test    eax, eax
    js      .d
    dec     ecx
    jnz     .l
    mov     eax, -1
    jmp     .r
.d:
    and     eax, 0xffff
.r:
    push    rax
    mov     ecx, 20
    call    nt_udelay
    pop     rax
    pop     rcx
    ret

; ============================================================================
; r8_init(rbx = the register BAR, mapped) -> eax = 1: the chip runs, its rings set up (said); 0: not (said)
; ============================================================================
r8_init:
    push    r12
    push    r13
    push    r14
    mov     [rel r8_bar], rbx
    mov     byte [rel net_nic_ready], 0
    mov     eax, [rbx + R8_TCR]
    cmp     eax, -1
    je      .dead
    mov     r12d, eax
    shr     r12d, 20
    and     r12d, 0xfcf                         ; the chip id
    mov     [rel r8_xid], r12d
    ; the MAC address the firmware loaded from the chip's EEPROM at power-on (Linux puts it back at its shutdown)
    mov     eax, [rbx + R8_IDR]
    mov     [rel net_mac], eax
    movzx   eax, word [rbx + R8_IDR + 4]
    mov     [rel net_mac + 4], ax
    PS      "  RTL8168: chip id (XID) "
    PHEXD   r12d, 3
    mov     eax, r12d
    and     eax, 0x7c8
    cmp     eax, R8_XID_EVL
    jne     .notevl
    PS      " (8168E-VL)"
    jmp     .id_done
.notevl:
    COLOR   C_WARN
    PS      " (not the 8168E-VL this driver was written for: tried anyway)"
    COLOR   C_TEXT
.id_done:
    PS      ", ChipCmd "
    movzx   eax, byte [rbx + R8_CMD]
    PHEXD   eax, 2
    PS      ", RxConfig "
    PHEXD   [rbx + R8_RCR], 8
    PS      ", PHY status "
    movzx   eax, byte [rbx + R8_PHYSTAT]
    PHEXD   eax, 2
    PS      ", MCU "
    movzx   eax, byte [rbx + R8_MCU]
    PHEXD   eax, 2
    NL
    ; interrupts masked and acknowledged; the receiver closed; the transmitter drained; a reset
    mov     word [rbx + R8_IMR], 0
    mov     word [rbx + R8_ISR], 0xffff
    mov     eax, [rbx + R8_RCR]
    and     eax, ~R8_RCR_ACCEPT
    mov     [rbx + R8_RCR], eax
    mov     al, [rbx + R8_CMD]
    test    al, R8_CMD_RE | R8_CMD_TE
    jz      .reset
    or      al, R8_CMD_STOP
    mov     [rbx + R8_CMD], al
    mov     r13d, 666                           ; up to 66 ms for the transmit FIFO to empty
.drain:
    test    dword [rbx + R8_TCR], R8_TCR_EMPTY
    jnz     .reset
    mov     ecx, 100
    call    nt_udelay
    dec     r13d
    jnz     .drain
.reset:
    mov     byte [rbx + R8_CMD], R8_CMD_RST
    mov     r13d, 1000                          ; up to 100 ms
.rst:
    mov     ecx, 100
    call    nt_udelay
    test    byte [rbx + R8_CMD], R8_CMD_RST
    jz      .rst_ok
    dec     r13d
    jnz     .rst
    COLOR   C_BAD
    PS      "  RTL8168: the software reset does not end (ChipCmd "
    movzx   eax, byte [rbx + R8_CMD]
    PHEXD   eax, 2
    PS      ")"
    jmp     .fail
.rst_ok:
    mov     word [rbx + R8_IMR], 0
    mov     word [rbx + R8_ISR], 0xffff
    ; the MAC address after the reset (the chip keeps it; if not, the one read before)
    mov     eax, [rbx + R8_IDR]
    movzx   ecx, word [rbx + R8_IDR + 4]
    mov     edx, eax
    or      edx, ecx
    jz      .mac_old
    mov     [rel net_mac], eax
    mov     [rel net_mac + 4], cx
.mac_old:
    mov     eax, [rel net_mac]
    movzx   ecx, word [rel net_mac + 4]
    mov     edx, eax
    or      edx, ecx
    jz      .badmac
    and     edx, eax
    and     edx, ecx
    cmp     dx, 0xffff                          ; not every bit set
    je      .badmac
    test    byte [rel net_mac], 1               ; not a multicast address
    jnz     .badmac
    ; the rings: every receive buffer given to the chip, every transmit slot ours
    lea     r12, [rel net_rx_ring]
    lea     r13, [rel net_rx_bufs]
    xor     r14d, r14d
.rx:
    mov     rdi, r13
    call    nt_dma
    mov     [r12 + 8], rax
    mov     dword [r12 + 4], 0
    mov     eax, R8_DESC_OWN | R8_BUF
    cmp     r14d, R8_RX_N - 1
    jne     .rx1
    or      eax, R8_DESC_EOR
.rx1:
    mov     [r12], eax
    add     r12, 16
    add     r13, R8_BUF
    inc     r14d
    cmp     r14d, R8_RX_N
    jb      .rx
    lea     r12, [rel net_tx_ring]
    lea     r13, [rel net_tx_bufs]
    xor     r14d, r14d
.tx:
    mov     rdi, r13
    call    nt_dma
    mov     [r12 + 8], rax
    mov     dword [r12 + 4], 0
    xor     eax, eax
    cmp     r14d, R8_TX_N - 1
    jne     .tx1
    mov     eax, R8_DESC_EOR
.tx1:
    mov     [r12], eax
    add     r12, 16
    add     r13, R8_BUF
    inc     r14d
    cmp     r14d, R8_TX_N
    jb      .tx
    sfence
    mov     dword [rel net_rx_cur], 0
    mov     dword [rel net_tx_cur], 0
    ; the configuration registers
    mov     byte [rbx + R8_9346], 0xc0
    and     byte [rbx + R8_CONFIG2], 0x7f       ; no clock requests
    and     byte [rbx + R8_CONFIG5], 0xfe       ; no ASPM in the chip
    mov     ax, [rbx + R8_CPCR]
    and     ax, (1 << 13) | (1 << 5) | 3        ; normal mode, receive checksums, the interrupt timer: kept;
    mov     [rbx + R8_CPCR], ax                 ; no VLAN tag stripping (frames as they are on the wire)
    mov     eax, [rel r8_xid]
    and     eax, 0x7c8
    cmp     eax, R8_XID_EVL
    jne     .generic
    ; the 8168E-VL's own settings (its extended registers through ERIAR)
    mov     byte [rbx + R8_MTPS], 0x27          ; early transmit size
    mov     esi, 0xc0
    mov     edi, 0x3000
    xor     edx, edx
    call    r8_eri_wr
    mov     esi, 0xb8
    mov     edi, 0xf000
    xor     edx, edx
    call    r8_eri_wr
    mov     esi, 0xc8                           ; FIFO sizes: receive static 0x10, dynamic 0x02
    mov     edi, 0xf000
    mov     edx, 0x00100002
    call    r8_eri_wr
    mov     esi, 0xe8                           ;             transmit static 0x10, dynamic 0x06
    mov     edi, 0xf000
    mov     edx, 0x00100006
    call    r8_eri_wr
    mov     esi, 0x1d0
    mov     edx, 2
    xor     ecx, ecx
    call    r8_eri_mod
    mov     esi, 0xdc                           ; the packet filter reset: bit 0 off, then on
    xor     edx, edx
    mov     ecx, 1
    call    r8_eri_mod
    mov     esi, 0xdc
    mov     edx, 1
    xor     ecx, ecx
    call    r8_eri_mod
    mov     esi, 0x1b0
    mov     edx, 0x10
    xor     ecx, ecx
    call    r8_eri_mod
    mov     esi, 0xcc                           ; pause thresholds
    mov     edi, 0xf000
    mov     edx, 0x50
    call    r8_eri_wr
    mov     esi, 0xd0
    mov     edi, 0xf000
    mov     edx, 0x07ff0060
    call    r8_eri_wr
    and     byte [rbx + R8_MCU], 0x7f           ; out of the out-of-band mode: the frames are the driver's
    or      byte [rbx + R8_DLLPR], 0x40
    or      dword [rbx + R8_MISC], (1 << 22)
    and     byte [rbx + R8_CONFIG5], 0xf7       ; SPI off
    mov     esi, 0xd4                           ; the events that take the link out of L1
    mov     edx, 0x1f00
    xor     ecx, ecx
    call    r8_eri_mod
    jmp     .common
.generic:
    mov     byte [rbx + R8_MTPS], 0x3f          ; 8064 bytes
    and     byte [rbx + R8_MCU], 0x7f
    test    dword [rbx + R8_MISC], (1 << 19)    ; newer chips gate the receiver here (RXDV gate): open it
    jz      .common
    and     dword [rbx + R8_MISC], ~(1 << 19)
.common:
    mov     word [rbx + R8_IMRT], 0
    mov     word [rbx + R8_RMS], R8_BUF
    lea     rdi, [rel net_tx_ring]
    call    nt_dma
    mov     rcx, rax
    shr     rcx, 32
    mov     [rbx + R8_TNPDS + 4], ecx
    mov     [rbx + R8_TNPDS], eax
    lea     rdi, [rel net_rx_ring]
    call    nt_dma
    mov     rcx, rax
    shr     rcx, 32
    mov     [rbx + R8_RDSAR + 4], ecx
    mov     [rbx + R8_RDSAR], eax
    mov     byte [rbx + R8_9346], 0
    mov     al, [rbx + R8_CMD]                  ; a read: the writes before it are done
    mov     byte [rbx + R8_CMD], R8_CMD_TE | R8_CMD_RE
    ; receive: unlimited DMA burst, our address and broadcast; transmit: unlimited burst, the shortest gap
    mov     eax, (1 << 15) | (1 << 14) | (7 << 8) | R8_RCR_AB | R8_RCR_APM
    mov     ecx, [rel r8_xid]
    and     ecx, 0x7c8
    cmp     ecx, R8_XID_EVL
    je      .rcr
    mov     eax, (1 << 15) | (7 << 8) | R8_RCR_AB | R8_RCR_APM
.rcr:
    mov     [rbx + R8_RCR], eax
    mov     eax, (7 << 8) | (3 << 24) | R8_TCR_AUTOFIFO
    mov     [rbx + R8_TCR], eax
    mov     dword [rbx + R8_MAR], 0
    mov     dword [rbx + R8_MAR + 4], 0
    mov     word [rbx + R8_IMR], 0
    mov     word [rbx + R8_ISR], 0xffff
    ; the PHY: page 0, a soft reset, then on with autonegotiation (re)started
    mov     esi, 0x1f
    xor     edx, edx
    call    r8_mdio_wr
    xor     esi, esi
    call    r8_mdio_rd
    mov     [rel r8_bmcr0], eax
    xor     esi, esi
    mov     edx, 0x8000
    call    r8_mdio_wr
    mov     r13d, 60                            ; up to 600 ms
.phy_rst:
    mov     ecx, 10
    call    delay_ms
    xor     esi, esi
    call    r8_mdio_rd
    test    eax, 0x8000
    jz      .phy_ok
    dec     r13d
    jnz     .phy_rst
.phy_ok:
    xor     esi, esi
    mov     edx, 0x1200                         ; autonegotiation on and restarted; power-down and isolate off
    call    r8_mdio_wr
    mov     esi, 2
    call    r8_mdio_rd
    mov     r12d, eax
    shl     r12d, 16
    mov     esi, 3
    call    r8_mdio_rd
    or      r12d, eax
    mov     [rel r8_phyid], r12d
    PS      "  RTL8168: reset; rings of "
    PDECD   R8_RX_N
    PS      " + "
    PDECD   R8_TX_N
    PS      " buffers at "
    lea     rax, [rel net_rx_ring]
    PHEX    rax, 10
    PS      "; PHY "
    PHEXD   r12d, 8
    PS      ", its BMCR was "
    PHEXD   [rel r8_bmcr0], 4
    test    dword [rel r8_bmcr0], 0x0800
    jz      .pd
    PS      " (powered down)"
.pd:
    PS      ": reset, powered on, autonegotiation started"
    NL
    mov     byte [rel net_nic_ready], 1
    mov     eax, 1
    jmp     .r
.badmac:
    COLOR   C_BAD
    PS      "  RTL8168: no usable MAC address in the chip"
    jmp     .fail
.dead:
    COLOR   C_BAD
    PS      "  RTL8168: its registers read all ones"
.fail:
    NL
    COLOR   C_TEXT
    xor     eax, eax
.r:
    pop     r14
    pop     r13
    pop     r12
    ret

; ============================================================================
; the seam (hal/net_ops.inc)
; ============================================================================
; r8_rx_poll(rdi = buffer, esi = its size) -> eax = a frame's length (without its CRC), 0 when none is waiting
r8_rx_poll:
    cmp     byte [rel net_nic_ready], 0
    je      .none0
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
.again:
    mov     ebx, [rel net_rx_cur]
    mov     eax, ebx
    shl     eax, 4
    lea     rdx, [rel net_rx_ring]
    add     rdx, rax
    mov     eax, [rdx]
    test    eax, eax
    js      .none                               ; still the chip's
    lfence
    xor     r10d, r10d
    mov     ecx, eax
    and     ecx, R8_DESC_FS | R8_DESC_LS | R8_RX_RES
    cmp     ecx, R8_DESC_FS | R8_DESC_LS
    jne     .bad                                ; a frame in pieces, or a receive error: dropped
    mov     ecx, eax
    and     ecx, 0x3fff
    sub     ecx, 4                              ; its CRC
    cmp     ecx, 14
    jb      .bad
    cmp     ecx, 1518
    ja      .bad
    cmp     ecx, r13d
    cmova   ecx, r13d
    mov     r10d, ecx
    mov     eax, ebx
    shl     eax, 11
    lea     rsi, [rel net_rx_bufs]
    add     rsi, rax
    mov     rdi, r12
    rep     movsb
    inc     qword [rel net_rx_pkts]
    jmp     .give
.bad:
    inc     qword [rel r8_rx_bad]
.give:
    mov     dword [rdx + 4], 0                  ; the descriptor back to the chip
    mov     eax, R8_DESC_OWN | R8_BUF
    cmp     ebx, R8_RX_N - 1
    jne     .g1
    or      eax, R8_DESC_EOR
.g1:
    sfence
    mov     [rdx], eax
    lea     eax, [rbx + 1]
    and     eax, R8_RX_N - 1
    mov     [rel net_rx_cur], eax
    test    r10d, r10d
    jz      .again
    mov     eax, r10d
    pop     r13
    pop     r12
    pop     rbx
    ret
.none:
    pop     r13
    pop     r12
    pop     rbx
.none0:
    xor     eax, eax
    ret

; r8_tx_send(rdi = frame, esi = bytes) -> eax = 1 sent, 0 not (the slot still the chip's after 20 ms, or no chip)
r8_tx_send:
    cmp     byte [rel net_nic_ready], 0
    je      .fail0
    cmp     esi, 14
    jb      .fail0
    cmp     esi, 1514
    ja      .fail0
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    mov     ebx, [rel net_tx_cur]
    mov     eax, ebx
    shl     eax, 4
    lea     rdx, [rel net_tx_ring]
    add     rdx, rax
    mov     ecx, 200
.wait:
    test    dword [rdx], R8_DESC_OWN
    jz      .free
    push    rcx
    mov     ecx, 100
    call    nt_udelay
    pop     rcx
    dec     ecx
    jnz     .wait
    inc     qword [rel r8_tx_busy]
    pop     r13
    pop     r12
    pop     rbx
.fail0:
    xor     eax, eax
    ret
.free:
    mov     eax, ebx
    shl     eax, 11
    lea     rdi, [rel net_tx_bufs]
    add     rdi, rax
    mov     rsi, r12
    mov     ecx, r13d
    rep     movsb
    cmp     r13d, 60                            ; short frames padded with zeros to the minimum (60 + CRC)
    jae     .len
    mov     ecx, 60
    sub     ecx, r13d
    xor     eax, eax
    rep     stosb
    mov     r13d, 60
.len:
    mov     dword [rdx + 4], 0
    mov     eax, R8_DESC_OWN | R8_DESC_FS | R8_DESC_LS
    or      eax, r13d
    cmp     ebx, R8_TX_N - 1
    jne     .t1
    or      eax, R8_DESC_EOR
.t1:
    sfence
    mov     [rdx], eax
    mov     rcx, [rel r8_bar]
    mov     byte [rcx + R8_TPPOLL], R8_NPQ
    lea     eax, [rbx + 1]
    and     eax, R8_TX_N - 1
    mov     [rel net_tx_cur], eax
    inc     qword [rel net_tx_pkts]
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret

; r8_get_mac(rdi = 6 bytes)
r8_get_mac:
    mov     eax, [rel net_mac]
    mov     [rdi], eax
    mov     ax, [rel net_mac + 4]
    mov     [rdi + 4], ax
    ret

; r8_link_status() -> eax = 1 link up
r8_link_status:
    xor     eax, eax
    cmp     byte [rel net_nic_ready], 0
    je      .r
    mov     rdx, [rel r8_bar]
    test    byte [rdx + R8_PHYSTAT], 2
    setnz   al
.r:
    ret

; r8_speed() -> eax = 1000, 100, 10 (0: no link), edx = 1 full duplex
r8_speed:
    xor     eax, eax
    xor     edx, edx
    mov     rcx, [rel r8_bar]
    movzx   ecx, byte [rcx + R8_PHYSTAT]
    test    ecx, 2
    jz      .r
    mov     edx, ecx
    and     edx, 1
    mov     eax, 1000
    test    ecx, 0x10
    jnz     .r
    mov     eax, 100
    test    ecx, 0x08
    jnz     .r
    mov     eax, 10
.r:
    ret

; r8_stop(): receiver and transmitter off, interrupts masked, a reset (no DMA after this)
r8_stop:
    cmp     byte [rel net_nic_ready], 0
    je      .r
    push    rbx
    mov     rbx, [rel r8_bar]
    mov     word [rbx + R8_IMR], 0
    mov     eax, [rbx + R8_RCR]
    and     eax, ~R8_RCR_ACCEPT
    mov     [rbx + R8_RCR], eax
    or      byte [rbx + R8_CMD], R8_CMD_STOP
    mov     ecx, 5
    call    delay_ms
    mov     byte [rbx + R8_CMD], R8_CMD_RST
    mov     ecx, 10
    call    delay_ms
    mov     word [rbx + R8_ISR], 0xffff
    mov     byte [rel net_nic_ready], 0
    pop     rbx
.r:
    ret

%macro R8_BSS 0
alignb 8
r8_bar:         resq 1
r8_rx_bad:      resq 1
r8_tx_busy:     resq 1
r8_xid:         resd 1
r8_bmcr0:       resd 1
r8_phyid:       resd 1
%endmacro
