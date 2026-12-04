; ============================================================================
; own_net.asm - a super simple network for own.bin after the switch (QUEUES LA103; p106/docs/own_network.md),
; included by own.asm after the layer (one flat image, every reference RIP-relative).
;
; Upstream llm.asm's bare-metal network stack runs here unchanged (00-engine/baremetal/net/: Ethernet and ARP, IPv4 and
; ICMP echo, UDP and its DHCP client, TCP on port 8080), behind its NIC seam (hal/net_ops.inc) with two chips under it:
; the rigs' Realtek RTL8111/8168 (own_r8168.asm) and upstream's Intel e1000 driver (QEMU's NIC, for the desk tests).
; What this file adds around the stack:
;   - the chip found on the PCI buses and set up (after the switch), or handed over by the loader (hosted: VFIO);
;   - an address, safely: first upstream's DHCP client (DISCOVER, OFFER, REQUEST, ACK); if a server answers, its lease
;     (the rig on its switch). Only when no DHCP server answers within PB_NET_WAIT seconds (a cable straight to a
;     laptop) the program serves one address itself: 10.106.6.1 is the rig, 10.106.6.2 goes to the one computer that
;     asks first (OFFER and ACK; a NAK for any other address it asks for, so a laptop that remembers another network's
;     lease asks again at once); no router and no DNS in the offer, so the laptop keeps its own internet. A DHCP reply
;     from any other server, then or later, stops the serving for good. A link that goes down and up again asks again;
;   - ping answered (upstream), and the gateway pinged once after a lease (a check that the address works both ways);
;   - a line console on TCP port 8080 (upstream's TCP): the newest connection is the console (an older one is told and
;     closed); every line it sends is the program's stdin (the layer's read of fd 0), the program's stdout goes back to
;     it; a disconnect is not the end of input (the next connection carries on); a line holding only Ctrl-D (0x04) is;
;   - without a program (own_load --net without --reply): own.bin's own echo on that console, each line sent back;
;   - for the chat (LA100, own_chat.asm): netc_ready (a line there yet, without waiting), the console's Ctrl-C (a line
;     holding only 0x03: nt_n_intr) and its connection going away (nt_n_drop), counted for the layer.
; Everything is polled with interrupts off. Every wait has a timeout; failures are said on the screen.
; ============================================================================

; ---- upstream's stack, its files unchanged; the five driver entry points of its e1000 renamed (the seam dispatches)
%define net_init            e1000_init
%define net_rx_poll         e1000_rx_poll
%define net_tx_send         e1000_tx_send
%define net_get_mac         e1000_get_mac
%define net_link_status     e1000_link_status
%include "00-engine/baremetal/hal/net_ops.inc"
%include "00-engine/baremetal/drivers/net_e1000/pci_ids.inc"
%include "00-engine/baremetal/drivers/net_e1000/e1000.inc"
%undef net_init
%undef net_rx_poll
%undef net_tx_send
%undef net_get_mac
%undef net_link_status
; upstream's printing calls, on own.bin's console
%macro say 1
    push    rsi
    lea     rsi, [rel %1]
    call    pr_str
    pop     rsi
%endmacro
%include "00-engine/baremetal/net/eth_arp.inc"
%include "00-engine/baremetal/net/ipv4_icmp.inc"
%include "00-engine/baremetal/net/udp_dhcp.inc"
%include "00-engine/baremetal/net/tcp.inc"
%include "00-engine/baremetal/net/net_data.inc"
%include "own_r8168.asm"

%define NT_SRV_IP       0x01066a0a              ; 10.106.6.1: the rig, when it serves the address itself
%define NT_PEER_IP      0x02066a0a              ; 10.106.6.2: the one computer it serves
%define NT_MASK         0x00ffffff              ; 255.255.255.0
%define NT_LEASE        3600                    ; seconds
%define NT_PING_ID      0x414c                  ; "LA" (wire order 4c 41): our echo requests
%define NT_TCB_SEEN     0x40                    ; a TCB flag of ours: the console has seen this connection
%define NT_LINE         4096                    ; the longest line handed to the program at once
%define NT_TAIL         200                     ; the program's last unfinished output line, for a new console
%define NT_REQ          600                     ; a DHCP request kept for nt_service

%define NT_KIND_R8168   1
%define NT_KIND_E1000   2

; ============================================================================
; upstream's few outside calls
; ============================================================================
puts:                                           ; rdi = text
    push    rsi
    mov     rsi, rdi
    call    pr_str
    pop     rsi
    ret
nl:
    jmp     pr_nl
print_dec:                                      ; rax
    jmp     pr_dec
http_try_handle:                                ; upstream's HTTP server is not here: its dispatcher finds nothing
    xor     eax, eax
    ret

; ============================================================================
; the seam: hal/net_ops.inc's five calls, to the chip found; every frame received is looked at first (nt_tap)
; ============================================================================
net_init:
    jmp     [rel net_ops_table + NET_OPS_INIT]
net_tx_send:
    jmp     [rel net_ops_table + NET_OPS_TX_SEND]
net_get_mac:
    jmp     [rel net_ops_table + NET_OPS_GET_MAC]
net_link_status:
    jmp     [rel net_ops_table + NET_OPS_LINK_STATUS]
net_rx_poll:                                    ; rdi = buffer, esi = its size -> eax = a frame's length, or 0
    push    rdi
    call    [rel net_ops_table + NET_OPS_RX_POLL]
    pop     rdi
    test    eax, eax
    jz      .r
    push    rax
    mov     esi, eax
    call    nt_tap
    pop     rax
.r:
    ret

; ============================================================================
; nt_tap(rdi = frame, esi = bytes): counts what the screen reports, keeps a DHCP request for nt_service (never sends
; from here), and notices any DHCP server's reply; upstream's dispatch handles the frame after this
; ============================================================================
nt_tap:
    push    rbx
    mov     rbx, rdi
    cmp     esi, 42
    jb      .r
    movzx   eax, word [rbx + 12]
    cmp     ax, 0x0608                          ; ARP
    jne     .ip
    mov     eax, [rel net_ip]
    test    eax, eax
    jz      .r
    cmp     word [rbx + 20], 0x0100             ; a request
    jne     .arp_rep
    cmp     [rbx + 38], eax                     ; for our address: upstream answers it
    jne     .r
    inc     qword [rel nt_n_arp_req]
    jmp     .r
.arp_rep:
    cmp     word [rbx + 20], 0x0200
    jne     .r
    inc     qword [rel nt_n_arp_rep]
    jmp     .r
.ip:
    cmp     ax, 0x0008
    jne     .r
    movzx   ecx, byte [rbx + 14]
    mov     eax, ecx
    shr     eax, 4
    cmp     eax, 4
    jne     .r
    and     ecx, 15
    shl     ecx, 2                              ; the IP header's length
    cmp     ecx, 20
    jb      .r
    lea     edx, [ecx + 14 + 8]
    cmp     esi, edx
    jb      .r
    lea     rdx, [rbx + 14 + rcx]               ; the IP payload
    movzx   eax, byte [rbx + 23]
    cmp     eax, 1
    je      .icmp
    cmp     eax, 17
    jne     .r
    ; UDP: DHCP between ports 67 and 68
    movzx   eax, word [rdx]
    rol     ax, 8                               ; source port
    movzx   ecx, word [rdx + 2]
    rol     cx, 8                               ; destination port
    cmp     eax, 67
    jne     .req
    cmp     ecx, 68
    jne     .r
    cmp     byte [rdx + 8], 2                   ; a server's BOOTREPLY
    jne     .r
    mov     byte [rel nt_dhcp_seen], 1
    mov     eax, [rbx + 26]
    mov     [rel nt_dhcp_srv], eax
    cmp     byte [rel nt_serving], 0
    je      .r
    mov     byte [rel nt_other_server], 1       ; another server on this cable: ours stops (nt_service says so)
    jmp     .r
.req:
    cmp     eax, 68
    jne     .r
    cmp     ecx, 67
    jne     .r
    cmp     byte [rel nt_serving], 0
    je      .r
    cmp     byte [rel nt_req_pending], 0
    jne     .r                                  ; one at a time: a client asks again
    movzx   ecx, word [rdx + 4]
    rol     cx, 8                               ; the UDP length
    sub     ecx, 8
    jbe     .r
    lea     rax, [rdx + 8]
    sub     rax, rbx
    add     eax, ecx
    cmp     eax, esi
    ja      .r                                  ; longer than the frame
    cmp     ecx, NT_REQ
    jbe     .cp
    mov     ecx, NT_REQ
.cp:
    mov     [rel nt_req_len], ecx
    push    rsi
    push    rdi
    lea     rsi, [rdx + 8]
    lea     rdi, [rel nt_req]
    rep     movsb
    pop     rdi
    pop     rsi
    mov     byte [rel nt_req_pending], 1
    jmp     .r
.icmp:
    movzx   eax, byte [rdx]
    cmp     eax, 8                              ; an echo request: upstream answers one to our address
    jne     .echo_rep
    mov     eax, [rbx + 30]
    cmp     eax, [rel net_ip]
    jne     .r
    test    eax, eax
    jz      .r
    inc     qword [rel nt_n_ping_in]
    mov     eax, [rbx + 26]
    mov     [rel nt_last_pinger], eax
    jmp     .r
.echo_rep:
    test    eax, eax                            ; an echo reply: ours when its id is ours
    jnz     .r
    cmp     word [rdx + 4], NT_PING_ID
    jne     .r
    movzx   eax, word [rdx + 6]
    rol     ax, 8
    cmp     eax, [rel nt_ping_seq]
    jne     .r
    call    now
    mov     [rel nt_ping_t1], rax
    mov     byte [rel nt_ping_got], 1
.r:
    pop     rbx
    ret

; ============================================================================
; the chip: found, set up, behind the seam
; ============================================================================
; nt_find(): the first supported NIC on any PCI bus -> eax = bus << 8 | dev << 3 | fn, or -1; nt_id, nt_kind, the
; bridges seen on the way (nt_br: bdf, secondary | subordinate << 8)
nt_find:
    push    rbx
    push    r12
    mov     dword [rel nt_nbr], 0
    xor     ebx, ebx
.l:
    mov     edi, ebx
    xor     esi, esi
    call    xpci_rd32
    cmp     ax, 0xffff
    je      .absent
    mov     r12d, eax
    cmp     eax, 0x816810ec                     ; Realtek RTL8111/8168
    jne     .e1k
    mov     dword [rel nt_kind], NT_KIND_R8168
    jmp     .found
.e1k:
    call    net_match_pci_id                    ; upstream's e1000 table
    test    rax, rax
    jz      .other
    mov     dword [rel nt_kind], NT_KIND_E1000
    jmp     .found
.other:
    mov     edi, ebx
    mov     esi, 0x0c
    call    xpci_rd32
    mov     r12d, eax                           ; the header type in bits 23:16
    shr     eax, 16
    and     eax, 0x7f
    cmp     eax, 1
    jne     .mf
    mov     esi, 0x18                           ; a bridge: its bus numbers
    call    xpci_rd32
    mov     ecx, [rel nt_nbr]
    cmp     ecx, 16
    jae     .mf
    lea     rdx, [rel nt_br]
    mov     [rdx + rcx * 8], ebx
    shr     eax, 8
    and     eax, 0xffff
    mov     [rdx + rcx * 8 + 4], eax
    inc     dword [rel nt_nbr]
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
    mov     [rel nt_id], r12d
    mov     eax, ebx
.r:
    pop     r12
    pop     rbx
    ret

; nt_pci(ebx = bdf) -> rax = the register BAR's physical address (0: none); said on the screen. Every bridge above it
; and the chip: memory space and bus mastering on, INTx off; the chip in D0, its MSI and MSI-X off
nt_pci:
    push    r12
    push    r13
    mov     r12d, ebx
    shr     r12d, 8                             ; its bus
    xor     r13d, r13d
.br:
    cmp     r13d, [rel nt_nbr]
    jae     .br_done
    lea     rdx, [rel nt_br]
    mov     eax, [rdx + r13 * 8 + 4]
    movzx   ecx, al
    movzx   eax, ah
    cmp     r12d, ecx
    jb      .br_n
    cmp     r12d, eax
    ja      .br_n
    mov     edi, [rdx + r13 * 8]
    call    xh_pci_on
    push    rax
    PS      "; bridge "
    mov     eax, edi
    call    pr_bdf
    pop     rax
    PS      " command "
    movzx   ecx, ax
    PHEXD   ecx, 4
    PS      ">"
    shr     eax, 16
    PHEXD   eax, 4
.br_n:
    inc     r13d
    jmp     .br
.br_done:
    ; the capabilities: power management (D0), MSI and MSI-X (off)
    mov     edi, ebx
    mov     esi, 6
    call    pci_rd16
    test    eax, 0x10
    jz      .caps_done
    mov     esi, 0x34
    call    pci_rd8
    mov     r12d, eax
    mov     r13d, 48
.cap:
    and     r12d, 0xfc
    jz      .caps_done
    dec     r13d
    jz      .caps_done
    mov     esi, r12d
    call    pci_rd8
    cmp     eax, 1
    je      .pm
    cmp     eax, 5
    je      .msi
    cmp     eax, 0x11
    je      .msix
.cap_next:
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
    jz      .cap_next
    mov     edx, eax
    and     edx, ~0x8003
    call    pci_wr16                            ; D0
    mov     ecx, 10
    call    delay_ms
    call    pci_rd16
    and     eax, 3
    PS      ">D"
    PDECD   eax
    jmp     .cap_next
.msi:
    lea     esi, [r12 + 2]
    call    pci_rd16
    test    eax, 1
    jz      .cap_next
    mov     edx, eax
    and     edx, ~1
    call    pci_wr16
    PS      ", MSI off"
    jmp     .cap_next
.msix:
    lea     esi, [r12 + 2]
    call    pci_rd16
    test    eax, 0x8000
    jz      .cap_next
    mov     edx, eax
    and     edx, 0x7fff
    call    pci_wr16
    PS      ", MSI-X off"
    jmp     .cap_next
.caps_done:
    mov     edi, ebx
    call    xh_pci_on
    PS      ", command "
    movzx   ecx, ax
    PHEXD   ecx, 4
    PS      ">"
    shr     eax, 16
    PHEXD   eax, 4
    ; the register BAR: the first memory BAR (the 8168: BAR0 is its I/O ports, BAR2 its registers; the e1000: BAR0)
    mov     r12d, 0x10
.bar:
    cmp     r12d, 0x28
    jae     .nobar
    mov     edi, ebx
    mov     esi, r12d
    call    xpci_rd32
    test    eax, 1
    jz      .mem
    add     r12d, 4
    jmp     .bar
.mem:
    mov     r13d, eax
    and     r13d, ~0xf
    and     eax, 6
    cmp     eax, 4
    jne     .bar32
    lea     esi, [r12 + 4]
    call    xpci_rd32
    shl     rax, 32
    or      r13, rax
.bar32:
    PS      ", registers (BAR"
    lea     eax, [r12 - 0x10]
    shr     eax, 2
    PDECD   eax
    PS      ") at "
    PHEX    r13, 10
    mov     rax, r13
    jmp     .r
.nobar:
    xor     eax, eax
.r:
    pop     r13
    pop     r12
    ret

; nt_chip() -> eax = 1: the chip is up behind the seam (said); 0: none or it failed (said)
nt_chip:
    push    rbx
    push    r12
    COLOR   C_HEAD
    PS      "network (QUEUES LA103): the chip"
    NL
    COLOR   C_TEXT
    cmp     byte [rel g_hosted], 0
    je      .scan
    ; hosted: the loader holds the chip through VFIO (PCI set up there; the image in its IOMMU domain)
    mov     rbx, [r15 + PB_NET_BAR]
    test    rbx, rbx
    jz      .nochip_h
    mov     eax, [r15 + PB_NET_ID]
    mov     [rel nt_id], eax
    mov     dword [rel nt_kind], NT_KIND_E1000
    cmp     eax, 0x816810ec
    jne     .h1
    mov     dword [rel nt_kind], NT_KIND_R8168
.h1:
    PS      "  "
    mov     eax, [r15 + PB_NET_BDF]
    call    pr_bdf
    PS      " "
    movzx   eax, word [rel nt_id]
    PHEXD   eax, 4
    PS      ":"
    movzx   eax, word [rel nt_id + 2]
    PHEXD   eax, 4
    PS      " (hosted: the loader's VFIO; PCI set up there), registers mapped at "
    PHEX    rbx, 12
    NL
    mov     r12, rbx
    jmp     .drv
.scan:
    call    nt_find
    cmp     eax, -1
    jne     .pci
    COLOR   C_BAD
    PS      "  no supported network chip (Realtek 10ec:8168, Intel e1000) on any PCI bus"
    NL
    COLOR   C_TEXT
    xor     eax, eax
    jmp     .r
.pci:
    mov     ebx, eax
    mov     [rel nt_bdf], eax
    PS      "  "
    call    pr_bdf
    PS      " "
    movzx   eax, word [rel nt_id]
    PHEXD   eax, 4
    PS      ":"
    movzx   eax, word [rel nt_id + 2]
    PHEXD   eax, 4
    call    nt_pci
    NL
    test    rax, rax
    jz      .nobar
    mov     r12, rax
    mov     rcx, 0x100000000                    ; above 4 GiB and the layer pruned the map: mapped here (uncached)
    cmp     rax, rcx
    jb      .drv
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      .drv                                ; without the layer the map below 512 GiB is whole
    mov     rdi, r12
    mov     rsi, r12
    mov     edx, 0x10000
    mov     ecx, ATTR_UC
    call    pt_map
    test    rax, rax
    jnz     .nomap
.drv:
    cmp     dword [rel nt_kind], NT_KIND_R8168
    jne     .e1000
    lea     rdx, [rel net_ops_table]
    lea     rax, [rel r8_init]
    mov     [rdx + NET_OPS_INIT], rax
    lea     rax, [rel r8_rx_poll]
    mov     [rdx + NET_OPS_RX_POLL], rax
    lea     rax, [rel r8_tx_send]
    mov     [rdx + NET_OPS_TX_SEND], rax
    lea     rax, [rel r8_get_mac]
    mov     [rdx + NET_OPS_GET_MAC], rax
    lea     rax, [rel r8_link_status]
    mov     [rdx + NET_OPS_LINK_STATUS], rax
    mov     rbx, r12
    call    r8_init
    jmp     .done
.e1000:
    ; upstream's e1000 driver takes its NIC from upstream's PCI list: one entry, this chip
    lea     rdx, [rel pci_list]
    mov     eax, [rel nt_id]
    mov     [rdx + 4], eax
    mov     [rdx + 8], r12
    mov     dword [rel pci_count], 1
    mov     qword [rel net_ecam], 0             ; PCI was set up above (or by the loader)
    mov     word [rel timer_port], 0
    call    e1000_init                          ; fills net_ops_table with its own calls
    test    eax, eax
    jz      .done
    PS      "  e1000 (upstream's driver): reset, rings of 128 + 32 buffers at "
    lea     rax, [rel net_rx_ring]
    PHEX    rax, 10
    NL
    mov     eax, 1
.done:
    test    eax, eax
    jz      .r
    PS      "  MAC "
    lea     rdi, [rel net_fmt_buf]
    lea     rsi, [rel net_mac]
    call    net_fmt_mac
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    NL
    mov     eax, 1
    jmp     .r
.nochip_h:
    COLOR   C_BAD
    PS      "  hosted without the loader's chip (own_load --net-dev <bdf>)"
    jmp     .fail
.nobar:
    COLOR   C_BAD
    PS      "  the chip has no memory BAR"
    jmp     .fail
.nomap:
    COLOR   C_BAD
    PS      "  its registers could not be mapped (no RAM for a page table)"
.fail:
    NL
    COLOR   C_TEXT
    xor     eax, eax
.r:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; nt_up(): the chip, the link, an address (said); eax = 1 when the chip is up (the address may come later)
; ============================================================================
nt_up:
    push    rbx
    call    now
    mov     [rel net_tsc_base], rax
    mov     [rel nt_t0], rax
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     [rel net_tsc_per_ms], rax
    mov     byte [rel net_up], 0
    mov     byte [rel net_dhcp_ok], 0
    mov     byte [rel net_in_infer], 1          ; upstream's HTTP dispatch never runs
    mov     dword [rel net_ip], 0
    mov     dword [rel net_mask], 0
    mov     dword [rel net_gw], 0
    mov     word [rel net_ip_id], 1
    lea     rdi, [rel net_arp_table]
    xor     eax, eax
    mov     ecx, (ARP_TABLE_SIZE * ARP_ENTRY_SIZE) / 8
    rep     stosq
    call    nt_chip
    test    eax, eax
    jz      .r
    call    net_tcp_init
    mov     byte [rel net_up], 1
    mov     byte [rel nt_chip_up], 1
    ; the link: autonegotiation takes about 3 s after the PHY's reset
    COLOR   C_TEXT
    PS      "  the link: "
    call    now
    mov     rbx, rax
.lw:
    call    net_link_status
    test    eax, eax
    jnz     .link
    call    now
    sub     rax, rbx
    mov     rcx, [rel g_tsc_hz]
    imul    rcx, rcx, 6                         ; 6 s
    cmp     rax, rcx
    jae     .nolink
    mov     ecx, 20
    call    delay_ms
    jmp     .lw
.link:
    mov     byte [rel nt_link], 1
    call    nt_say_link
    NL
    call    nt_acquire
    jmp     .ok
.nolink:
    mov     byte [rel nt_link], 0
    COLOR   C_WARN
    PS      "none yet (no cable, or nothing at its other end): the address is asked for when a link comes up"
    NL
    COLOR   C_TEXT
.ok:
    mov     eax, 1
.r:
    pop     rbx
    ret

; nt_say_link(): "up, 1000 Mbit/s full duplex" (after the link came up)
nt_say_link:
    PS      "up"
    cmp     dword [rel nt_kind], NT_KIND_R8168
    jne     .r
    call    r8_speed
    test    eax, eax
    jz      .r
    PS      ", "
    PDECD   eax
    PS      " Mbit/s "
    test    edx, edx
    jz      .half
    PS      "full duplex"
    jmp     .r
.half:
    PS      "half duplex"
.r:
    ret

; nt_link_watch(): every half second while the program waits for a line: a link that went down is said; one that
; came back asks for an address again
nt_link_watch:
    call    now
    mov     rdx, rax
    sub     rax, [rel nt_t_link]
    mov     rcx, [rel g_tsc_hz]
    shr     rcx, 1
    cmp     rax, rcx
    jb      .r
    mov     [rel nt_t_link], rdx
    call    net_link_status
    cmp     al, [rel nt_link]
    je      .r
    mov     [rel nt_link], al
    test    eax, eax
    jz      .down
    COLOR   C_HEAD
    PS      "network: the link is "
    call    nt_say_link
    NL
    COLOR   C_TEXT
    jmp     nt_acquire
.down:
    COLOR   C_WARN
    PS      "network: the link went down (the cable?); the address is asked for again when it comes back"
    NL
    COLOR   C_TEXT
.r:
    ret

; ============================================================================
; nt_acquire(): an address. eax = 1: a lease (nt_mode 1) or our own on a cable with no DHCP server (nt_mode 2); 0: none
; ============================================================================
nt_acquire:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     byte [rel nt_mode], 0
    mov     byte [rel nt_serving], 0
    mov     byte [rel nt_other_server], 0
    mov     byte [rel nt_dhcp_seen], 0
    mov     byte [rel nt_peer_set], 0
    mov     byte [rel nt_req_pending], 0
    mov     byte [rel nt_said_other], 0
    mov     byte [rel nt_said_stranger], 0
    mov     dword [rel net_ip], 0
    mov     dword [rel net_mask], 0
    mov     dword [rel net_gw], 0
    mov     byte [rel net_dhcp_ok], 0
    mov     eax, [r15 + PB_NET_WAIT]
    test    eax, eax
    jnz     .w
    mov     eax, 6
.w:
    imul    r14d, eax, 1000                     ; ms the client waits before serving
    COLOR   C_TEXT
    PS      "  DHCP: asking for an address (DISCOVER, "
    mov     eax, r14d
    xor     edx, edx
    mov     ecx, 1000
    div     ecx
    PDECD   eax
    PS      " s for a server to answer) ..."
    ; upstream's client (udp_dhcp.inc), without its fixed fallback address
    rdtsc
    xor     eax, [rel net_mac + 2]
    xor     eax, 0x4c413033                     ; "30AL"
    mov     [rel dhcp_xid], eax
    mov     dword [rel dhcp_offered_ip], 0
    mov     dword [rel dhcp_server_ip], 0
    mov     dword [rel dhcp_offered_mask], NET_STATIC_MASK
    mov     dword [rel dhcp_offered_gw], 0
    mov     byte [rel dhcp_state], DHCP_STATE_DISCOVER
    mov     byte [rel dhcp_bcast], 0
    mov     edi, 1
    call    net_dhcp_send_msg
    call    net_now_ms
    mov     r12, rax                            ; the start
    mov     r13, rax                            ; the last sent
.loop:
    call    net_poll_rx_only
    cmp     byte [rel dhcp_state], DHCP_STATE_BOUND
    je      .bound
    call    net_now_ms
    mov     rbx, rax
    sub     rbx, r12
    mov     ecx, r14d
    cmp     byte [rel nt_dhcp_seen], 0
    je      .lim
    mov     ecx, 30000                          ; a server answered: keep asking it (never serve), 30 s at most
.lim:
    cmp     rbx, rcx
    jae     .timeout
    mov     rbx, rax
    sub     rbx, r13
    cmp     byte [rel dhcp_state], DHCP_STATE_REQUEST
    je      .req
    cmp     rbx, 1800                           ; DISCOVER again every 1.8 s, the broadcast flag alternating
    jb      .spin
    mov     r13, rax
    xor     byte [rel dhcp_bcast], 1
    mov     edi, 1
    call    net_dhcp_send_msg
    jmp     .spin
.req:
    cmp     rbx, 900                            ; REQUEST again every 0.9 s
    jb      .spin
    mov     r13, rax
    xor     byte [rel dhcp_bcast], 1
    mov     edi, 3
    call    net_dhcp_send_msg
.spin:
    mov     ecx, 500
.sp:
    pause
    dec     ecx
    jnz     .sp
    jmp     .loop
.bound:
    call    net_arp_announce
    mov     byte [rel nt_mode], 1
    call    net_now_ms
    sub     rax, r12
    PS      " a lease after "
    PDEC    rax
    PS      " ms"
    NL
    call    nt_show_addr
    call    nt_ping_gw
    mov     eax, 1
    jmp     .r
.timeout:
    mov     byte [rel dhcp_state], DHCP_STATE_IDLE
    cmp     byte [rel nt_dhcp_seen], 0
    je      .none
    COLOR   C_BAD
    PS      " a DHCP server ("
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel nt_dhcp_srv]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      ") answered but gave no lease in 30 s: no address (the program does not serve one where a server is)"
    NL
    COLOR   C_TEXT
    xor     eax, eax
    jmp     .r
.none:
    test    dword [r15 + PB_NET_FLAGS], NETF_NO_SERVE
    jz      .serve
    COLOR   C_BAD
    PS      " no DHCP server answered; serving an address is off for this run (--net-no-serve): no address"
    NL
    COLOR   C_TEXT
    xor     eax, eax
    jmp     .r
.serve:
    PS      " no DHCP server answered: this cable has none (a laptop straight on it?), so the program serves one"
    NL
    mov     dword [rel net_ip], NT_SRV_IP
    mov     dword [rel net_mask], NT_MASK
    mov     dword [rel net_gw], 0
    mov     byte [rel nt_serving], 1
    mov     byte [rel nt_mode], 2
    call    net_arp_announce
    call    nt_show_addr
    mov     eax, 1
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; nt_show_addr(): the address, the mode and the port, in large letters too
nt_show_addr:
    COLOR   C_OK
    PS      "network: address "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel net_ip]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      "/24, TCP port 8080"
    cmp     byte [rel nt_mode], 1
    jne     .srv
    PS      " (a DHCP lease from "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel dhcp_server_ip]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      "; gateway "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel net_gw]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      ")"
    jmp     .nl
.srv:
    PS      " (no DHCP server on this cable: 10.106.6.2 goes to the first computer that asks; no gateway)"
.nl:
    NL
    PS      "  from a computer on this network: ping "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel net_ip]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      " ; nc "
    call    pr_str
    PS      " 8080"
    NL
    ; the address in large letters: "10.106.6.1 8080"
    lea     rdi, [rel nt_big]
    mov     esi, [rel net_ip]
    call    net_fmt_ip
    mov     rdi, rax
    mov     dword [rdi], ' 808'
    mov     word [rdi + 4], '0'
    lea     rsi, [rel nt_big]
    mov     r9d, C_OK
    call    big_line
    cmp     byte [rel con_on], 0                ; the cursor below the large letters (big_line leaves it at their top)
    je      .nobig
    mov     eax, [rel big_s]
    shl     eax, 3                              ; their height in pixels
    mov     ecx, [rel cell_h]
    test    ecx, ecx
    jz      .nobig
    add     eax, ecx
    xor     edx, edx
    div     ecx
.rows:
    call    pr_nl
    dec     eax
    jnz     .rows
.nobig:
    COLOR   C_TEXT
    ret

; nt_ping_gw(): after a lease, the gateway pinged (PB_NET_PINGS times, 3 by default): its ARP reply and its echo replies
nt_ping_gw:
    push    rbx
    push    r12
    mov     edi, [rel net_gw]
    test    edi, edi
    jz      .r
    mov     r12d, [r15 + PB_NET_PINGS]
    test    r12d, r12d
    jnz     .n
    mov     r12d, 3
.n:
    PS      "  the gateway: "
    xor     ebx, ebx
.one:
    cmp     ebx, r12d
    jae     .done
    inc     ebx
    mov     [rel nt_ping_seq], ebx
    mov     byte [rel nt_ping_got], 0
    call    now
    mov     [rel nt_ping_t0], rax
    mov     edi, [rel net_gw]
    call    nt_ping_send
    test    eax, eax
    jz      .noarp
.wait:
    call    net_poll_rx_only
    cmp     byte [rel nt_ping_got], 0
    jne     .got
    call    now
    sub     rax, [rel nt_ping_t0]
    cmp     rax, [rel g_tsc_hz]                 ; 1 s
    jb      .wait
    PS      "no reply; "
    jmp     .one
.got:
    inc     dword [rel nt_n_gw_ok]
    PS      "reply "
    PDECD   ebx
    PS      " in "
    mov     rax, [rel nt_ping_t1]
    sub     rax, [rel nt_ping_t0]
    call    pr_ms
    PS      "; "
    mov     ecx, 200                            ; a pause between pings
    call    delay_ms
    jmp     .one
.noarp:
    PS      "no answer to ARP (its MAC address unknown); "
.done:
    PDECD   [rel nt_n_gw_ok]
    PS      " of "
    PDECD   r12d
    PS      " echo replies"
    NL
.r:
    pop     r12
    pop     rbx
    ret

; nt_ping_send(edi = address) -> eax = 1 sent (its MAC address resolved by ARP), 0 not
nt_ping_send:
    lea     rdx, [rel nt_icmp_out]
    mov     byte [rdx], 8
    mov     byte [rdx + 1], 0
    mov     word [rdx + 2], 0
    mov     word [rdx + 4], NT_PING_ID
    mov     eax, [rel nt_ping_seq]
    rol     ax, 8
    mov     [rdx + 6], ax
    push    rdi
    lea     rdi, [rdx + 8]
    lea     rsi, [rel s_nt_ping]
    mov     ecx, 32
    rep     movsb
    lea     rdi, [rel nt_icmp_out]
    mov     esi, 40
    call    net_cksum
    lea     rdx, [rel nt_icmp_out]
    mov     [rdx + 2], ax
    pop     rdi
    mov     esi, IP_PROTO_ICMP
    mov     ecx, 40
    xor     r8d, r8d
    jmp     net_ipv4_send

; ============================================================================
; the DHCP server (only on a cable where no other server answered; nt_tap keeps the request, this answers it)
; ============================================================================
nt_service:
    cmp     byte [rel nt_other_server], 0
    je      .req0
    cmp     byte [rel nt_serving], 0
    je      .req0
    mov     byte [rel nt_serving], 0            ; another server answers here: ours stops for good
    mov     byte [rel nt_req_pending], 0
    COLOR   C_WARN
    PS      "network: another DHCP server ("
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel nt_dhcp_srv]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      ") answers on this cable: the program stops serving addresses"
    NL
    COLOR   C_TEXT
.req0:
    cmp     byte [rel nt_req_pending], 0
    je      .r0
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     byte [rel nt_req_pending], 0
    cmp     byte [rel nt_serving], 0
    je      .done
    lea     rbx, [rel nt_req]
    mov     r12d, [rel nt_req_len]
    cmp     r12d, 240
    jb      .done
    cmp     byte [rbx], 1                       ; BOOTREQUEST, Ethernet, 6-byte addresses, the magic cookie
    jne     .done
    cmp     word [rbx + 1], 0x0601
    jne     .done
    cmp     dword [rbx + 236], DHCP_MAGIC_LE
    jne     .done
    ; its options: 53 the message type, 50 the address asked for, 54 the server chosen, 12 its name
    xor     r13d, r13d                          ; the type
    xor     r14d, r14d                          ; the address asked for
    mov     dword [rel nt_req_sid], 0
    mov     byte [rel nt_req_name], 0
    mov     ecx, 240
.opt:
    cmp     ecx, r12d
    jae     .opt_done
    movzx   eax, byte [rbx + rcx]
    cmp     eax, 0
    je      .pad
    cmp     eax, 255
    je      .opt_done
    lea     edx, [ecx + 2]
    cmp     edx, r12d
    ja      .opt_done
    movzx   r8d, byte [rbx + rcx + 1]
    add     edx, r8d
    cmp     edx, r12d
    ja      .opt_done
    cmp     eax, 53
    jne     .o50
    movzx   r13d, byte [rbx + rcx + 2]
    jmp     .onext
.o50:
    cmp     eax, 50
    jne     .o54
    cmp     r8d, 4
    jb      .onext
    mov     r14d, [rbx + rcx + 2]
    jmp     .onext
.o54:
    cmp     eax, 54
    jne     .o12
    cmp     r8d, 4
    jb      .onext
    mov     eax, [rbx + rcx + 2]
    mov     [rel nt_req_sid], eax
    jmp     .onext
.o12:
    cmp     eax, 12
    jne     .onext
    push    rcx
    push    rsi
    push    rdi
    cmp     r8d, 31
    jbe     .nl_ok
    mov     r8d, 31
.nl_ok:
    lea     rsi, [rbx + rcx + 2]
    lea     rdi, [rel nt_req_name]
    mov     ecx, r8d
    rep     movsb
    mov     byte [rdi], 0
    pop     rdi
    pop     rsi
    pop     rcx
.onext:
    mov     ecx, edx
    jmp     .opt
.pad:
    inc     ecx
    jmp     .opt
.opt_done:
    test    r14d, r14d
    jnz     .asked
    mov     r14d, [rbx + 12]                    ; ciaddr (a renewal)
.asked:
    ; one computer only: the first that asks
    cmp     byte [rel nt_peer_set], 0
    je      .any
    mov     eax, [rbx + 28]
    cmp     eax, [rel nt_peer_mac]
    jne     .stranger
    mov     ax, [rbx + 32]
    cmp     ax, [rel nt_peer_mac + 4]
    jne     .stranger
.any:
    cmp     r13d, 1
    je      .discover
    cmp     r13d, 3
    je      .request
    cmp     r13d, 4
    je      .decline
    cmp     r13d, 7
    je      .release
    jmp     .done
.discover:
    call    nt_peer_take
    mov     edi, 2                              ; OFFER
    call    nt_dhcp_reply
    COLOR   C_HEAD
    PS      "network: DHCP: offered 10.106.6.2 to "
    call    nt_say_peer
    NL
    COLOR   C_TEXT
    jmp     .done
.request:
    mov     eax, [rel nt_req_sid]
    test    eax, eax
    jz      .req_ours
    cmp     eax, NT_SRV_IP
    je      .req_ours
    mov     [rel nt_dhcp_srv], eax              ; it chose another server: one is there (stopped on the next round)
    mov     byte [rel nt_other_server], 1
    jmp     .done
.req_ours:
    cmp     r14d, NT_PEER_IP
    jne     .nak
    call    nt_peer_take
    mov     edi, 5                              ; ACK
    call    nt_dhcp_reply
    inc     dword [rel nt_n_acks]
    COLOR   C_OK
    PS      "network: DHCP: 10.106.6.2 acknowledged to "
    call    nt_say_peer
    PS      ": it has its address; now: ping 10.106.6.1, nc 10.106.6.1 8080"
    NL
    COLOR   C_TEXT
    jmp     .done
.nak:
    mov     edi, 6                              ; NAK: it asks again from the start
    call    nt_dhcp_reply
    COLOR   C_DIM
    PS      "network: DHCP: refused "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, r14d
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      " (another network's address, remembered): it will ask again"
    NL
    COLOR   C_TEXT
    jmp     .done
.decline:
    COLOR   C_WARN
    PS      "network: DHCP: the computer declined 10.106.6.2 (it found it in use)"
    NL
    COLOR   C_TEXT
    jmp     .done
.release:
    PS      "network: DHCP: the computer released its address"
    NL
    jmp     .done
.stranger:
    cmp     byte [rel nt_said_stranger], 0
    jne     .done
    mov     byte [rel nt_said_stranger], 1
    COLOR   C_WARN
    PS      "network: DHCP: a second computer asked; only the first one is served"
    NL
    COLOR   C_TEXT
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.r0:
    ret

; nt_peer_take(): the request's client is the peer
nt_peer_take:
    lea     rax, [rel nt_req]
    mov     ecx, [rax + 28]
    mov     [rel nt_peer_mac], ecx
    mov     cx, [rax + 32]
    mov     [rel nt_peer_mac + 4], cx
    mov     byte [rel nt_peer_set], 1
    ret

; nt_say_peer(): "aa:bb:cc:dd:ee:ff (its name)"
nt_say_peer:
    push    rsi
    push    rdi
    lea     rdi, [rel net_fmt_buf]
    lea     rsi, [rel nt_peer_mac]
    call    net_fmt_mac
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    cmp     byte [rel nt_req_name], 0
    je      .r
    PS      " ("
    lea     rsi, [rel nt_req_name]
    call    pr_str
    PS      ")"
.r:
    pop     rdi
    pop     rsi
    ret

; nt_dhcp_reply(edi = 2 OFFER, 5 ACK, 6 NAK): to the request in nt_req
nt_dhcp_reply:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    lea     rbx, [rel nt_dhcp_out]
    lea     r13, [rel nt_req]
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, 320 / 8
    rep     stosq
    mov     dword [rbx], 0x00060102             ; BOOTREPLY, Ethernet, 6, 0 hops
    mov     eax, [r13 + 4]
    mov     [rbx + 4], eax                      ; its xid
    mov     ax, [r13 + 10]
    mov     [rbx + 10], ax                      ; its flags
    cmp     r12d, 6
    je      .addr_done
    mov     eax, [r13 + 12]
    mov     [rbx + 12], eax                     ; ciaddr
    mov     dword [rbx + 16], NT_PEER_IP        ; yiaddr
.addr_done:
    mov     eax, [r13 + 24]
    mov     [rbx + 24], eax                     ; giaddr
    lea     rsi, [r13 + 28]
    lea     rdi, [rbx + 28]
    mov     ecx, 16
    rep     movsb                               ; chaddr
    mov     dword [rbx + 236], DHCP_MAGIC_LE
    lea     rdi, [rbx + 240]
    mov     byte [rdi], 53
    mov     byte [rdi + 1], 1
    mov     [rdi + 2], r12b
    mov     byte [rdi + 3], 54
    mov     byte [rdi + 4], 4
    mov     dword [rdi + 5], NT_SRV_IP
    add     rdi, 9
    cmp     r12d, 6
    je      .end
    mov     byte [rdi], 51                      ; the lease: an hour (the laptop renews it with us)
    mov     byte [rdi + 1], 4
    mov     eax, NT_LEASE
    bswap   eax
    mov     [rdi + 2], eax
    mov     byte [rdi + 6], 58                  ; T1
    mov     byte [rdi + 7], 4
    mov     eax, NT_LEASE / 2
    bswap   eax
    mov     [rdi + 8], eax
    mov     byte [rdi + 12], 59                 ; T2
    mov     byte [rdi + 13], 4
    mov     eax, NT_LEASE * 7 / 8
    bswap   eax
    mov     [rdi + 14], eax
    mov     byte [rdi + 18], 1                  ; the subnet mask; no router, no DNS
    mov     byte [rdi + 19], 4
    mov     dword [rdi + 20], NT_MASK
    add     rdi, 24
.end:
    mov     byte [rdi], 255
    ; where to: a NAK and a broadcast-flagged request to everyone; a renewal (ciaddr) to its address; else to its MAC
    ; address at the address offered
    lea     r9, [rel k_eth_bcast]
    mov     edi, 0xffffffff
    cmp     r12d, 6
    je      .send
    test    byte [r13 + 10], 0x80
    jnz     .send
    lea     r9, [r13 + 28]
    mov     edi, [r13 + 12]
    test    edi, edi
    jnz     .send
    mov     edi, NT_PEER_IP
.send:
    mov     esi, DHCP_PORT_SERVER
    mov     edx, DHCP_PORT_CLIENT
    mov     rcx, rbx
    mov     r8d, 300
    call    net_udp_send
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; the console on TCP port 8080
; ============================================================================
; nt_poll(): frames in (ARP, ICMP, DHCP, TCP), the DHCP server, TCP's timers, the console's connection
nt_poll:
    push    rbx
    push    r12
    call    net_poll_rx_only
    call    nt_service
    ; an idle connection stays (upstream closes an empty connection after 10 s: a browser's spare one; here it is a
    ; person at nc thinking)
    call    net_now_ms
    lea     rbx, [rel net_tcp_conns]
    xor     ecx, ecx
.keep:
    movzx   edx, byte [rbx + TCB_STATE]
    cmp     edx, TCP_ESTABLISHED
    je      .k1
    cmp     edx, TCP_CLOSE_WAIT
    jne     .kn
.k1:
    mov     [rbx + TCB_LAST_MS], eax
.kn:
    add     rbx, TCP_TCB_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONNS
    jb      .keep
    call    net_tcp_tick
    ; a new connection becomes the console
    lea     rbx, [rel net_tcp_conns]
    xor     r12d, r12d
.new:
    cmp     byte [rbx + TCB_STATE], TCP_ESTABLISHED
    jne     .nn
    test    byte [rbx + TCB_FLAGS], NT_TCB_SEEN
    jnz     .nn
    or      byte [rbx + TCB_FLAGS], NT_TCB_SEEN | TCB_F_HTTP_DONE
    mov     rdi, rbx
    call    nt_take_console
.nn:
    add     rbx, TCP_TCB_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONNS
    jb      .new
    ; the console's own connection
    mov     rbx, [rel nt_con]
    test    rbx, rbx
    jz      .r
    call    nt_con_alive
    test    eax, eax
    jz      .gone
    cmp     byte [rbx + TCB_STATE], TCP_CLOSE_WAIT
    jne     .r
    cmp     dword [rbx + TCB_RX_LEN], 0         ; it said its last: closed when every line is read
    jne     .r
    mov     rdi, rbx
    call    tcp_flush_and_close
.gone:
    mov     qword [rel nt_con], 0
    inc     dword [rel nt_n_drop]               ; LA100: the chat takes it as Ctrl-C during a reply
    COLOR   C_DIM
    PS      "network: the console's connection closed (a new one carries on)"
    NL
    COLOR   C_TEXT
.r:
    pop     r12
    pop     rbx
    ret

; nt_con_alive(rbx = the console's TCB) -> eax = 1 still the same connection, established or closing from its side
nt_con_alive:
    xor     eax, eax
    movzx   ecx, byte [rbx + TCB_STATE]
    cmp     ecx, TCP_ESTABLISHED
    je      .same
    cmp     ecx, TCP_CLOSE_WAIT
    jne     .r
.same:
    mov     ecx, [rbx + TCB_RIP]
    cmp     ecx, [rel nt_con_ip]
    jne     .r
    movzx   ecx, word [rbx + TCB_RPORT]
    cmp     ecx, [rel nt_con_port]
    jne     .r
    mov     eax, 1
.r:
    ret

; nt_take_console(rdi = a new connection's TCB)
nt_take_console:
    push    rbx
    push    r12
    mov     r12, rdi
    mov     rbx, [rel nt_con]
    test    rbx, rbx
    jz      .take
    cmp     rbx, r12
    je      .take
    call    nt_con_alive
    test    eax, eax
    jz      .take
    mov     rdi, rbx                            ; the older one is told and closed
    lea     rsi, [rel s_nt_bye]
    mov     edx, s_nt_bye_n
    call    tcp_send
    mov     rdi, rbx
    call    tcp_flush_and_close
.take:
    mov     [rel nt_con], r12
    mov     eax, [r12 + TCB_RIP]
    mov     [rel nt_con_ip], eax
    movzx   eax, word [r12 + TCB_RPORT]
    mov     [rel nt_con_port], eax
    inc     dword [rel nt_n_conn]
    mov     byte [rel nt_used], 1
    COLOR   C_HEAD
    PS      "network: "
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel nt_con_ip]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      " port "
    PDECD   [rel nt_con_port]
    PS      " connected: the console (connection "
    PDECD   [rel nt_n_conn]
    PS      ")"
    NL
    COLOR   C_TEXT
    ; its greeting, then the program's unfinished line (its prompt), so the person sees where it stands
    mov     rdi, r12
    lea     rsi, [rel s_nt_hello]
    mov     edx, s_nt_hello_n
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jnz     .h
    lea     rsi, [rel s_nt_hello_echo]
    mov     edx, s_nt_hello_echo_n
.h:
    call    tcp_send
    mov     edx, [rel nt_tail_n]
    test    edx, edx
    jz      .r
    mov     rdi, r12
    lea     rsi, [rel nt_tail]
    call    tcp_send
.r:
    pop     r12
    pop     rbx
    ret

; netc_read(rsi = buffer, rdx = bytes) -> rax: the next line from the console (at most rdx bytes of it; the rest with
; the next reads), 0 at the end of input (a line holding only Ctrl-D; standalone: also when its time is up); blocks
; until a line comes. Every register but rax kept.
netc_read:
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
    mov     r12, rsi
    mov     r13, rdx
    xor     eax, eax
    test    r13, r13
    jz      .ret
    mov     byte [rel nt_used], 1
    cmp     byte [rel nt_chip_up], 0
    je      .ret                                ; no chip: the end of input
.have:
    cmp     byte [rel nt_eof], 0                ; LA100: the end of input that netc_ready saw
    je      .have1
    mov     byte [rel nt_eof], 0
    jmp     .eof
.have1:
    mov     ecx, [rel nt_llen]
    sub     ecx, [rel nt_lpos]
    jbe     .wait
    cmp     rcx, r13
    jbe     .cp
    mov     rcx, r13
.cp:
    mov     eax, ecx
    mov     edx, [rel nt_lpos]
    lea     rsi, [rel nt_line]
    add     rsi, rdx
    mov     rdi, r12
    rep     movsb
    add     [rel nt_lpos], eax
    jmp     .ret
.wait:
    call    nt_poll
    call    nt_line_take                        ; -> eax: 1 a line in nt_line, 2 the end of input, 3 Ctrl-C alone
    cmp     eax, 1                              ;   (dropped here: counted for the layer), 0 none yet
    je      .have
    cmp     eax, 2
    je      .eof
    ; while waiting: the link, the cards' temperature (the layer's stop), the standalone run's time
    call    nt_link_watch
    test    dword [r15 + PB_FLAGS], OWN_F_REPLY
    jz      .time
    call    temp_watch
    jmp     .p
.time:
    mov     eax, [r15 + PB_NET_SECS]
    test    eax, eax
    jz      .p
    call    now
    sub     rax, [rel nt_t0]
    xor     edx, edx
    div     qword [rel g_tsc_hz]
    cmp     eax, [r15 + PB_NET_SECS]
    jb      .p
    mov     byte [rel nt_time_up], 1
    jmp     .eof
.p:
    pause
    jmp     .wait
.eof:
    xor     eax, eax
.ret:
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

; netc_ready() -> eax = 1: netc_read has a line to give at once, or the end of input (or no chip: the end at once);
; 0: not yet. One look at the network (frames, the console's connection, the link); a Ctrl-C line is counted and
; dropped (LA100: the chat's ppoll and its Ctrl-C between passes). Every register but rax kept.
netc_ready:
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
    mov     byte [rel nt_used], 1
    mov     eax, 1
    cmp     byte [rel nt_chip_up], 0
    je      .r
    call    nt_poll                             ; first: frames, a dropped connection, a new one
    mov     eax, 1
    cmp     byte [rel nt_eof], 0
    jne     .r
    mov     ecx, [rel nt_llen]
    cmp     ecx, [rel nt_lpos]
    ja      .r
    call    nt_line_take
    cmp     eax, 1
    je      .r
    cmp     eax, 2
    jne     .none
    mov     byte [rel nt_eof], 1
    mov     eax, 1
    jmp     .r
.none:
    call    nt_link_watch
    xor     eax, eax
.r:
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
    ret

; nt_line_take() -> eax = 1: a line from the console's receive buffer is in nt_line (its "\r\n" made "\n"; shown on
; the screen and kept for the end screen), 2: the end of input (Ctrl-D alone), 3: a line holding only Ctrl-C (0x03;
; counted in nt_n_intr, not handed over: LA100), 0: no whole line yet
nt_line_take:
    push    rbx
    push    r12
    push    r13
    xor     eax, eax
    mov     rbx, [rel nt_con]
    test    rbx, rbx
    jz      .r
    mov     r12d, [rbx + TCB_RX_LEN]
    test    r12d, r12d
    jz      .r
    mov     rsi, [rbx + TCB_RX_PTR]
    xor     ecx, ecx
.find:
    cmp     ecx, r12d
    jae     .nonl
    cmp     byte [rsi + rcx], 10
    je      .nlf
    inc     ecx
    jmp     .find
.nonl:
    ; no newline: a whole line only when the buffer is full, the line is too long, or its sender closed
    cmp     byte [rbx + TCB_STATE], TCP_CLOSE_WAIT
    je      .all
    cmp     r12d, NT_LINE - 1
    jb      .r
.all:
    mov     r13d, r12d                          ; bytes taken from the buffer
    cmp     r13d, NT_LINE - 1
    jbe     .a1
    mov     r13d, NT_LINE - 1
.a1:
    mov     ecx, r13d
    jmp     .copy
.nlf:
    lea     r13d, [ecx + 1]                     ; taken, with its newline
    cmp     r13d, NT_LINE - 1
    jbe     .copy
    mov     r13d, NT_LINE - 1
    mov     ecx, r13d
.copy:
    ; ecx = the line's bytes without its newline
    push    rcx
    lea     rdi, [rel nt_line]
    rep     movsb
    pop     rcx
    lea     rdi, [rel nt_line]
    test    ecx, ecx
    jz      .cr_done
    cmp     byte [rdi + rcx - 1], 13
    jne     .cr_done
    dec     ecx
.cr_done:
    mov     byte [rdi + rcx], 10
    lea     eax, [ecx + 1]
    mov     [rel nt_llen], eax
    mov     dword [rel nt_lpos], 0
    ; the bytes taken leave the receive buffer
    mov     rdi, [rbx + TCB_RX_PTR]
    lea     rsi, [rdi + r13]
    mov     edx, r12d
    sub     edx, r13d
    mov     [rbx + TCB_RX_LEN], edx
    push    rcx
    mov     ecx, edx
    rep     movsb
    pop     rcx
    mov     eax, TCP_RX_BUF_CAP                 ; its window was nearly shut: tell the sender it is open again
    sub     eax, r12d
    cmp     eax, 2 * TCP_MSS
    jae     .win_ok
    push    rcx
    mov     rdi, rbx
    mov     esi, TCP_ACK
    mov     edx, [rbx + TCB_SND_NXT]
    call    tcp_send_ctrl
    pop     rcx
.win_ok:
    ; Ctrl-D alone: the end of input
    cmp     ecx, 1
    jne     .line
    cmp     byte [rel nt_line], 4
    jne     .line
    mov     dword [rel nt_llen], 0
    COLOR   C_DIM
    PS      "network: ^D from the console: the end of input"
    NL
    COLOR   C_TEXT
    mov     eax, 2
    jmp     .r
.line:
    cmp     ecx, 1                              ; LA100: Ctrl-C alone (nc: Ctrl-V Ctrl-C Enter)
    jne     .line1
    cmp     byte [rel nt_line], 3
    jne     .line1
    mov     dword [rel nt_llen], 0
    inc     dword [rel nt_n_intr]
    COLOR   C_DIM
    PS      "network: ^C from the console"
    NL
    COLOR   C_TEXT
    mov     eax, 3
    jmp     .r
.line1:
    inc     dword [rel nt_n_lines]
    mov     eax, [rel nt_llen]
    add     [rel nt_n_bytes], eax
    ; on the screen as typed (white after a light-blue mark) and into the layer's copy of the program's output
    COLOR   C_HEAD
    PS      "net> "
    COLOR   C_TEXT
    lea     rsi, [rel nt_line]
    mov     ecx, [rel nt_llen]
.show:
    lodsb
    cmp     al, 32
    jae     .sh
    cmp     al, 10
    je      .sh
    mov     al, '?'                             ; control characters as ?
.sh:
    call    put_char
    dec     ecx
    jnz     .show
    lea     rsi, [rel nt_line]
    mov     ecx, [rel nt_llen]
    mov     rdx, [rel cap_len]
.cap:
    cmp     rdx, CAP_SIZE
    jae     .cap_done
    lodsb
    lea     rdi, [rel cap_buf]
    mov     [rdi + rdx], al
    inc     rdx
    dec     ecx
    jnz     .cap
.cap_done:
    mov     [rel cap_len], rdx
    mov     eax, 1
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; netc_write(rsi = data, rcx = bytes): the program's output to the console's connection (when one is there); its
; unfinished last line kept for the next connection. Every register kept.
netc_write:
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
    push    r12
    push    r13
    test    rcx, rcx
    jz      .r
    cmp     byte [rel nt_chip_up], 0
    je      .r
    mov     r12, rsi
    mov     r13, rcx
    ; the unfinished line: the bytes after the last newline (the last NT_TAIL of them)
    lea     rdi, [r12 + r13]
    mov     rcx, r13
.back:
    cmp     byte [rdi - 1], 10
    je      .nl
    dec     rdi
    dec     rcx
    jnz     .back
    ; no newline: appended to what is kept
    mov     eax, [rel nt_tail_n]
    jmp     .append
.nl:
    xor     eax, eax                            ; rdi = after the last newline
.append:
    lea     rcx, [r12 + r13]
    sub     rcx, rdi                            ; bytes after it
    cmp     rcx, NT_TAIL
    jbe     .a1
    lea     rdi, [r12 + r13 - NT_TAIL]
    mov     ecx, NT_TAIL
    xor     eax, eax
.a1:
    lea     edx, [eax + ecx]
    cmp     edx, NT_TAIL
    jbe     .a2
    xor     eax, eax                            ; too long together: only the new part
.a2:
    mov     rsi, rdi
    lea     rdi, [rel nt_tail]
    add     rdi, rax
    add     eax, ecx
    mov     [rel nt_tail_n], eax
    rep     movsb
    ; to the connection
    mov     rbx, [rel nt_con]
    test    rbx, rbx
    jz      .r
    call    nt_con_alive
    test    eax, eax
    jz      .r
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    call    tcp_send
    test    eax, eax
    jnz     .r
    mov     qword [rel nt_con], 0
    inc     dword [rel nt_n_drop]
    COLOR   C_DIM
    PS      "network: the console's connection stopped answering"
    NL
    COLOR   C_TEXT
.r:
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
    pop     rax
    ret

; netc_start(): the reply mode with OWN_F_NET: the chip and an address before the program starts (the address on the
; screen while the program loads); its stdin and stdout then go through the console. When the chip does not come up
; (the reason said above), OWN_F_NET is cleared: the run goes on as one without --net, its stdin the rig's USB keyboard
; and its stdout the screen (the owner, 2026-12-04, after rig 1's first switch: "skip network if wrong and allow me to
; use keyboard as a fallback")
netc_start:
    test    dword [r15 + PB_FLAGS], OWN_F_NET
    jz      .r
    call    nt_up
    cmp     byte [rel nt_chip_up], 0
    jne     .r
    and     dword [r15 + PB_FLAGS], ~OWN_F_NET
    mov     byte [rel nt_fell_back], 1
    COLOR   C_WARN
    PS      "network: the chip did not come up (said above): the program's console is the rig's keyboard and screen"
    NL
    COLOR   C_TEXT
.r:
    ret

; netc_fallback_note(): on the end screen, a line when netc_start fell back to the keyboard
netc_fallback_note:
    cmp     byte [rel nt_fell_back], 0
    je      .r
    COLOR   C_HEAD
    PS      "network (LA103): "
    COLOR   C_WARN
    PS      "the chip did not come up; the rig's keyboard was the program's console"
    NL
    COLOR   C_TEXT
.r:
    ret

; nt_down(): the chip stopped (no DMA after this)
nt_down:
    cmp     byte [rel nt_chip_up], 0
    je      .r
    mov     byte [rel nt_chip_up], 0
    mov     byte [rel net_up], 0
    cmp     dword [rel nt_kind], NT_KIND_R8168
    jne     .e1k
    jmp     r8_stop
.e1k:
    mov     rax, [rel net_bar0]
    test    rax, rax
    jz      .r
    mov     dword [rax + E1000_RCTL], 0
    mov     dword [rax + E1000_TCTL], 0
    mov     dword [rax + E1000_IMC], 0xffffffff
    mov     byte [rel net_nic_ready], 0
.r:
    ret

; nt_summary(): what the network did, one line
nt_summary:
    COLOR   C_HEAD
    PS      "network (LA103): "
    COLOR   C_TEXT
    cmp     byte [rel nt_mode], 1
    jne     .s2
    PS      "a DHCP lease, "
    jmp     .a
.s2:
    cmp     byte [rel nt_mode], 2
    jne     .s0
    PS      "its own address (served 10.106.6.2: "
    PDECD   [rel nt_n_acks]
    PS      " ACKs), "
    jmp     .a
.s0:
    PS      "no address, "
.a:
    lea     rdi, [rel net_fmt_buf]
    mov     esi, [rel net_ip]
    call    net_fmt_ip
    lea     rsi, [rel net_fmt_buf]
    call    pr_str
    PS      "; frames "
    PDEC    [rel net_rx_pkts]
    PS      " in, "
    PDEC    [rel net_tx_pkts]
    PS      " out"
    cmp     dword [rel nt_kind], NT_KIND_R8168
    jne     .c
    PS      " ("
    PDEC    [rel r8_rx_bad]
    PS      " bad, "
    PDEC    [rel r8_tx_busy]
    PS      " send timeouts)"
.c:
    PS      "; gateway echo replies "
    PDECD   [rel nt_n_gw_ok]
    PS      "; pings answered "
    PDEC    [rel nt_n_ping_in]
    PS      "; ARP requests for us "
    PDEC    [rel nt_n_arp_req]
    PS      "; TCP connections "
    PDECD   [rel nt_n_conn]
    PS      ", lines "
    PDECD   [rel nt_n_lines]
    PS      " ("
    PDECD   [rel nt_n_bytes]
    PS      " bytes)"
    NL
    ret

; netc_end_screen() -> eax: -1 when the network console was not used, else the verdict of the program that read it
; (its exit code 0 and at least one line: PASS); the summary said, the chip stopped
netc_end_screen:
    mov     eax, -1
    cmp     byte [rel nt_used], 0
    je      .r
    call    nt_summary
    push    rbx
    mov     rbx, [rel nt_con]                   ; the console told, its last bytes acknowledged, then closed
    test    rbx, rbx
    jz      .stop
    call    nt_con_alive
    test    eax, eax
    jz      .stop
    mov     rdi, rbx
    lea     rsi, [rel s_nt_ended]
    mov     edx, s_nt_ended_n
    call    tcp_send
    mov     rdi, rbx
    call    tcp_flush_and_close
.stop:
    pop     rbx
    call    nt_down
    mov     eax, 1
    cmp     dword [rel exit_code], 0
    jne     .r
    cmp     dword [rel nt_n_lines], 0
    je      .r
    xor     eax, eax
.r:
    ret

; ============================================================================
; net_main: own_load --net without a program: own.bin's own echo on the console. -> eax = the verdict (0 PASS, 1 FAIL)
; ============================================================================
net_main:
    push    rbx
    push    r12
    call    nt_up
    test    eax, eax
    jz      .verdict
    COLOR   C_HEAD
    PS      "network: own.bin's echo on TCP port 8080: each line sent comes back"
    cmp     dword [r15 + PB_NET_SECS], 0
    je      .forever
    PS      " (for "
    PDECD   [r15 + PB_NET_SECS]
    PS      " s)"
.forever:
    NL
    COLOR   C_TEXT
    lea     rsi, [rel s_nt_prompt]
    mov     ecx, s_nt_prompt_n
    call    netc_write
.loop:
    lea     rsi, [rel nt_ebuf]
    mov     edx, NT_LINE
    call    netc_read
    test    rax, rax
    jz      .end
    mov     r12, rax
    lea     rsi, [rel s_nt_echo]
    mov     ecx, s_nt_echo_n
    call    netc_write
    lea     rsi, [rel nt_ebuf]
    mov     rcx, r12
    call    netc_write
    inc     dword [rel nt_n_echo]
    lea     rsi, [rel s_nt_prompt]
    mov     ecx, s_nt_prompt_n
    call    netc_write
    jmp     .loop
.end:
    cmp     byte [rel nt_time_up], 0
    je      .verdict
    COLOR   C_DIM
    PS      "network: its time is up ("
    PDECD   [r15 + PB_NET_SECS]
    PS      " s)"
    NL
    COLOR   C_TEXT
.verdict:
    call    nt_summary
    mov     rbx, [rel nt_con]                   ; a last word to the console, then the chip stops
    test    rbx, rbx
    jz      .stop
    call    nt_con_alive
    test    eax, eax
    jz      .stop
    mov     rdi, rbx
    lea     rsi, [rel s_nt_end]
    mov     edx, s_nt_end_n
    call    tcp_send
    mov     rdi, rbx
    call    tcp_flush_and_close
.stop:
    call    nt_down
    ; PASS: an address, the gateway's replies after a lease (when it was pinged), every line answered; with
    ; NETF_EXPECT_PEER also a ping answered and a line echoed
    mov     dword [rel verdict], 1
    cmp     byte [rel nt_mode], 0
    je      .v
    cmp     byte [rel nt_mode], 1
    jne     .peer
    cmp     dword [rel net_gw], 0
    je      .peer
    cmp     dword [rel nt_n_gw_ok], 0
    je      .v
.peer:
    test    dword [r15 + PB_NET_FLAGS], NETF_EXPECT_PEER
    jz      .ok
    cmp     qword [rel nt_n_ping_in], 0
    je      .v
    cmp     dword [rel nt_n_echo], 0
    je      .v
.ok:
    mov     dword [rel verdict], 0
.v:
    COLOR   C_DIM
    PS      "network run done "
    call    now
    sub     rax, [rel t_entry]
    call    pr_ms
    PS      " after entry"
    cmp     byte [rel g_hosted], 0
    jne     .nh
    PS      "; halted: hold the power button to switch the rig off"
.nh:
    NL
    lea     rsi, [rel s_pass]
    mov     r9d, C_OK
    cmp     dword [rel verdict], 0
    je      .big
    lea     rsi, [rel s_fail]
    mov     r9d, C_BAD
.big:
    call    ser_str
    call    big_line
    mov     al, 10
    call    ser_char
    call    beep_verdict
    mov     eax, [rel verdict]
    pop     r12
    pop     rbx
    ret

s_nt_ping:          db "own.bin LA103 ping, 32 bytes...."
s_nt_hello:         db "own.bin (QUEUES LA103): this connection is the program's console: each line you send is its stdin, "
                    db "its output comes back here; a line holding only Ctrl-D (Ctrl-V Ctrl-D Enter in nc) ends its input; "
                    db "the chat (LA100): Ctrl-C in nc, or a line holding only Ctrl-C (Ctrl-V Ctrl-C Enter), stops a reply", 10
s_nt_hello_n        equ $ - s_nt_hello
s_nt_hello_echo:    db "own.bin (QUEUES LA103): no Linux on this machine; every line you send comes back", 10
s_nt_hello_echo_n   equ $ - s_nt_hello_echo
s_nt_bye:           db 10, "own.bin: a newer connection took the console; this one closes", 10
s_nt_bye_n          equ $ - s_nt_bye
s_nt_end:           db 10, "own.bin: the echo ends here; bye", 10
s_nt_end_n          equ $ - s_nt_end
s_nt_ended:         db 10, "own.bin: the program ended; this connection closes", 10
s_nt_ended_n        equ $ - s_nt_ended
s_nt_echo:          db "echo: "
s_nt_echo_n         equ $ - s_nt_echo
s_nt_prompt:        db "own> "
s_nt_prompt_n       equ $ - s_nt_prompt

; ============================================================================
; the state (own.bin's zeroed memory): upstream's (its names, as its state.inc lays them out) and ours
; ============================================================================
%macro NET_BSS 0
alignb 64
net_ops_table:      resq 6
net_ecam:           resq 1
net_bar0:           resq 1
net_name_ptr:       resq 1
net_pci_id:         resd 1
net_rx_cur:         resd 1
net_tx_cur:         resd 1
net_rx_cur_len:     resd 1
net_nic_ready:      resb 1
net_up:             resb 1
net_dhcp_ok:        resb 1
net_in_infer:       resb 1
dhcp_state:         resb 1
dhcp_bcast:         resb 1
resb 2
net_mac:            resb 8
net_ip:             resd 1
net_mask:           resd 1
net_gw:             resd 1
net_pm_last:        resd 1
net_ip_id:          resw 1
resw 1
dhcp_xid:           resd 1
dhcp_offered_ip:    resd 1
dhcp_server_ip:     resd 1
dhcp_offered_mask:  resd 1
dhcp_offered_gw:    resd 1
resd 1
net_pm_ticks:       resq 1
net_tsc_base:       resq 1
net_tsc_per_ms:     resq 1
net_rx_pkts:        resq 1
net_tx_pkts:        resq 1
http_req_count:     resq 1
pci_count:          resd 1
timer_port:         resw 1
resw 1
pci_list:           resb 64
net_fmt_buf:        resb 64
net_arp_table:      resb 16 * 16
net_tcp_conns:      resb TCP_MAX_CONNS * TCP_TCB_SIZE
net_arp_tx_buf:     resb 64
net_dhcp_buf:       resb 512
net_rx_frame_buf:   resb 2048
net_tx_frame_buf:   resb 2048
net_ip_tx_buf:      resb 2048
net_udp_tx_buf:     resb 2048
net_icmp_buf:       resb 2048
net_tcp_seg_buf:    resb 2048
alignb 4096
net_rx_ring:        resb 128 * 16
alignb 4096
net_tx_ring:        resb 32 * 16
alignb 4096
net_rx_bufs:        resb 128 * 2048
net_tx_bufs:        resb 32 * 2048
net_tcp_rx_bufs:    resb TCP_MAX_CONNS * TCP_RX_BUF_CAP
net_tcp_tx_bufs:    resb TCP_MAX_CONNS * TCP_TX_BUF_CAP
; ours
alignb 8
nt_t0:              resq 1
nt_t_link:          resq 1
nt_con:             resq 1
nt_n_ping_in:       resq 1
nt_n_arp_req:       resq 1
nt_n_arp_rep:       resq 1
nt_ping_t0:         resq 1
nt_ping_t1:         resq 1
nt_br:              resq 16
nt_kind:            resd 1
nt_id:              resd 1
nt_bdf:             resd 1
nt_nbr:             resd 1
nt_dhcp_srv:        resd 1
nt_req_len:         resd 1
nt_req_sid:         resd 1
nt_last_pinger:     resd 1
nt_ping_seq:        resd 1
nt_n_gw_ok:         resd 1
nt_n_acks:          resd 1
nt_n_conn:          resd 1
nt_n_lines:         resd 1
nt_n_bytes:         resd 1
nt_n_echo:          resd 1
nt_con_ip:          resd 1
nt_con_port:        resd 1
nt_llen:            resd 1
nt_lpos:            resd 1
nt_tail_n:          resd 1
nt_n_intr:          resd 1                      ; LA100: Ctrl-C lines from the console
nt_n_drop:          resd 1                      ; LA100: times the console's connection went away
nt_eof:             resb 1                      ; LA100: netc_ready saw the end of input; netc_read says it
nt_peer_mac:        resb 8
nt_mode:            resb 1
nt_serving:         resb 1
nt_other_server:    resb 1
nt_dhcp_seen:       resb 1
nt_peer_set:        resb 1
nt_req_pending:     resb 1
nt_said_other:      resb 1
nt_said_stranger:   resb 1
nt_link:            resb 1
nt_chip_up:         resb 1
nt_used:            resb 1
nt_fell_back:       resb 1                  ; netc_start fell back to the keyboard
nt_time_up:         resb 1
nt_ping_got:        resb 1
alignb 16
nt_req_name:        resb 40
nt_big:             resb 32
nt_icmp_out:        resb 64
nt_tail:            resb NT_TAIL + 8
nt_req:             resb NT_REQ + 8
nt_dhcp_out:        resb 336
nt_line:            resb NT_LINE + 8
nt_ebuf:            resb NT_LINE + 8
R8_BSS
%endmacro
