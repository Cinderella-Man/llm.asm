# A super simple network in our own program (LA103)

After the switch ([own_program.md](own_program.md)) only `own.bin` runs: no Linux, so none of Linux's network either.
The goal here is the smallest network that lets a laptop talk to the rig: plug a cable in, the rig gets (or gives) an
address, the laptop can `ping` it and send it lines with `nc`, and the lines reach the program running on the cards.
Upstream llm.asm already has a bare-metal network stack (Ethernet, ARP, IPv4, ICMP, UDP with a DHCP client, TCP) and an
Intel e1000 driver under a small NIC seam. The rigs' network chip is a Realtek RTL8111/8168. This page is the driver
for that chip under upstream's seam, and the little that sits around the stack: the address, the console, the hooks
into the layer.

## The pieces (`p106/own/`)

| File | What it is |
|---|---|
| `own_r8168.asm` | the RTL8168 driver behind upstream's `hal/net_ops.inc` seam: the chip taken over from the state a kexec (or a Linux driver) leaves, its rings, the PHY, polled receive and send |
| `own_net.asm` | the glue: upstream's stack included unchanged, the chip found and set up, the address (DHCP client, or a one-address DHCP server where no server answers), the gateway pinged, the TCP console, own.bin's own echo, the summary |
| `own_net_load.c` | the loader's part (`own_load --net`); hosted, the chip held through VFIO |
| `qemu_net_test.sh`, `net_peer.py` | the QEMU bench (an e1000 on QEMU's user network or on a tap) and its other end: a router, a laptop, a client, a computer on the rig's own network |

The hooks are small: `own.asm` includes `own_net.asm` after the keyboard and reserves its state (`NET_BSS`, about
1.7 MiB: upstream's rings and its 32 TCP connections' buffers); `main_body` runs `net_main` when the loader asks for the
network without a program; the layer starts the network before the program (`netc_start`), answers `read(0, ...)` from
the console and copies the program's stdout and stderr to it when `OWN_F_NET` is set, and its end screen asks
`netc_end_screen` after the keyboard's. The parameter block has eight new fields (`PB_NET_*`).

## Upstream's stack, unchanged

`own_net.asm` includes `00-engine/baremetal/hal/net_ops.inc`, the e1000 driver and its ID table, and
`net/eth_arp.inc`, `ipv4_icmp.inc`, `udp_dhcp.inc`, `tcp.inc`, `net_data.inc` as they are. The e1000 driver's five
entry points are renamed while it is included (`e1000_init`, ...), so the seam's names (`net_rx_poll`, `net_tx_send`,
...) dispatch through upstream's own vtable (`net_ops_table`) to whichever chip was found. Its few outside calls (`say`,
`puts`, `nl`, `print_dec`) print on own.bin's console; its HTTP server is not included (its dispatcher finds nothing).
Upstream's state lives in `NET_BSS` under its own names. Everything is polled, interrupts off.

What is not used: upstream's `net_stack_init` and `net_dhcp_acquire`, which fall back to a fixed address when no DHCP
server answers (a fixed address could clash on the owner's network), and its HTTP server. Two upstream behaviours are
adjusted from outside, without touching its files: an established connection that is idle is not closed after 10 s
(upstream closes empty idle connections, meant for a browser's spare ones; here an idle connection is a person at
`nc`), and the console marks its connections so upstream's HTTP dispatcher never sees them.

## The chip (`own_r8168.asm`)

Written from the chip's register behaviour (the 8168E-VL's register map and start-up order; Linux's r8169 driver read
as a description of the hardware, none of its code). The rigs' chip is PCI `10ec:8168` rev 07, chip id (XID, TxConfig
bits 30:20) `2c9`: the 8168E-VL, with an RTL8211E PHY.

1. **PCI** (after the switch; hosted, the loader does it through VFIO): every bridge above the chip and the chip get
   memory space and bus mastering (Linux's PCI shutdown cleared bus mastering for the kexec), INTx off, the chip to
   D0, MSI and MSI-X off. The register BAR is the first memory BAR (BAR2 on the 8168; BAR0 is its I/O ports); above
   4 GiB it is mapped by the layer when the layer has pruned the map.
2. **The chip:** its id, the MAC address the chip loaded from its EEPROM at power-on (Linux writes the permanent one
   back at its shutdown), interrupts masked and acknowledged, the receiver closed and, when the receiver or
   transmitter was on, the transmit FIFO drained (StopReq, then TxConfig's "empty" bit), then a software reset
   (ChipCmd bit 4, which clears itself).
3. **Set-up**, the configuration registers unlocked (Cfg9346): clock requests and ASPM off in the chip; C+ mode without
   VLAN tag stripping; for the 8168E-VL its own settings (out of the out-of-band management mode, the receive and
   transmit FIFO sizes, the packet filter reset, the pause thresholds, the early transmit size, no interrupt
   moderation, through its extended registers ERIAR/ERIDR); the largest frame 2,048 bytes; the two rings' addresses;
   locked; transmitter and receiver on; receive: unlimited DMA burst, our address and broadcast only; transmit:
   unlimited burst, the shortest inter-frame gap, the 8168E-VL family's automatic FIFO.
4. **The PHY** (MII through PHYAR): page 0, a soft reset, then on with autonegotiation enabled and restarted. This
   matters: on rig 2 the PHY was **powered down** when the driver took the chip from Linux (BMCR `1940`, bit 11:
   Linux's driver powers it down when it lets the chip go); after a kexec it may be either way, and the reset covers
   both.
5. **The rings:** 128 receive descriptors with a 2 KiB buffer each and 32 transmit descriptors (16 bytes each: own bit
   31, ring end 30, first and last fragment 29 and 28, the buffer size or frame length in 13:0, a 64-bit address).
   Receive drops frames in pieces and frames with an error; sending pads short frames to 60 bytes and rings the
   normal-priority poll bit. The rings and buffers are upstream's (the same memory its e1000 driver uses).

The DMA address of a buffer is its address: after the switch own.bin's memory is mapped one to one and the IOMMU's
translation is off (`dmar_check`); hosted, the loader maps the whole image into the chip's IOMMU domain at the image's
own virtual address (below the chipset's 39-bit limit), so the same code runs in both.

## An address, safely

1. **A link first:** autonegotiation takes about 3 s after the PHY's reset (6 s at most are waited; with no link the
   screen says so and the address is asked for when a link comes up; a link that goes down and comes back asks again).
2. **A DHCP client:** upstream's (DISCOVER, OFFER, REQUEST, ACK, its retries), without its fixed fallback. If a server
   answers, its lease is the address: the rig on its switch gets one from the home router (on rig 2 the address Linux
   had: the router keeps one per MAC address). After a lease the gateway is pinged three times (its ARP reply and its
   echo replies on the screen).
3. **Only if no DHCP server answers within 6 s** (a cable straight to a laptop): own.bin serves one address itself.
   The rig is `10.106.6.1/24`; `10.106.6.2` goes to the first computer that asks (OFFER, then ACK to its REQUEST; a
   one-hour lease, which the laptop renews with the rig); a REQUEST for any other address (a laptop that remembers
   another network's lease) gets a NAK, so it asks again at once instead of waiting a minute; a second computer is not
   served. The offer holds the subnet mask only: **no router and no DNS**, so the laptop keeps its internet on its other
   connection.
4. **Never where another server is:** any DHCP server's reply seen on the cable (during the client's wait, or at any
   time later) means the program does not serve, or stops serving for good, and says so.

The address, how it came, and the port are on the screen, the address and port also in large letters.

## The console on TCP port 8080

Upstream's TCP listens on port 8080 (its constant). The newest connection is the **console**: it is greeted, and gets
the program's unfinished last line (its prompt); an older console is told it was replaced and closed. Every line the
console sends is the program's stdin (the layer's `read(0, ...)`: at most one line a read, the rest with the next reads,
as from a terminal; `\r\n` taken as `\n`); everything the program writes to stdout or stderr goes back to it, and to the
screen as before. A line arriving in pieces is handed over whole; a disconnect is not the end of input (the next
connection carries on where the program is); a line holding only Ctrl-D (byte 4; in `nc`: Ctrl-V Ctrl-D Enter) is.
Each received line is shown on the rig's screen after `net> ` and kept for the end screen. When the program ends, the
console is told and closed. With `--net` and no program, own.bin answers each line itself (`echo: <line>`, prompt
`own> `): the first test, no card touched.

For the chat (LA100, [own_program.md](own_program.md) "LA100: the chat"): `own_load --reply gp10x_chat ... --net` makes
its stdin and stdout this console; the chat waits for a line with `ppoll`, which the layer answers from `netc_ready` (a
whole line there yet, without waiting). A console has no Ctrl-C key, so for the chat a line holding only Ctrl-C (byte
3; in `nc`: Ctrl-V Ctrl-C Enter) and the console's connection going away during a reply (Ctrl-C in `nc` ends `nc`) are
its Ctrl-C (counted here as `nt_n_intr` and `nt_n_drop`; the layer decides); while the program waits for a line both
are nothing. The greeting says so.

## The laptop's side (Ubuntu with NetworkManager, nothing installed)

**A cable straight from the laptop to the rig:** the laptop's wired connection on automatic (DHCP), which Ubuntu's
default "Wired connection 1" is. After the switch (or before: the program asks for an address when the link comes up)
the rig waits 6 s for a DHCP server, then serves; the laptop has `10.106.6.2` about 10 s after the link is up.

```
nmcli device status                      # the Ethernet device "connected" (or connecting) on the wired connection
ip -4 addr show                          # 10.106.6.2/24 on it
ping -c 3 10.106.6.1
nc 10.106.6.1 8080                       # type lines; Ctrl-C leaves nc, the rig carries on; nc again any time
```

If the wired connection is not on automatic: `nmcli connection add type ethernet ifname <device> con-name rig
ipv4.method auto ipv6.method disabled` and `nmcli connection up rig` (and `nmcli connection delete rig` after).

**The rig on its switch** (the home router's DHCP): the address on the rig's screen, from any computer on that network:
`ping <address>`, `nc <address> 8080`.

## Hosted under Linux (`own_load --hosted --net --net-dev <bdf>`)

To test the driver on the real chip without a switch, the loader holds the chip through VFIO while Linux runs: the
chip is moved from r8169 to vfio-pci, the loader maps its register BAR, turns memory space and bus mastering on, maps
own.bin's image into the chip's IOMMU domain at its own address (VFIO type 1), and calls own.bin as for the card code.
Linux's network on that chip is gone for the run; the test script on the rig puts r8169 back by itself afterwards
(and, if the network does not come back, restarts the network services).

## Tests (2026-12-04)

**QEMU** (`p106/own/qemu_net_test.sh` in the QEMU image, QEMU 8.2.2, QEMU's e1000 82540EM, own.bin entered as the
kexec enters it; the tap runs in a container with `NET_ADMIN` and `/dev/net/tun`; own.bin md5
`693288288f748357bb606401a395fffe`, 112,100 bytes, 3,874,816 in memory, `own_load` `9ef0e860e5572877fb1182b51910ad68`).
In every run the console checks: the greeting and prompt, five lines echoed (an empty one, one with a tab and a
`\r`), a line sent in three pieces, two lines in one segment, a reconnect, a second connection taking over (the first
told), the console still open after 12 s idle, Ctrl-D alone ending it; all pass, own.bin's end screen **PASS** in all
four:

| Run | The other end | What own.bin did |
|---|---|---|
| slirp | QEMU's user network (its DHCP server), the console through a host port forward | a lease (10.0.2.15) after 0.96 s, the gateway 3 of 3 echo replies, the console |
| router | a tap: a DHCP server (198.51.100.50 for the rig, the tap its gateway), then ping and the console from that network | the lease after 0.98 s, the gateway pinged (3 echo requests seen), ping answered 3 of 3, **no DHCP reply of its own** |
| laptop | a tap: no DHCP server; a DHCP client as NetworkManager's (a REQUEST for another network's address, DISCOVER every 2 s) | silent during its 6 s client wait, then OFFER 10.106.6.2 from 10.106.6.1 with the mask only (no router, no DNS) 8.1 s after its first DISCOVER, NAK for the other network's address, ACK; ping 3 of 3; a renewal ACKed; then a second server's OFFER on the cable: "another DHCP server ... stops serving", and no OFFER to the next DISCOVER |
| layer | QEMU's user network; the keyboard bench's echo program (`qemu_kbd_echo`) run by the layer, its stdin and stdout the console | three lines through the program (7-byte reads: "echo: hello layer (11 bytes, 2 reads)"), `quit`, the program's exit 0, its end told on the console; the end screen PASS |

The tap runs record every frame (pcap) as the record of the DHCP decision against a server present and absent.

**Rig 2, hosted under Linux** (the RTL8168E-VL, 16:47, the cards idle): the chip moved to vfio-pci, own.bin's driver
took it (XID `2c9`, the PHY powered down until it was reset and powered on), the link at 1000 Mbit/s full duplex, **a
DHCP lease from the home router in 3.8 s** (the address Linux had), **the gateway 3 of 3 echo replies** (0.48 to
0.57 ms); a computer on the same network found own.bin's console at that address 8.8 s after the start: **ping 3 of 3**
(0.42 to 0.54 ms) and every console check above passed, then Ctrl-D ended the echo: own.bin **PASS** after 22.6 s,
frames 143 in, 76 out, none bad, no send timeout. r8169 took the chip back and Linux's network and its remote access
were up again 8 s later (31 s without network in all). A first try stopped in the loader (it took the chip's unused
BAR1, which reads 0, for its registers: fixed); a second passed everything on the rig's side (lease, gateway) but its
peer waited for the rig's DHCP broadcasts, which that network does not pass between its ports, so the peer now finds
the console instead.

**Not covered:** the switch itself (after a kexec the chip comes from Linux's shutdown, not from vfio-pci's reset; the
PCI steps, bridges and bus mastering, run only in QEMU), a laptop on a real cable (the laptop's side ran in QEMU as a
script speaking NetworkManager's sequence), chips other than the 8168E-VL, DHCP lease renewal by the rig (a home
router's lease outlasts a run), IPv6, more than one console.

## When the chip does not come up: the keyboard instead (2026-12-04)

On rig 1's first switch with the chat (LA100's `handover20.sh`, after LA81) own.bin set up all nine cards, resumed the
chat and passed the disk's check, but the network chip did not come up (the end screen: "no address; frames 0
in, 0 out"); with no chip the console gave the program the end of input at once, the chat ended at its first prompt and
the run said FAIL. Rig 1's chip has its register window above 4 GiB (BAR2 at 0x2ff2104000), the path of `nt_chip` that
maps it itself; the red line that said which step failed had scrolled away before the end screen. Not found yet.

Now `netc_start` clears `OWN_F_NET` when the chip did not come up: the run goes on as one without `--net`, the program's
stdin the rig's USB keyboard (LA93's line editor) and its stdout the screen, and says so in yellow ("network: the chip did
not come up (said above): the program's console is the rig's keyboard and screen"); the end screen keeps a line for it.
A reply cannot be stopped from the keyboard (no Ctrl-C while the program is not reading). Checks: own.bin built,
`qemu_kbd_test.sh`, `qemu_net_test.sh` (slirp, layer, chat, chatint) and `qemu_reply_test.sh` pass. On rig 1's second
switch with it the owner chatted from the rig's keyboard ("it worked").

## Next

- The switch on rig 2 with the owner: the echo program through the layer with `--net`, the laptop on a cable (private
  handoff), then on the switch.
- LA100: the chat program in place of the echo program; its messages from this console (or the keyboard).
