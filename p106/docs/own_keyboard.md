# The keyboard in our own program (LA93)

After the switch ([own_program.md](own_program.md)) only `own.bin` runs: no Linux and no NVIDIA driver. To chat there,
a message must be typed at the rig. The rig has no PS/2 controller; its keyboard is USB, on the chipset's xHCI
controller, the same controller whose USB 3 ports hold the sticks with the model files. Upstream llm.asm's bare-metal
code has a PS/2 driver and a framebuffer console but no USB. This page is own.bin's USB keyboard: an xHCI driver, the
HID boot keyboard, and a line editor on the framebuffer console whose lines the program reads from its stdin.

## The pieces (`p106/own/`)

| File | What it is |
|---|---|
| `own_xhci.asm` | the controller: taken over after the kexec, its rings, the USB 2 ports, hubs, the boot keyboard set up and its reports polled |
| `own_kbd.asm` | the keys (US layout, Shift, Ctrl, Caps Lock, repeat), the line editor, `kbd_read` (the layer's `read(0, ...)`), the end screen's line |
| `qemu_kbd_echo.asm` | the test program: reads lines from its stdin through the layer, 7 bytes a read, and prints each back |
| `qemu_kbd_test.sh` | the QEMU bench: the keyboard on a USB 2 port, behind a hub, beside two USB sticks, and with the controller's registers above 4 GiB; keys typed through QEMU's monitor |

The hooks are small: `own.asm` includes `own_kbd.asm` after the layer and reserves its state (`KBD_BSS`, about 330 KiB
with the controller's structures); `own_layer.asm`'s `read` sends fd 0 to `kbd_read` after the switch (hosted, stdin still
reads as empty); its end screen asks `kbd_end_screen` first, so a program that read the keyboard is judged by its exit
code (and the typed line count) instead of the reply test's tokens; the card temperature stop and a wrong row read from
the disk (LA91) still make it FAIL.

## When USB is touched

Only after the switch, and only when the program reads its stdin for the first time. The reply test never reads
stdin, so it runs exactly as before; hosted (under Linux) the layer never calls the keyboard, because the controller is
Linux's there. The rig's model sticks are safe twice over: the driver works on the USB 2 ports only (the sticks sit on
the USB 3 ports, which it never resets or addresses), and any device on a USB 2 port that is not a boot keyboard is
left unconfigured: its device and configuration descriptors are read (standard requests, needed to know what it is),
then its slot is disabled. No SET_CONFIGURATION, no class request and no mass-storage command is ever sent to it.

## The controller (`own_xhci.asm`)

1. **PCI:** the first function of class 0c0330 found by scanning every bus through ports 0xcf8/0xcfc; power state D0
   (PMCSR), memory space and bus mastering on (Linux's PCI shutdown cleared bus mastering for the kexec), legacy INTx
   off, and bus mastering on every bridge above it (none on the rig: the controller is on bus 0). BAR0, 64 bits; below
   4 GiB it is already in own.bin's identity map (uncached), above 4 GiB it is mapped with 4 KiB uncached pages (rig
   2's firmware puts 64-bit BARs high).
2. **The firmware's ownership:** the USB Legacy Support capability: the OS-owned semaphore set, the BIOS-owned one
   waited for (1 s, then taken), every SMI enable cleared (Linux's mask).
3. **Halt and reset:** run/stop cleared and HCHalted waited for, then HCRST (no register read for 2 ms, as Intel's
   controllers need), the reset's end and Controller Not Ready waited for.
4. **Its structures**, all in own.bin's own zeroed memory, below 4 GiB and mapped one to one (so an address is its
   physical address): the device context array (16 slots), the scratchpad buffers the controller asks for (up to 64
   pages of own.bin's, more from the program's RAM when the controller has 64-bit addressing), a command ring of 64
   TRBs, one event ring of 256 TRBs in one segment on interrupter 0 with its interrupt off (IMAN.IE 0, USBCMD.INTE 0:
   the event ring is polled), contexts of 32 or 64 bytes as HCCPARAMS1 says. Run, and the ports powered if the
   controller switches their power.
5. **The ports:** the Supported Protocol capabilities say which ports are USB 2; only those are looked at. A port with
   a device: reset (PR, then PRC; reset recovery 10 ms), a slot enabled, Address Device (the slot context: route
   string, speed, root port, TT; the control endpoint: 8 bytes for low and full speed, 64 high), the device
   descriptor's first 8 bytes (and Evaluate Context when a full speed device's control packet is larger), the whole
   device descriptor, the configuration descriptor. Each port is looked at once until its connection changes; with no
   keyboard the ports are looked at every 0.1 s for 2 s, then every 0.5 s for ever ("plug one in" on the screen).
6. **A hub** (class 9): its configuration set, its hub descriptor read, the controller told it is a hub (Configure
   Endpoint with the slot context only: Hub, ports, TT think time), every port powered (power-on-to-good plus 100 ms),
   then port by port: GET_STATUS, PORT_RESET until C_PORT_RESET, the change bits cleared, the speed from the status, and
   the device on it handled as on a root port (route string a nibble a tier; a low or full speed device under a high
   speed hub gets the hub's slot and port as its TT). Four tiers at most. The hub's own interrupt endpoint is not used.
7. **The keyboard:** the first interface of class 3, subclass 1 (boot), protocol 1 (keyboard), alternate setting 0,
   with an interrupt IN endpoint: Configure Endpoint (the slot context with the new last endpoint, the endpoint's
   context: interrupt IN, its packet size, the interval as 2^n x 125 us from bInterval: frames to microframes for low
   and full speed, bInterval - 1 for high speed), then SET_CONFIGURATION, SET_PROTOCOL(boot) and SET_IDLE(0) (a report
   only when something changes). 32 one-report transfers are queued at once, so keys typed while the program is busy
   wait in them; each report that comes back goes to `kbd_report` and a new transfer is queued in its place.

Every wait has a timeout (a command 3 s, a control transfer 1 s, a port reset 0.5 s); a stall or a transfer error on a
control endpoint resets the endpoint (Reset Endpoint, or Stop Endpoint when it never answered) and moves its dequeue
pointer past what is left (Set TR Dequeue Pointer). Each failure is said on the screen with the controller's
completion code.

## Keys and the line editor (`own_kbd.asm`)

A boot report is 8 bytes: the modifiers, a reserved byte, six key codes (HID usages). A usage new in a report is a
press; a report of ErrorRollOver (too many keys) is ignored. The US layout: letters (Shift and Caps Lock; Ctrl makes
the control characters 1 to 26), digits and punctuation with their shifted forms, Enter, Backspace, Tab, Escape,
Delete, the arrows, Home and End, the keypad's digits and operators. The last key pressed repeats after 0.5 s, 30
times a second, while it is held (timed by the TSC; the boot keyboard reports only changes). The keyboard's LEDs are
not set (no SET_REPORT): Caps Lock works, its light stays as it was.

The editor, the first time the program reads stdin and every time after: a prompt `> ` (light blue) when the program's
own output left the cursor at the start of a line, else the program's own prompt is the prompt (it is written again
after the controller's lines on the first read). The typed text is white, with a block cursor. Left and Right (Ctrl-B,
Ctrl-F), Home and End (Ctrl-A, Ctrl-E), Backspace, Delete, Up and Down through the last 8 lines (Ctrl-P, Ctrl-N),
Ctrl-U (the whole line), Ctrl-K (to its end), Ctrl-C (the line dropped, `^C` shown, a fresh prompt), Tab as four
spaces, Ctrl-D on an empty line (the end of input: that read returns 0; the next read edits again), Enter (the line
handed over with its newline). A line is at most 1,022 bytes and wraps over rows; the screen scrolls a row at a time
while one is typed. Each finished line also goes to COM1 and into the layer's copy of the program's output, so the end
screen's last lines show what was typed.

**The read:** `read(0, buf, n)` returns at most one line, and at most n bytes of it; the rest of the line comes with
the next reads, as from a terminal in canonical mode. A chat loop that reads its messages from stdin (LA97) therefore
works unchanged after the switch. While read waits for a key, the cards' temperature is still read every quarter
second (the layer's 70 C stop holds), and every second the keyboard is checked: a keyboard that stopped answering or
whose root port lost its device makes the controller reset and the keyboard looked for again, the line kept.

## Tests (2026-12-04)

**QEMU** (`p106/own/qemu_kbd_test.sh` in the QEMU image, QEMU 8.2.2, `-machine pc -cpu max -m 1024`, standard VGA at
1920x1080x32, `qemu-xhci`; the loader's `--qemu 1024 --save-segs`, entered as the kexec enters own.bin; the program
`qemu_kbd_echo` through the layer as the reply test runs). The keys go in through QEMU's monitor (`sendkey`, 0.25 s
apart) once the serial line says the keyboard is ready:

| Typed | The program printed |
|---|---|
| after its own prompt `you> `: `Hello, World!` (Shift, punctuation) | `echo: Hello, World! (13 bytes, 2 reads)` |
| after the editor's `> `: `lin2 test`, Left x5, Backspace, `e 2`, End, `!` | `echo: line 2 test! (12 bytes, 2 reads)` |
| Up, Enter | `echo: line 2 test! (12 bytes, 2 reads)` (the history) |
| Caps Lock, `x`, Caps Lock, `y`, `z` held 1.5 s | `echo: Xyzzz...` (30 z's: the press and 29 repeats) |
| Ctrl-D on an empty line | `echo test: the end of input`, `echo test: 4 lines read from stdin`, exit 0: the end screen **PASS** |

| Run | QEMU's devices | What own.bin found |
|---|---|---|
| direct | `usb-kbd` on port 1 | the controller (1b36:000d, version 1.00, 64 slots, 8 ports: USB 3 1..4, USB 2 5..8, 32-byte contexts, no scratchpad) halted, reset and running in 3.7 ms; the keyboard 0627:0001 on port 5, high speed, endpoint 81 every 8 ms, ready 118 ms after the controller was found (100 of them the attach debounce); all checks pass, **PASS** |
| hub | `usb-hub` on port 1, `usb-kbd` on its port 1 | the hub 0409:55aa on port 5 (full speed, 8 ports), the keyboard on port 5.1 (full speed), ready in 244 ms (the hub's power-on and debounce too); **PASS** |
| stick | `usb-storage` on port 1, `usb-hub` on port 2 with a second `usb-storage` on its port 1 and `usb-kbd` on its port 2 | the first stick attaches as a SuperSpeed device to a USB 3 port (as the rig's sticks): never touched (QEMU's trace: no slot for its port); the second, full speed on the hub: "port 6.1: 46f4:0001 class 00 ...: no boot keyboard, left unconfigured" (its slot addressed, never configured, then disabled); the keyboard on port 6.2, ready in 267 ms; QEMU's `usb_msd` trace from own.bin's controller reset on: no mass-storage request to either stick (only the two bus resets of the second stick's port: the hub port reset that addressing needs and QEMU's own reset inside Address Device); **PASS** |
| high | as direct, own.bin built with `XH_TEST_BAR` | the controller's BAR moved from 0xfebb0000 to 5 GiB (inside QEMU's 64-bit PCI window) before use: the GiB is out of own.bin's map after the layer prunes it, so the driver maps the registers itself (4 KiB uncached pages, two page tables more), as it must on rig 2; **PASS** |

In every run the four lines came back byte for byte, the held `z` gave 30 z's (the press and 29 repeats), and the end
screen showed PASS. own.bin md5 `b7be0da558bb74ea3885d6858d774b1f` (68,416 bytes, 2,146,304 in memory), `qemu_kbd_echo`
`b9a194b1db6a19c8c4b3d51dfa5b65b6`, `own_load` `759091cfcadd378e953ce6cae1e9ab6c` (unchanged).

QEMU's firmware (SeaBIOS) drives the controller before own.bin does (it enumerates the keyboard and the sticks for
itself), so the trace is read from own.bin's own controller reset on. Screenshots: the line being edited with the
cursor inside it, the typed lines, the end screen (`results` of the private repository).

`p106/tests/check_all.sh` runs the bench as `own_keyboard` where QEMU is installed (the QEMU and disk images) and names
it skipped in the build image, and builds own.bin as `own_build` everywhere: the whole suite passed, 38 of 38, on the
tree with LA95's lists. With LA91's disk driver merged in (one own.bin with both): own.bin md5
`c2361c15327c46fb73bb25e90c9e9138` (85,356 bytes, 2,170,880 in memory), `own_load` `934ecf3b883edfa5227dfb87f37eac9b`;
`own_build`, `own_keyboard` (the same four runs, PASS), LA91's `own_xts`, `own_readonly` and `own_disk`, and LA90's
QEMU benches (NO CARD, the fault screen, lowgb2; the reply stand-in's PASS) all pass.

**Not covered in QEMU:** a low speed keyboard (QEMU's is full or high speed), a high speed hub with a TT (QEMU's hub
is full speed), 64-byte contexts and scratchpad buffers (QEMU's controller has neither), Intel's controller and its
firmware handover. The rig's facts are below; the switch on rig 2 is the test of these.

## Rig 2's controller and keyboard

Read under Linux with read-only commands (`lsusb -t`, `lsusb -v`, `lspci -vv`, the keyboard's descriptors and report
descriptors from sysfs, the controller's registers from Linux's own xHCI debugfs), with the cards idle:

| | Rig 2 | own.bin |
|---|---|---|
| controller | Intel Sunrise Point-LP xHCI (8086:9d2f, rev 21) at 00:14.0, xHCI 1.00 | any class 0c0330 function |
| registers | BAR0 64-bit, 64 KiB, **above 4 GiB** | mapped by the driver with 4 KiB uncached pages (the QEMU "high" run) |
| HCSPARAMS1 | 0x10000840: 64 slots, 8 interrupters, 16 ports | 16 slots used |
| HCSPARAMS2 | 0x14200054: **34 scratchpad pages** | up to 64 of its own |
| HCCPARAMS1 | 0x200077c1: 64-bit addresses, **32-byte contexts**, ports not power-switched, extended capabilities at 0x8000 (legacy support, two supported protocols, debug) | either context size; legacy handover; the protocols' port ranges |
| PAGESIZE | 4 KiB | 4 KiB only |
| ports | USB 2 on 1..12 (`lsusb`: 12 ports at 480M), USB 3 on 13..16 (4 ports at 5000M); the two model sticks on ports 13 and 14 (SuperSpeed) | USB 2 ports only: the sticks are never touched |
| the keyboard | HP Wired Keyboard 03f0:6941, USB 1.10, **low speed**, directly on root port 4 (no hub), control packets of 8 bytes, one configuration (value 1, 59 bytes) | low speed on a root port: no TT; 8-byte control packets |
| its interface 0 | class 3, subclass 1, protocol 1 (boot keyboard), endpoint 0x81 interrupt IN, 8 bytes, bInterval 10 ms | the boot keyboard; interval 2^6 x 125 us = 8 ms (Linux's choice too) |
| its report | the standard boot layout: 5 LED bits out, 8 modifier bits, a reserved byte, 6 key codes (usages 0..0x91) | the boot report; usages past 0x64 ignored |
| its interface 1 | class 3, no boot protocol (media and system keys), endpoint 0x82, 3 bytes | not used |
| PS/2 | none (`i8042: No PS/2 controller found`) | not needed |

Nothing in them is outside what the driver handles; the two things QEMU could not show on its own (registers above
4 GiB, a low speed device) are the high run and the speed field of the slot context (2, with 8-byte control packets).

## Next

- The first switch with the keyboard on rig 2, the owner at the console: `qemu_kbd_echo` in place of the reply test
  (the steps are in the private handoff).
- The chat program in place of the reply test after the switch (LA94, LA97): its messages from this stdin.
- Hosted, stdin could read the loader's own stdin, so a chat loop could be tried through the layer under the driver
  before a switch (a callback beside the others); not done here.
