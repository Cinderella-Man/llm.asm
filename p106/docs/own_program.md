# Our own program after the switch (LA90)

[resume.md](resume.md) runs Miner Llama's whole reply on the nine cards after a kexec from Linux with NVIDIA's driver
into the same Linux kernel without it. The next step toward no Linux at all is to make the kexec jump into a program
of our own instead of a kernel. This page is that program's first step: a small flat image that takes the CPU and the
cards over after the switch, sets each card up itself, launches one prepared kernel on each card through the doorbell
and shows PASS or FAIL on the screen.

## The pieces (`p106/own/`)

| File | What it is |
|---|---|
| `own.asm` | the program: a flat 64-bit image, position free, entered by the kexec |
| `own_params.inc`, `own_params.h` | the image header and the parameter block the loader fills (one layout, offsets checked on both sides) |
| `own_load.c` | the loader: fills the block on Linux, `kexec_load`s the image, `--exec` switches, `--unload`; `--hosted` runs the program's card code in the loader's own process under the driver |
| `qemu_entry.asm`, `qemu_test.sh` | the QEMU bench: a Multiboot kernel that enters the program as `kexec_load` leaves the CPU, on QEMU's standard VGA |
| `build.sh`, `../docker/Dockerfile.qemu` | the build (NASM, a static `gcc` build of the loader) and the QEMU image (the build image plus Ubuntu's `qemu-system-x86`) |

## How the program starts

`kexec_load` leaves the CPU in long mode with the old kernel's identity map of RAM, interrupts off, every general
register zero but RSP, and CR4 holding only PAE. The program:

1. **takes the CPU:** its own stack, GDT and TSS (separate stacks for a double fault, a machine check and an NMI), an
   IDT whose handler prints any exception with its error code, RIP (also as an offset into the image), CR0, CR2, CR3,
   CR4 and the fifteen general registers on the screen, then halts; the PAT (Linux's own value: 0 write-back, 1
   write-combining, 3 uncached); its own page tables, an identity map with 2 MiB pages below 8 GiB and 1 GiB pages up
   to 512 GiB: RAM write-back (from the loader's list of System RAM), the framebuffer write-combining, everything else
   uncached. The framebuffer's GiB gets 2 MiB pages of its own, so nothing else in it is write-combining (on rig 2 a
   card's BAR1 sits in the same GiB as the framebuffer, which is above 128 GiB);
2. **turns the display's bus mastering back on** before drawing anything: Linux's PCI shutdown clears it on every
   device for a kexec;
3. **writes text on the firmware's framebuffer** (base, size, stride and pixel format from the parameter block): the
   upstream 8x8 font scaled to 16x16 on 1920x1080, a copy of the text kept for scrolling; every line also goes to COM1;
4. **turns the IOMMU's translation off** if the old kernel left it on (the units' register bases from the ACPI DMAR
   table, read by the loader): the old kernel's tables do not map the program's own pages.

## Each card

For each NVIDIA card in the block, with nothing but its BARs, its PCI configuration space (ports 0xcf8/0xcfc) and its
memory window:

- **PCI:** bus mastering on every bridge above the card (Linux's shutdown cleared those too) and on the card, MSI off;
- **BOOT_0**, compared with the loader's reading before the switch; **PMC_ENABLE** (the PMU should be held in reset by
  our module, LA73) and the thermal sensor (register 0x20460: degrees in bits 16:8 when bit 29 is set; on rig 2 under
  the driver the same as `nvidia-smi` on all nine cards);
- **a flush page of its own** (register 0x100c10, the page the card's memory flushes read): one page of the program;
- **the clock words** `clk_regs` reads (0x137000-0x1373fc, 0x132000-0x1320fc, 320 words), compared with the
  loader's reading just before the switch, the words that differ listed;
- **the holder's channel** found in the channel table by its ring's GPU address (as `gp10x_resume`), its page directory
  from the instance block, then **the card's own page tables walked** (version 2, the same walk as LA73 step 4b) to the
  holder's buffer and ring; their markers read and one unused word written and read back through the PRAMIN window
  (register 0x1700, any read giving `0xbad0fb..` counted as a failure);
- **the launch:** the channel must be idle (GPGet = GPPut) and the holder's launch not yet run (its done word clear,
  its output still the "unwritten" value); then the ring entry written through the window, GPPut written through
  BAR1's USERD area (register 0x2254) as the doorbell, the done word waited for (10 s at most), the output compared
  word for word with the output of the same launch under the driver, which the holder keeps beside it, and the
  launch's own completion word checked.

A card passes when BOOT_0 is unchanged, no memory read failed, the markers and the write test are right, and the launch
finished with every output as under the driver. The summary line counts the cards that pass; the verdict is drawn in
48-pixel-high letters per scale step (96 at 1920x1080): **PASS** (green, every card), **FAIL** (red), or **NO CARD**
(yellow). The program beeps too (two short for PASS, one long for FAIL) in case the screen stays dark. Then it halts.

The holder here is LA73 step 4a's, run on every card: Miner Llama's `mul_mat_vec_bf16_pascal<32, 4, 4, false>` from its
own build (launch 2 of a verify pass, the census's parameter block; 320 rows of 10,240 BF16 weights, 4 columns), set up
in one 16 MiB buffer of card memory, run once under the driver with its 1,280 outputs kept as the reference, the output
set to a value no kernel writes, and the launch built but not submitted. Its report gives the loader the ring's GPU
address, the next slot, the ring entry and the offsets.

## The loader

`own_load` reads, on the Linux that is about to switch:
- the firmware framebuffer from `/sys/kernel/boot_params` (the kernel's `screen_info`: EFI or VESA linear, 32 bits a
  pixel, the 64-bit base when the firmware gave one), and the PCI device whose BAR holds it; it refuses when that
  device has a driver bound, since i915 switches the display off at a kexec (`--allow-i915` loads anyway for a
  load-and-unload test and is refused with `--exec`);
- System RAM from `/proc/iomem`; the image goes to 16 MiB (`--dest`), inside it;
- the IOMMU units from `/sys/firmware/acpi/tables/DMAR`;
- each NVIDIA 3D controller in PCI order: its BARs, the bridges above it (from its sysfs path), and through BAR0 mapped
  read-only BOOT_0, PMC_ENABLE, the PMU's control word, the thermal sensor and the 320 clock words;
- the holders' reports (`--keep <dir>`: `keep90_<k>.out` for card k);
- the TSC's rate against `CLOCK_MONOTONIC_RAW`.

It then calls `kexec_load` with one segment (the file, and the image's zeroed state after it) entered at its first
byte. `--exec` does what `kexec_now` does for a kernel: `sync`, every filesystem read-only, `reboot(LINUX_REBOOT_CMD_KEXEC)`.

**`--hosted`:** the same parameter block, but the image is called in the loader's own process (`hosted_entry`, a System
V call) with the cards' BARs mapped through sysfs: no CPU, PCI or IOMMU setup, the flush page left alone, the text
printed by the loader. `--no-launch` stops before the doorbell. While a holder runs, the kernel refuses a sysfs mapping
of BAR1 from its start (EINVAL; a mapping of BAR0 and a mapping of BAR1 at an offset work, as LA79's resume found), so
the hosted run maps only BAR1's USERD area. The switch script runs a hosted `--no-launch` pass right before the switch
and stops if it does not pass.

## Tests (2026-12-04)

**QEMU** (`qemu_test.sh` in the QEMU image, QEMU 8.2.2, `-cpu max`, 512 MiB, standard VGA at 1920x1080x32; image
`own.bin` md5 `e2061d26de36bd8cf4382ecb08d1cb7e`, 42,960 bytes, 655,360 in memory; `own_load` md5 `05e105262b909dbe663feed876c35bf5`):

| Run | Screen and serial |
|---|---|
| normal | the header, the framebuffer and display lines (display PCI command 0103 > 0107), "IOMMU: the loader listed no unit", "no card", the summary, **NO CARD**; 4.6 ms from entry to the verdict (QEMU's TSC at the assumed 2.2 GHz) |
| fault (`-append fault`) | the fault test reads 1 TiB, which no page maps: **EXCEPTION 14 #PF**, error code 0, CR2 0x10000000000, RIP at image + 0x893a, every register the test set (0xaaaa…, 0xbbbb…, …, R9 the address), then **FAULT**; QEMU's log shows the one #PF and no reset |
| lowgb2 | the same program built with 2 MiB pages for the first 2 GiB only, so QEMU's framebuffer (3.95 GiB) goes through the framebuffer's own page directory, as rig 2's does: the same screen |

**Rig 2 under NVIDIA's driver** (no switch; i915 drives its display, so `--allow-i915` for the loads):
- `own_load own.bin` refuses (the display is i915's); with `--allow-i915` it loads (`/sys/kernel/kexec_loaded` 1:
  the framebuffer at 0x2ed0000000, 1920x1080, red at 16, green at 8, blue at 0; 8 RAM ranges; 2 IOMMU units; the nine
  cards with their BARs and bridges; TSC 1,800,000,291 Hz), and `--unload` unloads it (0);
- `own_load --hosted` with no holders: every card's BOOT_0 136000a1, its thermal word decoded, all 320 clock words as
  read a moment before, and "no holder" (FAIL, as it should);
- the dry run of the switch script, holders on all nine cards: the hosted `--no-launch` pass, then **a hosted run
  that rang the doorbells: 9 of 9 cards pass**, on each card channel 8 found by its ring, its page tables walked to the
  buffer (card memory 0x2800000) and the ring, both markers right, the write test right, GPGet = GPPut = 2, then the
  launch done in 0.061 to 0.065 ms, **all 1,280 outputs identical to the run under the driver, none unwritten**, the
  completion word 0x5106, no PFIFO or PBDMA interrupt; then the image loaded with the holders' fields and unloaded,
  the holders stopped, no GPU process left. The first try of the hosted run stopped at the BAR1 mapping (the EINVAL
  above); fixed by mapping the USERD area only.

**Not tested before the switch:** the PCI writes on the rig (bridges, cards, MSI), the flush page, the IOMMU step, the
page tables over the rig's BARs, and whether the display keeps scanning the firmware framebuffer through the kexec.
The switch itself needs the owner at the console.

## The switch (rig 2, 2026-12-04 12:19): PASS with no Linux

Rig 2 booted once with `module_blacklist=i915` (a one-time GRUB entry, removed after; the firmware's framebuffer
1920x1080 at 32 bpp stayed the console), NVIDIA's driver loaded, nine cards, nothing else running. The dry run first
(`DRY=1 handover16.sh`, 12:18): the loader took this boot's framebuffer, the preflight passed 9 of 9, and the hosted run
rang every card's doorbell: the prepared kernel done in 0.062 to 0.064 ms on each card, 1,280 outputs, 0 differ. Then
`handover16.sh` (12:19:22): the nine holders, the preflight 9 of 9, `la73_pmu` armed, `own_load --exec`; rig 2 stopped
answering at about 12:19:35.

**The screen showed PASS** (the owner, at the console): after the kexec only `own.bin` ran, with no Linux kernel and no
NVIDIA driver, set every card up itself (bus mastering on the card and its bridges, a flush page of its own),
launched each card's prepared kernel (Miner Llama's `mul_mat_vec_bf16_pascal`) through its channel's doorbell and
compared the output with the run under the driver. Nothing is written to disk after the switch, so the screen is the
record; rig 2 was powered off and on to return to the driver.

## Next

- The switch on rig 2 (booted once with `module_blacklist=i915` so the firmware framebuffer is the one on screen).
- Then the program takes over the holder's state in memory instead of a file and runs the reply (LA90's goal: the
  24-token reply with no Linux running after the switch); reading the n-gram table needs a disk driver (LA91), the
  cards' temperature watched (LA92), the keyboard and screen for the chat (LA93).
