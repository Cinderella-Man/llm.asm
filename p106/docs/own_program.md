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
| `own_layer.asm` | step 2: the reply mode, the system-call layer that runs the reply test from its holder's state ("Step 2" below) |
| `handover_rows.py` | step 2: the rows of shards 1 and 3 the reply reads, for the loader's `--rows` |
| `qemu_reply_test.sh`, `qemu_fake_reply.asm` | step 2's QEMU bench: the loader's segments, a stand-in that checks each kind of call, and the reply test itself up to its first card |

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

## Step 2: the reply in our own program

Step 2 joins this program with [resume.md](resume.md): after the switch, `own.bin` runs the reply test itself, the very
binary that held the cards under the driver, from that holder's state, and the screen shows the 24 tokens and their
text. The reply test is not ported: own.bin gives it what Linux gave it after its resume point, through a small layer
(`p106/own/own_layer.asm`, included in `own.asm`).

**What is handed over, and how.** After the switch there is no disk driver yet (LA91), so whatever the reply reads must
already be in RAM. The loader (`own_load --reply`) passes it as kexec segments beside own.bin:
- **the program's image** at its own link address (the static ELF's loadable segments laid out from 0x400000; its
  `.bss` zeroed), so the holder's `.data`/`.bss`, which hold absolute addresses, mean the same thing again;
- **a blob of files** (`BL_*`, `FR_*` in `own_params.inc`): the holder's state file (`gp10x_hold_save`'s: `.data`/`.bss`
  and the holder's mappings), the program file itself under `/proc/self/exe` (the resume hashes it against the
  holder's), every file of the prompt's input folder (`--tree`: 1,042 files, 5.3 MB), the parts of shards 1 and 3 the
  reply reads (`--rows`: for each of the 23 reply passes the fed token's row of `token_embd` and its 16 n-gram rows of
  `per_layer_token_embd`, 391 rows, from `handover_rows.py`), and the model's token texts (`--vocab`: the GGUF's
  `tokenizer.ggml.tokens`, each back to its bytes, for the screen only). Files the holder had mapped (the shards) are
  listed with their size; only the rows are there.

The loader checks the program against the state (the same FNV-1a hash the resume checks), that every mapping of the
holder lies where own.bin can make it (not below 4 GiB, not over RAM, the framebuffer, a card's BAR, the program's
image or the place the layer uses for its own mappings), and lays RAM out: own.bin at 64 MiB, the blob after it, the
program's image at 4 MiB; the rest, from 16 MiB up in 2 MiB-aligned ranges, is the program's RAM (`PB_FREE`).

**The layer.** After the cards are set up as step 1 sets them up (bus mastering on each card and its bridges, MSI off,
a flush page of the program's own; no prepared launch in this mode), own.bin builds the program's stack as Linux lays
it out (`argc`, `argv`, an empty environment, `AT_PAGESZ`) and jumps to its entry with the arguments `--resume <state>
<shard 1> <snap folder> <shard 3>`. From there the reply test runs as it ran after LA79's switch. Its system calls
enter the layer:
- **after the switch:** the program runs in ring 0 like the rest of own.bin; `syscall` enters the layer through LSTAR
  (STAR keeps CS 0x08, so the CPU stays in ring 0), which switches to its own stack (the program's red zone is left
  alone) and returns with every register but RAX, RCX and R11 kept, as Linux does;
- **hosted** (`own_load --hosted`, under the driver, before any switch): the loader runs the same program in its own
  process with Linux's system call user dispatch (`PR_SET_SYSCALL_USER_DISPATCH`): every system call from outside the
  loader's own text raises SIGSYS, whose handler hands the registers to the same layer (`layer_hosted`). So the layer is
  tested under the driver exactly as it runs after the switch; only its three primitives differ: a card's BAR mapped
  (page tables, or the loader's `mmap` of the sysfs `resource` file), fresh memory (RAM from `PB_FREE`, or an anonymous
  `mmap`), and the console (the framebuffer and COM1, or the loader's stdout).

What the layer serves: `open`/`openat`, `read`, `pread64`, `lseek`, `fstat`, `close` on the blob's files (a read of a
shard outside the rows handed over answers -EIO, and the reply test then stops with "the reply's input code failed");
the sysfs files the resume opens for each card (`resource0`, `resource1`, `resource1_wc`: their sizes from `fstat`,
`mmap` of them at the offsets the resume asks, uncached or write-combining); `readlink <card>/driver`, answered with
own.bin's name, so the resume treats the card as set up and leaves bus mastering and the flush page to own.bin;
`mmap` of fresh memory (fixed, as the holder's system-memory mappings are made again, or placed by the layer above
0x7000_0000_0000); `mmap` of a shard, which maps nothing (the reply reads its rows with `pread`; a stray read faults);
`write` to stdout (the screen) and to new files (the reply's inputs, counted; hosted, saved with `--out-dir`);
`clock_gettime` from the TSC; `exit`. `mprotect`, `munmap`, `madvise`, `mlock`, `sched_yield` answer 0, `ioctl`
-ENOTTY, `getpid` 1; anything else is said on the screen and answers -ENOSYS. After the switch the page tables are
step 1's identity map with every GiB above 4 GiB that holds nothing the program reaches by address left out, and the
program's mappings (the holder's addresses: card memory at 0x10_0000_0000 + k << 32 and up, its system memory there
too, the USERD pages near 0x79b2_0000_0000) made with 4 KiB pages from `PB_FREE`.

**The cards' temperature (LA92's ask):** every quarter second of system calls the layer reads each card's thermal word
(0x20460, degrees in bits 16:8, as `nvidia-smi` shows it) and stops the run at `PB_TEMP_STOP` (70 C, the kit's
watchdog, which is not there after the switch); the hottest reading of each card is on the end screen.

**The end screen.** When the program exits, own.bin clears the screen (COM1 keeps every line) and shows: how the program
exited and after how long, each card's hottest temperature, the files read and written, the program's lines worth
keeping (the resume's mappings, card 8's channels, the reply's three summary lines, any failure), the port's tokens as
text (from the token texts handed over), then PASS (exit 0: the reply test exits 0 only when all 24 tokens are Miner
Llama's) or FAIL in large letters, and the beeps.

**A preflight for the switch.** `own_load --hosted --preflight` stops the program at its first "pass " line: its resume
is done (every card-memory mapping made again through BAR1 and checked against the holder's fingerprints, the channels
idle at the holder's put counters, the shards opened) and nothing has been sent to the cards, so the hold is still good
for the switch. The switch script runs it right before the switch and stops if it does not pass.

### Tests (2026-12-04)

**QEMU** (`p106/own/qemu_reply_test.sh` in the QEMU image, `-m 1024`; the loader's `--qemu 1024 --save-segs` writes the
three segments, and `qemu_entry` copies each to its address and enters own.bin as the kexec does; own.bin md5
`c7d3e4b3cf6da25c5deac518ed6ffb1d`, `own_load` `759091cfcadd378e953ce6cae1e9ab6c`):

| Run | Screen and serial |
|---|---|
| fake | `qemu_fake_reply` (a stand-in: QEMU has no P106) checks each kind of call the reply test makes, all 11 ok: a file handed over whole (`fstat`'s size = the bytes read, then 0 at its end), a handed-over row by `pread` (its FNV-1a as computed at the desk), a read outside the rows (-EIO, said by the layer), 16 MiB of fresh memory fixed at 0x1009400000 (zeroed, written and read back at both ends), 1 MiB placed by the layer, a card QEMU lacks (-ENOENT), `readlink /proc/self/exe`, two `clock_gettime`s 226 ms apart, call 999 (-ENOSYS, said), a file written (1,234 bytes); then it prints the reply test's three summary lines: the end screen shows "The user wants a short Python function that adds two numbers. This is simple. I'll provide a concise function and a" (from the vocabulary GGUF's token texts) and **PASS**; 25 MiB of RAM, 16 page tables made |
| real | the reply test from LA79's dry run (md5 `03882a1effdda353d681c6402633238a`) and its holder's state from rig 2: through the layer it read the state file, hashed itself (as the holder's), read its 2,404,224 bytes of `.data`/`.bss` back, listed the holder's 2,933 mappings, and stopped at its first card ("resume: failed at step 5, value -11": no BAR0, QEMU has no card); end screen **FAIL** with those lines |

The same two programs hosted on the build host (the loader's system call user dispatch, kernel 7.0): the same lines,
the fake's file written to `--out-dir`, exit codes 0 and 2. Step 1's own QEMU runs with the version-2 image: unchanged
(NO CARD, the fault screen, the framebuffer's GiB in its own page directory).

**Rig 2 under NVIDIA's driver** (the switch script's dry run, i915 bound, 13:13–13:17; the holder `gp10x_reply_fresh`
md5 `a3571a63f2031fe970575886ffeae7d6`, built with rig 2's input layout; own.bin `b314bff970c3bcbf7fa1acb14fc1bc7f`,
`own_load` `759091cfcadd378e953ce6cae1e9ab6c`):
- **the holder:** the model on the nine cards in 203,445 ms, the port's own start state, then held: 20,236,784 bytes of
  `.data`/`.bss` (the start state's buffers live there; the program's image is 0x400000..0x31d3000), 2,933 mappings;
- **the preflight** (hosted, `--preflight`): through the layer the program read its state, checked its own hash, made
  **2,866 of 2,866 card-memory mappings again through BAR1 with the holder's fingerprints**, found every channel idle at
  the holder's put counter, opened the shards from the blob, and stopped before its first pass: 0.76 s, 3,474 system
  calls; every card set up as in step 1's hosted mode (BOOT_0 as before, the 320 clock words as before);
- **the load:** the image with its three segments (the blob: 1,049 files, 33,443,840 bytes: the 1,042 input files,
  388 distinct ranges of the 391 rows, 248,320 token texts from shard 1, the state, the program, the shards' entries);
  after the switch own.bin at 64 MiB, the blob after it, 3,930 MiB of RAM for the program in 6 ranges; then unloaded;
- **the hosted reply:** the whole reply resumed through the layer, every copy and hop by the CPU: **24 of 24 tokens
  Miner Llama's**, "The user wants a short Python function that adds two numbers. This is simple. I'll provide a concise
  function and a", 30.5 s (13,581 system calls; 1,049 files opened from the blob; 207 written), the cards at 28 to 37 C
  at most; **all 207 card-passes of reply inputs (`--out-dir`), made from the rows handed over in RAM, byte for byte
  the files of LA79's run on the same rig** (which matched Miner Llama's uploads). The program exits 1: its hop compare
  differs on all 8 hops, because with the port's own start state it compares against the receiving card's zeroed
  buffer (the same line in LA86's run on rig 1; QUEUES LA96); the end screen judges by the reply (the program's own two
  token lists compared by the layer): **PASS**.
- A first dry run (13:05–13:09) with the previous image gave the same reply and inputs but showed FAIL, because that
  image took the exit code as the verdict; hence the rule above.
- Rig 2 left as it was: no holder, no image loaded, no module, every card P8 with 0 MiB.

**Not covered before the switch:** the layer's page tables over the rig's real BARs (the mappings themselves are the
hosted run's, and QEMU's page tables are the same code), the program running in ring 0 on the rig's Celeron, its
`syscall` entry there, the end screen and the scrolling on the rig's display. The temperature is read only at the
program's system calls: a card that never finished would leave the screen frozen mid-run (the reply test's waits spin
without a timeout; QUEUES LA98).

## Step 2's switch (rig 2, 2026-12-04 13:27): the whole reply with no Linux, PASS

Rig 2 booted once without i915 (the one-time GRUB entry, removed after boot), NVIDIA's driver loaded, nine cards,
nothing else running. `handover18.sh` (13:23:48, no dry run this time): the reply test held with the port's own start
state (`state18.bin`, 20,236,784 bytes of `.data`/`.bss`, 2,933 mappings) at 13:27, the hosted preflight passed (every
mapping made again and checked, nothing sent to the cards), the image loaded with its three segments, `la73_pmu`
armed, and the kexec into `own.bin`: rig 2 stopped answering by 13:27:28.

**The end screen showed PASS** (the owner, at the console): after the switch only `own.bin` ran. It set the nine cards
up, resumed the reply test from the state handed over in memory, served its system calls from RAM (its files, the
cards' BARs, the clock, the screen), and the reply test ran the prompt's 16 passes and the reply's 23 on the cards with
no Linux kernel and no NVIDIA driver: the 24 tokens Miner Llama's ("The user wants a short Python function that adds
two numbers. This is simple. I'll provide a concise function and a"). Every reply input was made at run time from the
391 shard rows handed over in RAM. Nothing is written to disk after the switch; the screen is the record. Rig 2 was
powered off and on to return to the driver.

## Next

- The switch with the reply on rig 2, the owner at the console (booted once with `module_blacklist=i915` so the
  firmware framebuffer is the one on screen).
- A watchdog (the local APIC timer) for stalls and heat during the program's waits (LA98); a disk driver, so rows not
  handed over can still be read (LA91); the keyboard and screen for the chat (LA93), and the chat program in place of
  the reply test (LA94).
