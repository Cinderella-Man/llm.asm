# Reading the n-gram table from the SSD with no Linux (LA91)

[own_program.md](own_program.md) runs Miner Llama's whole reply on the nine cards after a kexec into our own program,
with no Linux and no NVIDIA driver. Everything that reply read at run time was handed over in RAM: for its 23 reply
passes, 391 rows of the model's shards. A reply that draws any other token, and every chat, reads rows nobody could
hand over in advance: per token 16 rows of 90 bytes at hashed places in the 28.8 GB n-gram table
([ngram_rows.md](ngram_rows.md)), which stays on the SSD (the rig has 4 GB of RAM). So `own.bin` reads the table from
the disk itself.

The rig's 64 GB M.2 drive is SATA on the chipset's AHCI controller (Sunrise Point-LP, `8086:9d03`); the table's file
lives on the root filesystem, which is ext4 on an LVM logical volume on a LUKS2 volume (`aes-xts-plain64`, a 512-bit
key, 512-byte sectors) on the drive's third partition. After the switch there is no filesystem, no LVM, no dm-crypt
and no SATA driver, so the program needs four things: where the file's bytes are on the drive, a driver to read them,
the decryption, and the reads wired into its system-call layer.

## The pieces

| File | What it is |
|---|---|
| `p106/tools/table_map.py` | the sector map, made under Linux before the switch from read-only steps |
| `p106/own/own_disk_load.c` | the loader's part (`own_load --disk`): the map and the key into the blob |
| `p106/own/own_ahci.asm` | the AHCI driver: the controller taken over, IDENTIFY, reads only |
| `p106/own/own_xts.asm` | AES-XTS with AES-NI, as dm-crypt decrypts |
| `p106/own/own_disk.asm` | the layer's part: the disk record, a page cache, the reads, the rows asked for ahead, the check |
| `p106/own/own_disk.inc`, `own_disk.h` | the disk record and the blob's disk files (one layout, checked on both sides) |
| `p106/own/disk_image.sh`, `../docker/Dockerfile.disk` | the test disk, built the way the rig's is (LUKS2, LVM, ext4) |
| `p106/own/qemu_disk_test.sh`, `qemu_disk_reply.asm`, `disk_plan.py` | the QEMU bench and its stand-in for the reply test |
| `p106/tests/disk/` | AES-XTS against dm-crypt; the driver's read-only guard |

Hooks elsewhere are a few lines: `own.asm` includes the disk code and its variables; `own_layer.asm` sends reads of a
disk file to `disk_file_read`, shows every read to `disk_watch` first, maps a disk file as absent (it is read by
`pread`), serves `posix_fadvise`, calls `disk_init` before the program starts and `disk_summary` on the end screen;
`own_load.c` takes the options and lays the disk files out in the blob; `handover_rows.py --draft` writes the reply's
tokens for the rows asked for ahead.

## The map (`table_map.py`)

Run under Linux before the switch, as root, with read-only steps only:

1. the file's extents by `FIEMAP` on the file opened read-only (no sync flag), cross-checked with `filefrag -v`; a hole
   or an unwritten, encoded, inline or delayed extent is refused;
2. each device-mapper layer below the filesystem from `dmsetup table` without `--showkeys` (a hex key is masked by
   dmsetup and a key in the kernel's keyring is only named; the tool refuses to go on if a key is ever shown): linear
   segments are followed (an extent that crosses a segment boundary is split), the crypt layer gives the cipher, the
   key's size, the IV offset, the payload offset and the sector size (and `iv_large_sectors`); only linear and crypt,
   one crypt layer, `aes-xts-plain64` and no integrity option are understood;
3. the partition's start from sysfs, so every extent ends as the drive's own sector (LBA) and dm-crypt's sector number
   (for the IV);
4. the LUKS2 header by `cryptsetup luksDump` (without `--dump-volume-key`): its data offset, cipher, sector size and
   key size must be the table's;
5. the drive: its AHCI controller (PCI address, ABAR) and port from sysfs, its size, model and serial; logical sectors
   must be 512 bytes;
6. with `--ple <first shard>`, the n-gram table's layout from the GGUF headers (the `qwen4exp.ple.*` constants, the
   offsets and row sizes of `token_embd` and `per_layer_token_embd`).

The output is text: `disk_*` lines, one `crypt` line, then per file a `file` line and an `x <file offset> <bytes> <LBA>
<dm-crypt sector>` line per extent, and the `ple` line. It never holds key material. The file is mapped by its real
path; the path the program opens (a symlink) is given after `=`.

## The handover

`own_load --disk <map>` makes each mapped file a disk file of the blob (`FK_DISK`: its size, its extents; the rows of it
that `--rows` hands over stay as the rows to check the disk's against) and adds the record `/own/disk` (`own_disk.inc`):
the controller and port, the drive's size, model and serial, dm-crypt's parameters, the n-gram layout, a draft list
(`--disk-draft`) and the volume key.

**The key.** `--disk-key-stdin` reads it from standard input as `cryptsetup luksDump --dump-volume-key` prints it, so it
goes from cryptsetup through a pipe into the loader, whose memory is then locked (`mlockall`, never swapped), and from
there only into the kexec segment, which the kernel copies into its own memory; the loader wipes its copies after
`kexec_load`. It is never written to a file, printed or logged, and the loader refuses `--disk-key-stdin` together with
anything that writes a file (`--save`, `--save-segs`). After the switch it exists only in `own.bin`'s memory.
`cryptsetup` asks for the disk's passphrase on the terminal, so someone at the rig's console types it.
`--disk-key-file` is for the test disks only.

## After the switch: the AHCI driver (`own_ahci.asm`)

`own.bin` takes the controller over as the AHCI 1.3.1 specification describes (sections 10.1 to 10.4): memory decoding
and bus mastering on in PCI (Linux's shutdown cleared bus mastering, as for every device), INTx and MSI off (the program
polls; it runs with interrupts off), `GHC.AE` set and `GHC.IE` clear, the BIOS handoff if the controller asks; the port
stopped (`PxCMD.ST` cleared and `CR` awaited, then `FRE` and `FR`; Linux's shutdown has already stopped it, but a
firmware may not have), or, if it does not stop within 500 ms, the whole HBA reset with `CAP` and `PI` written back (the
firmware programs them; Linux does the same); the command list (32 slots), the received-FIS area and the command
tables in the program's own RAM; `PxSERR` and `PxIS` cleared, port interrupts off; FIS receive on; spin-up and power-on
if the HBA has them; COMRESET of the link (`PxSCTL.DET` 1 for 10 ms, then 0; the drive keeps its data; Linux resets the
link the same way at every boot), the link and the drive's first status awaited; the port started.

Then IDENTIFY DEVICE: the drive's serial must be the map's, its model must begin with the map's (Linux shows the first
16 characters), its size must be the map's and its logical sectors 512 bytes, or nothing is read at all. Reads are
READ FPDMA QUEUED (NCQ) with up to 32 in flight when both the HBA and the drive support it, else READ DMA EXT, queued in
the command list and run one after another. A failed read (an error bit in `PxIS`) or one taking more than 5 s stops
the disk: every later read answers -EIO.

**Read-only by construction.** `ah_issue` is the one place a command is built and issued, and it refuses every ATA
command but IDENTIFY DEVICE (`0xec`), READ DMA EXT (`0x25`) and READ FPDMA QUEUED (`0x60`); the command headers it writes
have the write bit clear. `p106/tests/disk/check_readonly.sh` offers `ah_issue` all 256 ATA command codes on a fake
port (253 refused without touching it, the three reads issued with the write bit clear) and checks the source (`PxCI`,
`PxSACT`, the FIS's command byte and the command header are written nowhere else). The QEMU bench reads QEMU's own trace
of the commands the drive executed.

## AES-XTS as dm-crypt (`own_xts.asm`)

`aes-xts-plain64`: the 64-byte volume key is K1 (data) and K2 (tweak), each an AES-256 key (a 32-byte key: AES-128).
Each crypt sector is one XTS unit; its tweak is AES-Enc_K2 of the IV, the sector number as a little-endian 64-bit value
padded to 16 bytes. The sector number counts dm-crypt's 512-byte sectors plus the table's `iv_offset`, in sector-size
units only with `iv_large_sectors` (LUKS2 with 4096-byte sectors counts 512-byte units: the test disk's table has no
`iv_large_sectors`). Block j of a unit decrypts as AES-Dec_K1(C xor T_j) xor T_j with T_j = T_0 x^j in GF(2^128), so
the blocks are independent once their tweak is known: a read decrypts only the 16-byte blocks it needs (a 90-byte row:
7 blocks instead of a 4 KiB page). AES-NI and SSE2 only, as on the Celeron 3865U (`check_isa.py --profile kbl`).
`p106/tests/disk/check_xts.sh` decrypts sectors read raw from the test disks and compares them with the same sectors
read through Linux's dm-crypt.

## The layer's part (`own_disk.asm`)

- **The cache:** 2,048 pages of 4 KiB (8 MiB, 512 sets of 4), holding the drive's bytes still encrypted; a page is read
  with one command (8 sectors) into its place in the cache, and a read of the program decrypts what it needs from there
  straight into the program's buffer. A page in flight is never evicted.
- **A token's rows together:** every read the layer serves passes `disk_watch` first. A read of a token's row of
  `token_embd` in the first shard names the token; with its two predecessors (the engine's own `gp10x_ple_rows`) its 16
  n-gram rows are known, and all of their pages are asked for at once, before the program reads the first of them: with
  NCQ they are in flight together.
- **The next token's rows ahead:** with a draft list (`--disk-draft`, written by `handover_rows.py --draft` from the
  reply's tokens; the stand-in for the MTP draft Miner Llama prefetches from, `LLAMA_DRAFT_PREFETCH`), the next token's
  rows are asked for as soon as this token's are, so they arrive while the cards run the pass. One guess a step; four
  wrong in a row and the draft is left. A wrong guess costs reads, never a wrong byte: every read comes from the disk
  by its offset. A program can also ask itself: `posix_fadvise(fd, offset, len, POSIX_FADV_WILLNEED)` on a disk file
  asks for those pages (Linux does the same with it).
- **The check:** before the program runs, every row Linux read and handed over is read again from the disk 16 at a time
  and compared byte for byte (and timed); every later read the program makes of bytes Linux also read is compared too.
  Then the cache is emptied, so the program's reads start cold.
- **If the disk fails** (not the map's disk, no link, a read error), a read Linux had also made is served from RAM so the
  program can go on and show how far it got; the end screen says so and its verdict is FAIL.
- **The end screen** adds the disk's lines: the drive and how it was read, the check, the program's reads (pages read,
  found read, found in flight, read on demand, asked ahead and used), per token the time its 16 rows waited.
- **Hosted** (`own_load --hosted`, under Linux), the AHCI controller is never touched: the loader reads the raw sectors
  (`--disk-dev`: the drive or a disk image, read-only), so the map, the decryption, the cache and the layer's part run
  under Linux exactly as after the switch. `--no-cards` lists no card: a disk-only dry run with the stand-in.

## Tests (2026-12-04)

**The test disks** (`disk_image.sh`, a privileged container of the disk image, every loop and device-mapper device
named and removed after): a 640 MiB GPT disk whose third partition starts at an odd sector (no 4 KiB alignment on the
disk), LUKS2 `aes-xts-plain64` with a 512-bit key (pbkdf2 for speed), LVM with the table's logical volume in two
segments around another volume, ext4 without `flex_bg`; the table file (304 MiB: a header of 4,194,301 bytes, then
3,495,253 rows of 90 bytes, row r beginning with r) written in pieces between filler files. One disk with 512-byte
crypt sectors and its key in the kernel's keyring (as the rig), one with 4096-byte sectors and a hex key.
`table_map.py` on each: 9 extents by FIEMAP, the same 9 by `filefrag -v`, 10 in the map (one crosses the LVM segment
boundary), the LUKS2 header as the table.

| Check | Result |
|---|---|
| AES-XTS against dm-crypt (`check_xts.sh`, the full references) | 255 of 255 sectors of each disk decrypted whole as dm-crypt's, and a random part of each decrypted alone; controls (IV one off, the key's halves swapped, the 4096 disk's IV in sector units) differ on every sector |
| the same on the 8 committed sectors of each disk (`check_all.sh`: `own_xts`) | 8 of 8, controls differ; 378 instructions, none outside the Celeron's |
| the read-only guard (`check_readonly.sh`: `own_readonly`) | 253 of 253 other ATA commands refused before touching the port; the 3 reads issued with the write bit clear; the source writes PxCI, PxSACT, the command byte and the header only in `ah_issue` |
| QEMU (`qemu_disk_test.sh`: `own_disk`), see below | every run as expected; the drive saw from own.bin only IDENTIFY and reads; both disk images unchanged |

**QEMU** (QEMU 8.2.2, `-machine pc -cpu max -m 1024`, an ICH9 AHCI controller at 00:04.0 with the disk on port 1;
`qemu_entry` enters `own.bin` as the kexec does, with the segments `own_load --qemu --save-segs` wrote). The stand-in
(`qemu_disk_reply`) reads the table as the reply test reads Flash-Next's: per token its row of `token_embd` from a fake
first shard, then its 16 rows (`gp10x_ple_rows`, made-up constants over the test table), each checked; then 2,000 rows
at random, 100 rows after `posix_fadvise`, a read across the file's end. "The rows Linux read": the first 4 tokens'
64 rows and 40 more (104), handed over in RAM.

| Run | Result |
|---|---|
| ncq512 | the controller taken over (PCI command 0107>0507, MSI off), the port reset and started, IDENTIFY as the map's, NCQ with 32 in flight; check 104 of 104 the same; the stand-in: 384 of 384 token rows and 2,000 of 2,000 random rows right; 24 tokens, rows asked for together for 24, draft asked ahead 24, fed 23 (one wrong on purpose); 64 of the program's rows compared with Linux's, all the same; PASS. The drive saw (QEMU's trace) one IDENTIFY and 2,542 NCQ reads from own.bin |
| dma4096 | the HBA reset path, READ DMA EXT, 4096-byte crypt sectors: the same results; 2,542 READ DMA EXT |
| guard | own.bin asks its own driver for a WRITE DMA EXT once: refused, not in the trace; the rest as ncq512 |
| badrow (control) | one of "the rows Linux read" changed by one bit: check 103 the same, 1 differ; the end screen FAIL |
| nodraft | no draft: the rows still asked for together from the third token on (its two predecessors needed), nothing ahead |
| wrongdisk (control) | the map names another serial: IDENTIFY only, not one read; the 64 rows Linux read served from RAM, the rest -EIO; FAIL |
| hosted | `own_load --hosted`, the raw sectors read by the loader from the image: the same results, PASS |

Time in QEMU (an emulated drive backed by a file on the build host: not a rig number), the last run: before the
program, the check's groups of up to 16 rows asked for together and read cold took 0.32 to 0.44 ms on average (at most
1.5 ms); in the stand-in, a token's 16 rows waited 0.04 to 0.13 ms on average with the next token's rows asked ahead
during the 5 ms pause, and 0.064 ms (at most 0.38 ms) without the draft; hosted (the loader's `pread` of the image),
0.001 ms.

**On a rig, read-only** (rig 1, idle, 2026-12-04 15:26: the same hardware and the same disk layout as rig 2):
`table_map.py --ple` on shard 3 took 1.3 s: 246 extents by FIEMAP, the same by `filefrag -v`; one linear LVM segment
(+2,048 sectors) on the dm-crypt device; `aes-xts-plain64`, a 64-byte key in the kernel's keyring (named, never read),
IV offset 0, 512-byte sectors, the payload 32,768 sectors into partition 3 (start 6,397,952), as the LUKS2 header says;
the drive on AHCI 00:17.0 port 1, 125,045,424 sectors. Every extent whole 4 KiB pages, together the whole file, every
LBA inside the LUKS payload (sectors 6,711,296 to 124,921,856 of 6,430,720 to 125,042,688); the n-gram layout from the
GGUF headers (`token_embd` at 461,159,264 with rows of 1,100 bytes, `per_layer_token_embd` at 192 with rows of 90 bytes,
320,001,536 rows; 3-grams, 8 heads, the multipliers, offsets and head sizes) exactly the reply build's. The rig swaps to
a swap file (on the encrypted root), which is why the loader locks its memory before it reads the key.

`check_all.sh`: the three new checks (`own_xts`, `own_readonly`, and `own_disk` with `DISK_IMAGES`) pass on the final
tree; the whole suite is run once by the main session after the batch lands.

## Next

- **On rig 2 (or rig 1), with the owner's OK for the key:** `disk_dry19.sh` (a disk-only dry run under Linux: the map, then the
  stand-in hosted with `--no-cards`, the raw sectors read by Linux from the SSD, own.bin's decryption and cache, the
  368 table rows Linux read for the reply compared, the time a token); then the switch with `handover19.sh` (the reply
  after the switch, shard 3 read by own.bin's driver from the SSD, every row compared with Linux's). Both need the
  disk's passphrase typed at the rig's console.
- The chat with no Linux (LA100): the chat loop instead of the reply test, the token rows of the first shard in RAM
  (about 273 MB, one `--rows` range), the table from the SSD as here; the drafted token from the MTP head as the
  draft list's place.
