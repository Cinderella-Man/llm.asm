# The hold and the resume (LA79)

[reply.md](reply.md) runs Miner Llama's whole reply on the nine cards under NVIDIA's driver. The next step is the same
reply with no driver at all: the model loaded and set up under Linux, then a kexec into a system without the driver,
and the port carries on with what is on the cards. The cards keep their memory, their page tables and their channels
through the switch; what the process keeps (its .data and .bss, its mappings) does not survive it. This page is how the
port saves that at a resume point and makes it again in a new process, from a file and from the cards themselves,
with no driver call.

## The pieces

`00-engine/kernels/sm61/gp10x_resume.asm`:
- **`gp10x_hold_save(state file)`**: at the resume point, writes the program's .data and .bss, its mappings
  (`/proc/self/maps`, each sorted into a kind) and the list of its open files to the state file;
- **`gp10x_hold_wait()`**: waits for signals and never returns, so the cards stay held;
- **`gp10x_resume(state file, paths)`**: in a new process of the same binary, reads .data and .bss back and makes
  every mapping again at its address;
- **`dma_any(dst, src, bytes)`**: `gpu_dma_copy` before a resume, a copy by the CPU after it.

The state range is .data and .bss from `g_state_lo` to `g_state_hi`: `gp10x_state_lo.o` is linked first and
`gp10x_state_hi.o` after every object but `gp10x_resume.o`, whose own state comes after the range and is never saved
or read back. The resumed binary must be the holder's byte for byte (its hash is in the state file).

**The mappings, by kind:**

| Kind | In the holder | In the resumed process |
|---|---|---|
| file | the GGUF shards (`gguf_open` maps each whole) | the same file mapped again (a path given to `--resume` with the same file name is taken instead) |
| system memory | the driver's mappings of the computer's memory (`/dev/nvidiactl`): staging buffers, the copy channel's push buffer | fresh anonymous memory: nothing on the cards reads it after the resume, since every copy goes through `dma_any` |
| card memory | the driver's BAR1 mappings of card memory at the allocation's GPU address (`/dev/nvidia<n>`): the GPFIFO rings, the code arena, each module's globals and constant banks, the launch slots and command buffers | BAR1 (`resource1_wc`) at the offsets BAR1's own page table maps those pages at: the card's page tables give each page's place in card memory, BAR1's page table (register 0x1704, read through BAR0's memory window) walked over the whole BAR1 gives the reverse |
| USERD | each channel's USERD page (`/dev/nvidia<n>`) | BAR1's USERD area (register 0x2254, 512 bytes a channel), the channel found by its ring in the channel table |
| other | the binary, its stack, vdso | left to the new process |

**The checks:** the binary's hash; for each card its channels found by their rings, its page directory in card memory
in the version 2 format; each card-memory mapping's first 256 bytes against a fingerprint the holder took; each
channel idle with GPPut at the holder's put counter.

**`dma_any` after a resume:** host memory is copied directly, card memory the CPU has mapped through that mapping,
other card memory through BAR0's 1 MiB window at the address the card's page tables give (4-byte reads and writes;
a byte at an unaligned end read, merged and written back). The window register is put back after every call.

**Open files** are listed in the state file but not opened again: a program opens its files after its resume point
(the reply test opens shards 1 and 3 in `reply_setup`, after it).

## The reply test as the holder

`gen_reply_test.py` (LA79 part):
- the launch slots and command buffers are in card memory (`GPU_ALLOC_CPU | GPU_ALLOC_WC`, no `GPU_ALLOC_SYSMEM`),
  so after the setup nothing on the cards reads the computer's memory: the GPFIFO rings were in card memory already,
  the semaphore a flush waits on is in the command buffer;
- `--hold <state file>`: at `.setup_done` (the model loaded, the modules, every record's buffers filled with Miner
  Llama's state before the prompt) the state is written and the cards held until the process is stopped; without it
  the test runs the whole reply as before;
- `--resume <state file> <shard 1> <snapshot folder> <shard 3>`: `gp10x_resume`, then this run's paths into the
  holder's state, then a jump to `.setup_done`; from there the test runs as it would have, its copies through
  `dma_any`, no buffer compared (the after dumps are 20 GB, too much for the memory window);
- an after dump that is absent is skipped and counted, in any run; with skips the verdict is the reply (exit 0 when all
  24 tokens are Miner Llama's).

`rig/build_reply.sh` links the three new objects.

After a resume each card's copy push buffer pointer (`GPU_INIT_PB_VA`) is cleared, so a `gpu_dma_copy` that bypasses
`dma_any` faults at once instead of handing the copy engine the holder's system memory (the second try below).

**With no driver bound** (after the switch) `gp10x_resume` also turns each card's bus mastering on again and gives it a
flush page of the new system (register 0x100c10, a locked page found through `/proc/self/pagemap`), as the channel
test after the switch needed; under the driver it leaves both alone.

## The dry run under the driver (rig 2, 2026-12-04)

The holder and the resumed process on the same cards, both under NVIDIA's driver, no switch: the holder loads the
model and census r15's state before the prompt (its window-1 "before" dumps; no after dumps on that rig, so the
holder's own compares would be skipped too), writes its state and holds; while it holds, the same binary with
`--resume` takes over the cards. Built with Miner Llama's router order (`--cublas-router`) and the rotated input copies,
as in [router_order.md](router_order.md); binary md5 `03882a1effdda353d681c6402633238a`.

**The holder:** the model on the nine cards in 201,443 ms, then the state file: 3,599,729 bytes (2,404,224 of .data and
.bss, 2,933 mappings: 3 files, 36 of system memory, 2,866 of card memory, 18 USERD pages, 10 left to the new process),
0 open files.

**The resume:** every card found from its own registers and tables (compute channel 8, copy channel 9, USERD at BAR1
+0xfdf1000 on all nine; BAR1 maps 11,408 to 12,352 pages of card memory a card); all 2,866 card-memory mappings made
again through BAR1 (2,866 runs), **2,866 fingerprints of 2,866 as the holder's**; every channel idle with GPPut at the
holder's put counter (compute 1, copy 7,694 to 17,836).

**The run, from `.setup_done`:** the prompt's 16 passes and the reply's 23 on all nine cards, every copy by the CPU:
- after the prompt's first pass **all 8 hops byte for byte Miner Llama's** (the test compares each card's hop out with
  the hop Miner Llama's run delivered, which the next card's "before" dump holds);
- **the reply: 24 of 24 tokens Miner Llama's**: "The user wants a short Python function that adds two numbers. This
  is simple. I'll provide a concise function and a" (exit 0);
- **card 8's results bit for bit the run under the driver** of [router_order.md](router_order.md) (LA76's, rig 1): all 96
  result lines (24 draws: the token, the logits, the probabilities, the candidates), the first logits 25.5269 / 25.5106;
- 32 s from the start of the resumed process to its end, the resume included (a single run, cards at the clocks the
  driver left; not a speed measurement).

**The reference** (the same binary without `--hold`, right after: the whole reply in one process, copies on the copy
engine, the launch slots and command buffers in card memory): the same 8 hops, 24 of 24 tokens, card 8's 96 result
lines and all 207 card-passes of the reply's inputs (`reply_in/`) byte for byte the resumed run's; 269 s, the
model's load (201,185 ms) included.

**Did not work first:**
- **Try 1:** BAR1's reverse table (card-memory page to BAR1 page) is one card's, and the first version built all nine
  before making any mapping, so card 0's mappings were looked up in card 8's table; the first 38 matched (the cards
  place their early allocations alike, and the fingerprints agreed), the 39th was not in it. Now each card's table is
  built right before that card's mappings.
- **Try 2:** the generator replaced `call gpu_dma_copy` only where no comment followed it, so four copies (the hop out,
  the hop compare, the unaligned copy's two halves) still went to the copy engine; the first, card 0's hop out after
  the first pass, waited for ever on a semaphore in fresh anonymous memory (the copy engine read the holder's old push
  buffer). Now all 15 copies go through `dma_any`, and the guard above stops any other.

## After the switch (rig 2, 2026-12-04 10:49–10:55): the whole reply with no NVIDIA driver

The same binary (md5 `03882a1effdda353d681c6402633238a`), the owner at the rig's console for the disk passphrase:
- **Before the switch** (`handover15.sh`): the restart image loaded first; the reply test loaded the model and census
  r15's starting state under the driver (the model on the nine cards in 200,763 ms) and held at its setup's end
  (`state15.bin`: 2,404,224 bytes of `.data`/`.bss`, 2,933 mappings: 3 files, 36 of system memory, 2,866 of card
  memory, 18 USERD pages); every card was in P0 at the switch, graphics 1,354 MHz (card 8: 1,898 MHz), memory
  4,006 MHz; our module armed to hold the cards' PMUs in reset after the driver's shutdown; then the kexec into the
  same kernel with NVIDIA's modules blocked (no `/dev/nvidia*` after it).
- **After the switch** (`resume15.sh`, the owner had typed the passphrase): with no driver bound, each card's bus
  mastering turned on and a flush page set (the first run of that path); all 2,866 card-memory mappings made again
  through BAR1 with 2,866 of 2,866 fingerprints as the holder's; both channels of every card idle at the holder's put
  counters; then the prompt's 16 passes and the reply's 23, every copy and hop by the CPU.
- **Result: all 24 tokens Miner Llama's** ("The user wants a short Python function that adds two numbers. This is
  simple. I'll provide a concise function and a"), exit 0; 31.3 s from the resumed process's start to its end (one
  run, the CPU's copies and hops; not a speed measurement). Buffer compares skipped (no dumps after a resume): the
  check is the reply.
- Back to the driver: a reboot at the console, as after every switch.

So the engine now answers on the nine cards after Linux has dropped NVIDIA's driver: the model and the starting state
are loaded under the driver, and everything after the switch is the port's own code talking to the cards' registers
and memory.
