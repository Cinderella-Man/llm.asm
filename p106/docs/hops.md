# Handing the hidden state from card to card

**Result (2026-12-03):** both forms of the hop between cards that QUEUES row LA33 asks for are built and run on the
fake driver (`p106/tests/fakerm/`). The **CPU-relayed form** (Miner Llama v5's kind: a card writes its result to host
memory, the CPU passes it on) is the chain in `gp10x_multi_test.asm` (64 KiB through all nine cards). The
**CPU-free form** is new: card *i* writes into a host buffer it shares with card *i*+1 (`gpu_share`) and releases a
semaphore there; card *i*+1's channel acquires that semaphore and only then reads the buffer. All nine cards' work is
submitted at once, the last card first, and the bytes arrive intact. Every card waited on the one before, and four
hops with a known mistake are each refused. The rig run, with the real hop payload and its timing, is LA33r.

## How a host buffer becomes visible to two cards

`gpu_share(va, size, hMemory, other card)` in `00-engine/kernels/sm61/nvrm_gp10x.asm`, for a system-memory
allocation of the selected card (CPU-mapped at its GPU address):

1. `NV_ESC_RM_DUP_OBJECT` duplicates the memory object under the other card's device. NVIDIA's 580 source allows
   this for system memory: the duplicate shares the original's memory descriptor (`memCopyConstruct` in
   `src/nvidia/src/kernel/mem_mgr/mem.c`); only video memory checks for peer access (`vidmemCheckCopyPermissions`),
   which these cards lack, so the shared buffer must be host memory.
2. `NV_ESC_RM_MAP_MEMORY_DMA` maps the duplicate into the other card's VA space at the same address.
3. `UVM_MAP_EXTERNAL_ALLOCATION` maps it for the other card's GPU in the one UVM address space all cards share (the
   external range was created when the memory was allocated).

The hop then needs only methods both cards already have: the copy engine's copy (new helper `gp10x_push_copy`, with
the flush bit so a release after it is seen after the data; checked against NVIDIA's `clc1b5.h` in
`check_launch.sh`), and the host semaphore release and acquire (`SEMAPHOREA`–`D`).

```
card i   (copy channel): copy VRAM_i -> H_i.data;  release H_i.sem = k
card i+1 (copy channel): acquire H_i.sem >= k;     copy H_i.data -> VRAM_i+1; ...
```

## Tests

`gp10x_hop_test.asm` on the fake driver with 9 and with 3 cards: card 0 copies 64 KiB into its VRAM and out to its hop
buffer; each later card waits on the hop buffer before it, copies through its VRAM to its own hop buffer; the last
card writes to its output. The fake GPU runs channels last-made first, so work that should wait finds its input not
yet there, and only the semaphores can order it.

| Check | 9 cards | 3 cards |
|---|---|---|
| the bytes at the end equal card 0's | yes | yes |
| violations of what the driver and the GPU accept | 0 | 0 |
| hop buffers duplicated to the next card's device (system memory) | 8 | 2 |
| each card reads the very buffer the card before wrote, at the same GPU address | yes | yes |
| cards that waited on their semaphore | 8 of 8 | 2 of 2 |

**Negative controls** (each must be refused):

| Mistake | Refused with |
|---|---|
| the hop buffer not shared | card 8 reads a VA its VA space does not have |
| the owner's handle mapped on the next card, no duplicate | memory of card 0 mapped into card 1's VA space |
| the hop buffer in VRAM | dup of card 0's VRAM to card 1 needs peer access |
| no semaphore wait (the acquire replaced by a release) | the bytes at the end differ |

A first run of the fake GPU took channels in card order, and there the missing wait went unnoticed: the input was
always ready in time. Running channels last-made first made that control fail as it should. The run also showed that
an acquire inside a four-method header (as `SEMAPHOREA`–`D` are sent) must be resumed where it stopped, which the fake
now does.

## The hop's time (2026-12-03, ready for the rig)

`gp10x_hop_test` also times the chain once the checked run has passed: 20 runs at Flash-Next's decode hop size
(10,880 bytes: 4 streams × 2,560 values in Q8_0) and 20 at 64 KiB, each run's output cleared before and compared after,
outside the clock. Per size it prints the mean and least time a run (N − 1 hops, every card copying into its VRAM and
out to its hop buffer, and the host submitting N push buffers) and the mean a hop:
`hop timing, 10880 bytes through 9 cards: mean … us a run, least … us; mean … us a hop`. On the fake driver the times
mean nothing (every method is traced); the fake-driver suite checks the 41 runs' copies (two a card each, each card
reading the buffer the card before wrote). On the rig this is the first number for LA33r, against the v5 mailbox.

## Open (for the rig)

- The 580 driver accepting the system-memory duplicate across two P106s and UVM mapping it for the second GPU
  (the source says yes).
- The payload Flash-Next moves: 4 streams × 2,560 values, cast to Q8_0 at each boundary as Miner Llama's
  `LLAMA_HOP_CAST=q8_0` does (a kernel on card *i*), and the hop's time on PCIe 1.0 x1 links against the v5 mailbox.
- Whether card *i*+1's compute channel should read the hop buffer directly instead of copying it to VRAM first.

## On a rig (2026-12-03, rig 2)

The CPU-free hop works on real cards: whole hops at the decode size take 138 µs a hop through nine cards (1,106 and
1,108 µs a run in two loads); in 2, 4 and 8 chunks the chain's mean falls to 94, 79 and 76 µs a hop, but there the
chunks also pipeline across cards, which a decode cannot.

**One hop alone** (the test built for two cards, against nine): a whole one-token hop (10,880 bytes) takes 122.6 µs and
a whole four-token verify hop (43,520 bytes) 444.6 µs, which is the bytes at the card's link speed (188 MB/s in, 212
out) plus 8 to 14 µs. Miner Llama v5's staged ring moves the same bytes in 126.7 µs (one token) and 336.9 µs (four
tokens in 4 chunks). Without the CPU the hop is no cheaper at one token: the PCIe 1.0 x1 link is the floor. What a hop
can still gain is overlap of card *i*'s copy out with card *i*+1's copy in (chunks), at best about the slower
direction plus one chunk (est. 231.5 + 25.6 µs at 8 chunks for the verify hop).

**The hop alone, chunked** (the test built with `-DHOP_ONLY`: card 0's bytes in its VRAM before the clock, card 1's
checked after it): one token 110 µs in 2 chunks (all three loads; Miner Llama v5: 126.7) and four tokens 323, 324 and
324 µs in 4 chunks (Miner Llama v5: 336.9). The CPU-free hop is faster at Miner Llama's own best chunk counts, by est.
0.1 ms a verify pass over eight hops. Each chunk costs est. 7 µs beyond its bytes, so 8 chunks lose to 4; the copy
channel's semaphore acquire retry is the suspect (QUEUES LA48). Details in [first_light.md](first_light.md).
