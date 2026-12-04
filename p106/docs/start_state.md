# The port's own start state (LA86, toward M3)

The reply test ([reply.md](reply.md)) wrote Miner Llama's 24-token reply, but each card's buffers started from
Miner Llama's memory dump taken just before the prompt (census r15's window-1 "before" dumps: 72 files, 4.8 GB). So
the port could not run without a file of Miner Llama's run. This page names every non-zero byte of those dumps, shows
which ones the prompt's first pass needs, and makes those with the port's own code: **every buffer zeroed, and the
pool tables given the rows the server's warm-up leaves.** No dump is read for the state any more.

## What the dumps hold

Each card has eight buffers in the window (the weights are not dumped; the port loads them from the shards).
`p106/tools/launch_census/start_state.py map` gives each its role from the census's own events (which kernels point
into it, how it was allocated and filled) and follows each non-zero range back to the event that wrote it:

| Buffer (per card) | Bytes | Non-zero before the prompt | Why |
|---|---|---|---|
| the compute buffer (ggml's graph allocator) | 95.2–112.4 MB | 1.27–1.58 MB | the prompt's first pass's own uploads (sent just before its first launch), the hop it received (cards 1 to 8), and tensors of the server's two warm-up passes left at their places |
| ggml-cuda's memory pool (the mapped part) | 2 MiB | 0.5–44 KB | the warm-up's quantized activations and attention scratch |
| the pool tables (the sparse attention's key pools) | 661,760 | 256 B on every card | the warm-up's 64 padded rows: cell 0, members 256, 256, 256, 256 |
| the K/V cache, the indexer's key cache | 68–538 MB | none on cards 0 to 2; cells 0 and 1 of each layer on cards 3 to 8 | the second warm-up pass's rows |
| the Gated DeltaNet states | 3.3–16.7 MB | none on cards 0 to 2; 3.2–16.1 MB on cards 3 to 8 | the second warm-up pass's states |
| flash attention's counters | 4,096 | none | zeroed at allocation; the warm-up's sparse kernel leaves them at zero |
| the pool's growth inside the window (no dump) | 4 MiB | none | snap_fresh.sh's zeros |

All nine cards together: 80,645,027 non-zero bytes. By what the first pass does with them:

| Bytes | What | The first pass |
|---|---|---|
| 2,304 | the pool tables | reads them: made by the port (below) |
| 59,439 | its own uploads (inputs) | the port's input code writes them before the pass, as it always did |
| 344,486 | its hop in | the port carries it from the card before, as it always did |
| 67,549,646 | warm-up states (cards 3 to 8) | its `fill_kernel` launches zero every layer's whole state before the convolution or the delta net reads it |
| 38,056 | warm-up K/V and indexer rows (cards 3 to 8) | writes cells 0 to 3 (the rope with row indices, `k_set_rows`) before attention or the indexer reads them |
| 12,302,506 + 348,590 | warm-up tensors in the compute buffer and the pool | 203,549 bytes never touched; for the rest the pass's first pointer into it (or at most 256 KiB below it) is a write |

**Why the caches and states of cards 3 to 8 hold warm-up rows at all:** after its warm-up the server clears the
caches and states (`llama_memory_clear`, then `llama_synchronize`), and the census shows the clears' memsets on every
card after the warm-up's launches. But ggml-cuda clears a buffer with `cudaMemsetAsync` on `cudaStreamPerThread`,
which is not ordered after the cards' own (non-blocking) streams; on cards 3 to 8 the second warm-up pass was still
waiting for its hop when the memsets ran, so its rows landed after them (an inference from the dumps: cleared on
cards 0 to 2, not on 3 to 8). Which cards keep rows depends on timing; it does not matter, as above.

**Nothing of the warm-up is read before the pass writes it.** Beyond the range-by-range account above, a
def-before-use check over window 1 on every card (`start_state.py map`): of the 3,690 pointers window 1's launches
read in the compute buffer and the pool (and its copies' sources), 3,530 point at bytes window 1 wrote before (the
same address as an earlier write, or inside an earlier copy, its uploads or its hop) and 160 are views into a tensor
an earlier write began just below (the convolution output's q, k and v thirds, the concat's columns, the rows of a
gather); none points at anything else. The persistent buffers are covered by the fills and row writes above.

## How the port makes it

`00-engine/kernels/sm61/gp10x_fresh.asm`:
- `gp10x_fresh_tables`: the pool tables as the warm-up leaves them, by running the warm-up's passes (two passes of 2
  tokens at position 0, from `prompt_inputs.py`) through `gp10x_pass_small` on a zeroed state: its host copy of the
  tables is then the devices' first rows (the same code that makes every pass's table update, so the two agree).
- `gp10x_fresh_fill`: one buffer zeroed by the copy engine (1 MiB of zeros from host memory, then copies within the
  card from its zeroed start, doubling, at most 64 MiB a copy), and on the card's tables buffer the rows' cells at its
  start and their members after the 33,088 rows' cells (int32 [1, rows] and [4, rows]; rows = the 32,832 table rows
  and the update's padding rows, which stay zero).

Which buffer holds the tables comes from the census's launches (`start_state.py inc`: the buffer the indexer's `R`
and the top-k mask's `blocks` point into, rows checked against its size), written into `start_state.inc` with the
warm-up's passes.

**The reply test from the port's start:** `FRESH=1 rig/build_reply.sh` builds `gp10x_reply_fresh`
(`gen_reply_test.py --fresh`, `gen_fresh.py`): the reply test with `gp10x_fresh_fill` where it read each buffer's
dump. Its compares are the reply test's, with one rule more: a word that differs where the port's word is zero (its
start) and Miner Llama's is still what its window-1 "before" dump held is a warm-up leftover neither run touched; it
is counted apart ("and N words of Miner Llama's warm-up leftovers") and not as a difference. The dumps are read for
that rule only. The tables' buffer has no such rule.

## The desk check

`p106/tests/load/check_fresh.sh` (in `check_all.sh` as `fresh`, with census r15's window 1, its kernel table and
prompt inputs): `gp10x_fresh.asm` on the fake driver for each card, every buffer filled with 0xA5 first, then read
back and compared with the dumps (`start_state.py check`): the tables' buffer, the counters and the window's new
buffer byte for byte; every other byte the dump's, or zero in the port's where the dump's is not. And the census's
account above: the tables equal the desk reference (`pass_bookkeeping.py`) on all nine cards, no leftover read first,
no read of anything window 1 did not write.

| Card | Bytes the dump's | Bytes zero in the port's, not in the dump (uploads, hop, warm-up) | Ranges |
|---|---|---|---|
| 0 | 455,543,051 | 1,518,581 | 202 |
| 1 | 803,984,252 | 1,621,764 | 198 |
| 2 | 454,780,785 | 1,389,455 | 197 |
| 3 | 794,330,240 | 11,275,776 | 203 |
| 4 | 438,639,442 | 14,262,190 | 198 |
| 5 | 438,691,814 | 17,478,426 | 198 |
| 6 | 791,363,726 | 10,973,682 | 202 |
| 7 | 438,691,317 | 17,478,923 | 198 |
| 8 | 438,452,906 | 4,643,926 | 163 |

Every tables buffer byte for byte; no buffer wrong. Three negative controls on card 0 are refused: only the first MiB
zeroed (6 buffers wrong), the members one row early, no tables (the tables' buffer wrong).

## What rests on the rig

The desk shows the state the port makes and that the first pass never reads what it leaves out, from the census's
pointers. That the cards then compute Miner Llama's bytes is the rig's to show: `gp10x_reply_fresh` on rig 1 with
census r15, the 24 tokens and every compared buffer against Miner Llama's after the prompt's first, second and last
pass and the reply's first and third (as LA76, where the only differences were card 8's radix top-k candidate order),
the warm-up's leftovers counted apart.

**Left:** that rig run; the start state for other pass shapes and longer contexts is the same (the warm-up is fixed),
which LA84's census can confirm with `start_state.py map` on its own window 1.
