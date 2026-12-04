# A token's time on the port: where it went, and Miner Llama's speed (LA99)

**Result (2026-12-04, rig 2):** the chat program took **313 ms a token** under NVIDIA's driver. A timeline of TSC
stamps showed why: 240 ms of every reply pass was the CPU writing the launch slots into card memory (140 ms of it
reading each QMD field back across the card's PCIe link before changing it), and the cards ran only ~60 ms a pass, and
only after the CPU had built everything. After the fixes below the same message takes **52.74 and 52.61 ms a token**
(two runs; 18.96 and 19.01 tok/s) and the prompt 1,361 and 1,349 ms, every token Miner Llama's. Miner Llama v5 with
the same settings on the same rig: **62.11 ms a token** with CUDA graphs as the preset has them and 72.05 with graphs
off, in each server's first request (as the port's run is: the cards loaded, one message); 52.01 and 60.44 in the
requests after it. So a first message's reply now takes 15 % less time a token on the port than on Miner Llama with
graphs (19.0 tok/s against 16.1), and is level with Miner Llama's later requests (52.01). **The prompt is not yet:** 1,349–1,361 ms against Miner Llama's 1,272 (graphs)
and 1,041 (graphs off) in a first request, 604–627 in later ones, since Miner Llama runs its prompt's micro-batches
through the nine cards as a pipeline and the port one pass at a time (a new row).

| Build (all on rig 2, r15's message, seed 42, 24 tokens, every reply 24 of 24 tokens Miner Llama's) | Prompt, ms | Reply's 23 passes, ms | **ms a token** |
|---|---:|---:|---:|
| before (fork `88b88a3`) | 5,687 | 7,216 | **313.7** |
| 1. QMD built on the stack; slots in host memory, written where they changed; the push buffer every 16 launches | 2,061 | 1,686 | 73.3 |
| 2. + 2-D copies on the copy engine (two runs) | 2,046, 2,021 | 1,589, 1,588 | 69.1, 69.0 |
| 3. + the keep-alive block (the boost clock) | 1,796 | 1,344 | 58.4 |
| 4. + the prompt's rows read ahead; the push buffer after every launch | 1,432 | 1,301 | 56.6 |
| 5. + every list's slots written before the first pass; a pass's rows asked for at once | 1,402 | 1,226 | 53.3 |
| 6. merged with LA87 (the templates' lists, the port's own start state) | 1,359 | 1,229 | 53.4 |
| 7. + a card's inputs and hop in as one copy batch | 1,363 | 1,239 | 53.9 |
| **final build, two runs** (md5 `b8563f49…`) | 1,361, 1,349 | 1,213, 1,210 | **52.74, 52.61** |
| the same with the timeline (md5 `8d584eca…`) | 1,365 | 1,220 | 53.04 |
| Miner Llama v5, graphs as the preset (requests 1, 2, 3) | 1,272.11, 626.75, 627.12 | 1,428.59, 1,196.16, 1,196.31 | **62.11**, 52.01, 52.01 |
| Miner Llama v5, graphs off (requests 1, 2, 3) | 1,041.34, 604.27, 606.67 | 1,657.10, 1,391.32, 1,390.19 | **72.05**, 60.49, 60.44 |

Row 1 is a timeline build, row 2 the plain build; rows 3–7 the experiments build (`-DTIMELINE -DEXPERIMENTS`, no
experiment on but where said: the stamps cost nothing measurable, "before" gave 5,687 and 7,216 ms with and without
them). Row 3's run had one experiment on each pair of later reply passes (none changed a token). The program prints
whole ms a token; the table divides its reply time by 23.

## The runs

Both sides: census r15's settings (Flash-Next as Miner Llama v5's preset runs it, without the MTP draft, `-ub 4
--ubatch-taper off --ctx-checkpoints 0`), r15's message "Write a short Python function that adds two numbers.
Thanks." (64 prompt tokens, 16 four-token passes), seed 42, 24 tokens (23 one-token passes after the prompt). The time
a token is the reply's 23 passes over 23, as the server's own `eval time` counts it.

**The port:** `gp10x_chat <first shard> "<message>" --seed 42 --max-tokens 24` (before LA87's merge with census r15's
window-1 dumps as the start state; after it the port's own start state), built by `rig/build_chat.sh`; the program's
own clock gives the prompt's time (the first pass to the first token) and the reply's. The cards are loaded fresh for
each run (200 s), so every run is a first message.

**Miner Llama v5:** the preset's `settings.env` without its three draft lines, its environment as the preset has it
(`GGML_CUDA_GRAPHS_FORCE=1`) or with graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`, as the censuses ran), no launch
logger; the engine on rig 2 is v5 `2d839da1d` with three switches that are off by default (`926fea4d4`). One server
start each, three requests (the second and third with `cache_prompt: false`, so each runs the whole prompt again). Its
later requests are faster because the cards are at their clock already and the page cache holds the token rows.

## The timeline

`gp10x_chat` built with `CHAT_DEFS=-DTIMELINE` stamps the TSC at each step of a pass on each card into a ring in
memory (16 bytes a stamp: TSC, event, argument; ~430,000 in a run, nothing printed during it) and writes it to
`timeline.bin` after the reply, with the TSC and the monotonic clock at the first pass and at the end (the Celeron's
TSC: 1,799.9 MHz). `p106/tools/speed/timeline.py` splits each pass card by card: the list loaded, each input written,
the hop in, each launch's slot built (its QMD, then the rest) and pushed, each flush (submit to idle: the card's work
since the last), each copy, the last flush, the hop out, card 8's token.

**Before (a reply pass, 312.4 ms; ms, nine cards):**

| card | ms | inputs | hop in | build: QMD | build: rest | flush | copies | last flush | hop out | launches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 41.51 | 0.22 | 0.00 | 19.75 | 11.25 | 4.04 | 3.28 | 2.87 | 0.06 | 345 |
| 1 | 38.35 | 0.10 | 0.07 | 17.49 | 13.46 | 6.29 | 0.10 | 0.72 | 0.06 | 335 |
| 2 | 35.14 | 0.10 | 0.07 | 16.03 | 11.79 | 3.94 | 0.06 | 3.05 | 0.06 | 311 |
| 3 | 38.35 | 0.10 | 0.07 | 17.84 | 13.04 | 6.43 | 0.10 | 0.68 | 0.06 | 342 |
| 4 | 24.63 | 0.08 | 0.07 | 10.69 | 7.69 | 4.04 | 0.05 | 1.93 | 0.06 | 274 |
| 5 | 36.22 | 0.10 | 0.07 | 16.96 | 12.01 | 2.81 | 0.06 | 4.10 | 0.06 | 319 |
| 6 | 33.49 | 0.10 | 0.07 | 15.90 | 11.33 | 5.16 | 0.10 | 0.73 | 0.06 | 294 |
| 7 | 35.51 | 0.10 | 0.07 | 16.72 | 11.73 | 3.83 | 0.06 | 2.92 | 0.06 | 313 |
| 8 | 25.66 | 0.12 | 0.07 | 9.19 | 7.47 | 2.41 | 0.07 | 3.81 | | 181 |
| all | 308.86 | 1.01 | 0.54 | **140.58** | **99.75** | 38.95 | 3.87 | 20.81 | 0.49 | 2,714 |

Over the reply's 23 passes (313.04 ms a pass): building the QMDs 140.40 ms, the rest of the slots 100.35, the cards
running 59.03 (a card starts only at a flush, so the waits are its work), copies 3.85, the token's rows read from the
shards 5.38, the inputs written 1.02, the hops 1.02. The prompt's passes (355.95 ms each): 127.88 + 100.27 ms
building, 93.73 running, 22.63 reading four tokens' rows.

**Why.** Since LA79 the launch slots and push buffers live in card memory, mapped for the CPU through BAR1 (so a process
after the restart finds them on the card). `gp10x_fill_qmd` and `gp10x_qmd_bind_cbuf` set each of a QMD's ~40 fields
by reading its word, masking and writing it back; each read crossed the card's PCIe 1.0 x1 link: 52 µs a launch. The
rest of a slot (constant bank 0, the parameters, the pointers, ~700 bytes) went at the link's speed, and the card ran
nothing until the CPU had built all its launches.

## What changed

1. **The QMD is built on the stack** (`gp10x_module_qmd`, so every program that launches through it gains) and stored
   whole: writes only.
2. **Slots by a host shadow** (`gen_reply_test.py`, so the reply test shares it): a slot is built in host memory and
   compared 8 bytes at a time with the record's shadow (what this process last wrote there; fresh memory, 2 KiB an
   operation, its last 8 bytes a "valid" mark); only words that differ go to the card. Pass after pass a record's slots
   differ only in the pointers LA76's moves change, and a list LA85 patches is still written exactly, since the compare
   is with what was written.
3. **The push buffer goes to the card after every launch** (a GPFIFO entry and `GPPut`, no wait; after every 16 was
   0.8 ms a pass slower), so the card runs while the CPU builds the next; a flush submits the rest with its release.
4. **A 2-D copy is one copy on the copy engine** (pitch to pitch, multi-line, flushed; Miner Llama's
   `cudaMemcpy2DAsync`), not both spans through host memory (card 0's four took 0.8 ms each a pass). A resumed run
   does the same since LA81 ([resume.md](resume.md)); only a card without a copy area keeps the host path.
5. **The keep-alive** (`p106/kernels_src/keepalive.ptx`, imported once as `p106/chat/keepalive.mod.asm`): nine cards
   take turns, so each idles ~8/9 of a pass and the driver ran every card at **1,354 MHz** in every pass (sampled every
   100 ms; a busy card boosts to 1,860–1,911). After its part of a pass each card gets one block of one thread that
   polls a word in host memory every 20,000 cycles and ends when the host writes it, which it does as the card's next
   part begins (while the inputs are copied, so the first launch's wait for idle never waits for it), or after 2 s by
   itself; every card's block also starts before the first pass. With it all nine cards ran at 1,860–1,911 MHz within
   0.6 s of the first pass. Miner Llama's preset does the same (`GGML_CUDA_KEEPALIVE=decode`).
6. **The token rows.** A prompt pass waited 21–31 ms for its four tokens' 68 rows (token_embd in shard 1,
   per_layer_token_embd in shard 3; on rig 2 a USB stick) while the cards idled. The prompt's tokens are known, so the
   next pass's rows are asked of the kernel (`posix_fadvise` WILLNEED) right after a pass's inputs are made: 0.26–0.38
   ms a pass after the first. A reply pass asks for its token's 17 rows at once before reading them one by one: 1.33–1.41
   ms a pass on average instead of ~5.5.
7. **The warm-up:** every list's slots written once before the first pass (a list's first pass wrote ~1.9 MB whole, ~10
   ms, five times in a run), as a CUDA program's warm-up and graph captures do before its first request.
8. **A card's inputs and hop in as one batch:** staged at their own places and sent as one push buffer on the copy
   engine with one semaphore wait (each was its own copy, ~10 µs each beyond its bytes): ~0.4 ms a pass.

What the cards run is unchanged: the same QMDs, constant banks, parameters and push words, in the same order, each
launch after a wait for idle. Every run's 24 tokens are Miner Llama's.

## Experiments (the `-DEXPERIMENTS` build, `LA99X`: one change per reply pass, compared in one run's timeline)

| Change | A reply pass's card time | Kept |
|---|---|---|
| no release semaphore after each launch; also no FE system membar; CTA membar `L1_MEMBAR` instead of `L1_SYSMEMBAR` | within 0.2 ms | no |
| CTA membar `L1_NONE` | −0.4 ms (the tokens the same) | no (nothing says it is safe) |
| the push buffer only at a flush / after every launch / every 16 | +1.7 / −0.8 / 0 ms | every launch |
| no shader-data and texture-data cache invalidation | **the pass hung** (a kernel polls memory) | no |
| no wait for idle at all | **the pass hung** (the 3 s escape fired) | no |
| **chained launches**: each launch names the next as its dependent grid (QMD 2.1's `DEPENDENT_QMD_SCHEDULE_ENABLE`, `_TYPE` grid, `_POINTER`), only a chain's first launch pushed | the same 24 tokens over 19 chained passes; on the card's clock a small kernel's launch-to-launch time fell from ~6 to ~3–4 µs in the profile, but the wall time did not (52.3 against 51.1 ms with cached rows): a chain starts only once the CPU has built it, and without the profile's own per-launch release the unchained launches are as quick | no |

**The profile** (`LA99X` `p`): each launch's release semaphore is written in four words (its payload and the card's ns
clock when the kernel ends) to host memory and put in the timeline; `timeline.py` then gives each card's launches by
their end. In a reply pass 1,815 of 2,666 launches take under 8 µs each, 9.2 ms in all: kernels so small that the
launch's fixed cost (~5–6 µs, the first-light kit's 6.6 µs for an empty kernel with the wait) is most of them. Card 8's
output head is one 2.84 ms kernel; the rest is a few hundred kernels of 30–215 µs. (The profile adds ~1.5 µs a launch.)

## Where a reply pass goes now (the final timeline build, pass 21, 50.64 ms, its token's rows cached)

| card | ms | hop in (with the inputs) | build: QMD | build: rest | flush | copies | last flush | hop out | launches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6.06 | 0.17 | 0.13 | 0.15 | 3.09 | 0.17 | 2.23 | 0.06 | 345 |
| 1 | 5.88 | 0.12 | 0.13 | 0.14 | 4.77 | 0.05 | 0.56 | 0.06 | 335 |
| 2 | 5.90 | 0.12 | 0.13 | 0.13 | 3.03 | 0.03 | 2.36 | 0.06 | 311 |
| 3 | 6.03 | 0.12 | 0.14 | 0.14 | 4.94 | 0.05 | 0.53 | 0.06 | 342 |
| 4 | 4.97 | 0.10 | 0.10 | 0.12 | 3.05 | 0.02 | 1.47 | 0.06 | 274 |
| 5 | 5.78 | 0.12 | 0.13 | 0.14 | 2.13 | 0.03 | 3.14 | 0.06 | 319 |
| 6 | 5.06 | 0.12 | 0.11 | 0.13 | 3.98 | 0.05 | 0.57 | 0.06 | 294 |
| 7 | 5.68 | 0.12 | 0.12 | 0.13 | 2.93 | 0.03 | 2.25 | 0.06 | 313 |
| 8 | 5.18 | 0.13 | 0.07 | 0.07 | 1.84 | 0.04 | 2.98 | | 181 |
| all | 50.54 | 1.12 | 1.06 | 1.14 | 29.76 | 0.46 | 16.09 | 0.48 | 2,714 |

Over the reply's 23 passes (52.27 ms a pass): the cards 45.84 ms (the flushes) plus the 2.2 ms of building that runs
beside them, the token's rows 1.25 ms, a card's inputs and hop in 1.12, the hops out 0.48, the copies 0.46, the token
0.48. So the cards' own time is ~48 ms of a pass, as Miner Llama's must be within its 52.01 ms, and what is left on the
host is ~4 ms.

## What is left (QUEUES rows in the private repository)

- **The prompt as a pipeline** through the cards (card k on pass p + 1 while card k + 1 is on pass p, with the census's
  rotating input copies, as Miner Llama runs its micro-batches): a 4-token pass is ~86 ms here, ~39 ms in Miner
  Llama's warm requests.
- **Launches overlapped where they are independent:** 1,815 of a pass's 2,666 launches are under 8 µs, 9.2 ms in all;
  a read and write set per launch from the census would let independent ones go without the wait for idle (dropping
  every wait hangs a pass).
- **The keep-alive between messages and after the switch** (the chat loop: Miner Llama's `idle` mode keeps the clock
  between an agent's turns). A resumed run starts the blocks since LA81 ([resume.md](resume.md)); after the switch no
  driver raises the clock, so the cards keep whatever clock they had at the switch.
- **The reply's token rows** (1.25 ms a pass on rig 2's USB stick with the 17 asked for at once).
- Parked: chained dependent grids (correct, no gain while a chain waits for its building; worth again once a pass is
  built ahead, LA50); the constant-bank invalidation only for slots that changed (untested).

## Files

| File | What |
|---|---|
| `00-engine/kernels/sm61/gp10x_module.asm` | `gp10x_module_qmd`: the QMD built on the stack, stored whole |
| `p106/tools/launch_census/gen_reply_test.py` | the LA99 block: slots by host shadow, the push buffer after every launch, 2-D copies on the copy engine |
| `p106/tools/launch_census/gen_chat.py` | the LA99 blocks: the timeline (`-DTIMELINE`), the keep-alive, the rows read ahead, the warm-up, the copy batch, the experiments (`-DEXPERIMENTS`) |
| `p106/kernels_src/keepalive.ptx`, `p106/chat/keepalive.mod.asm` | the keep-alive block, and its import |
| `p106/rig/build_chat.sh` | links the keep-alive; `CHAT_DEFS` (`-DTIMELINE`, `-DEXPERIMENTS`) |
| `p106/tools/speed/timeline.py` | reads `timeline.bin` (`--profile` passes: each launch's end on its card) |
