# A layer of Flash-Next on the port, against Miner Llama's own buffers (LA55)

**Result (2026-12-03, rig 1):** a whole verify pass of Qwen3.8 Flash-Next ran on the nine cards from a snapshot of
Miner Llama's own run. Every hop and every buffer is byte for byte Miner Llama's, except one intermediate list in
card 8's sampler whose order varies (below), and the token drawn is the same, "The". It started with layer 0 of
Qwen3.8 Flash-Next on card 0 from a snapshot of Miner Llama's own run. That was 87 of Miner Llama's kernel launches, one copy, four 2-D copies, and the router logits cuBLAS had
written. **All 11 of the card's buffers came out byte for byte as Miner Llama left them:** 633.6 MiB, including the KV
cache, the recurrent states and the compute buffer. No CUDA software was involved: the port's own driver, loader and
push buffers ran Miner Llama's compiled kernels.

## Why a snapshot

A replay test per kernel needs a CPU reference for each kernel (LA55's first part: 34 of a pass's 87 kernel
instances). A layer instead needs only Miner Llama itself:

1. Record its card's buffers just before the layer's first launch.
2. Record them again just after its last launch.
3. Have the port run the same launches on the "before" buffers. Every byte must match the "after" buffers.

This checks every kernel of the layer, its order and its pointers together, at the bit level, including the
kernels that have no CPU reference yet: the Gated DeltaNet and its convolution, the quantized products of other
types, the per-layer embedding block.

## The pieces

- **`tools/launch_census/launch_log.c` with `SNAP_DIR`** (the census logger): it keeps a list of every live device
  buffer (`cudaMalloc`, `cuMemAlloc`, `cuMemMap`). On the card `SNAP_DEV`, it writes each buffer of up to `SNAP_MAX`
  bytes (1 GiB, which keeps the weights out) to a file at two points:
  - before the window's first launch (`SNAP_FIRST`, e.g. `op_repeat@10,4,4#1`: the first launch whose name holds
    `op_repeat`, with grid 10,4,4, the first launch of the first 4-token verify pass on card 0);
  - after its `SNAP_LEN`-th launch on the card (`SNAP_SKIP` starts the window that many launches after the trigger:
    a later card's part of a pass begins with the hop's receive, which reads another card's memory).

  Before each launch of the window whose name holds a `SNAP_PEEK` part, it also writes 8,192 bytes from the launch's
  first pointer. With `SNAP_PEEK=topk_moe`, that is the router's logits. With 4 tokens, Miner Llama computes them in
  cuBLAS (`ggml_cuda_should_use_mmvf`: an F32 product on compute 6.1 takes at most 3 tokens), and cuBLAS's launches
  are not in the census (QUEUES LA56). A 2-D copy (`cudaMemcpy2DAsync`) now records its pitches, width and height
  too.
- **`tools/launch_census/layer_list.py`** turns the window into the port's list:
  - every launch on the card, in order, with its parameter block;
  - every pointer in the block resolved to one of the dumped buffers, or to the weights at their offset (as
    `census_replay.py` resolves pointers);
  - the copies and fills on the card in the same span, in their place, and the peeks before their launches;
  - per cubin, the kernels the list needs.
- **`tools/sm61/gen_module.py --only`** makes a module of just those kernels. The window's 42 kernels come from 25
  cubins, which together would not fit the 16 MiB code arena.
- **`kernels/sm61/gp10x_load.asm` with `LD_ONLY`** loads one card's weights at Miner Llama's offsets. The rest of the
  layout is computed but not uploaded. Card 0's 4,646,482,048 bytes took 33 s on rig 1, and the size is exactly the
  census's weight buffer.
- **`tests/load/gp10x_layer_test.asm`** runs the replay. It:
  - allocates each dumped buffer and fills it from its "before" file;
  - runs the list: each launch's QMD and constant bank built from the census block with its pointers moved, a
    wait-for-idle before each launch, and at each copy, fill or peek the push buffer submitted and waited for;
  - reads every buffer back and compares it with its "after" file.

  It prints per buffer "same", or the count of differing 4-byte words and their runs.
- **`rig/build_layer.sh`** builds it in the build image from the run's logs.

## The run

- **Census run r5 (rig 1, 13:29):** Miner Llama v5 (the hop-paths build `c38235f98`) with the release preset, the
  maker's Swift Q2_0 file, the MTP draft and one chat request.
  - The snapshot window was the first 4-token verify pass's layer 0 on card 0: launch-log lines 8,955 to 9,041,
    87 launches.
  - The server answered normally (36,076 launches in the run).
- **Replay (rig 1, 13:41–13:53, `gp10x_layer_test`).** The first run differed in one buffer, the compute buffer:
  220,109 of its 54 million words, in six blocks of 160 KiB.
  - All six blocks lay downstream of four copies out of `blk.1.ple_conv1d.weight`, an F16 [4, 10,240] tensor.
  - Realigning those copies through the host changed nothing. The allocation log then showed what they were:
    `cudaMemcpy2DAsync`, one convolution tap each (2 bytes × 10,240 rows, source pitch 8 bytes). The logger had
    recorded only the total bytes, and the list had replayed them as flat copies.
  - With the copies replayed row by row (`--copy2d 2,8,2,10240` for this run's log; the logger now records the
    pitches), **every buffer came out as Miner Llama's**.

The raw outputs are in the private repo's `results/2026-12-03_layer_replay_rig1/`.

## All of card 0's part of a pass, and the router without cuBLAS (14:08, rig 1)

**Census run r6** recorded the whole of card 0's part of the first 4-token verify pass: layers 0 to 5, launch-log
lines 8,955 to 9,295, 341 launches, everything before the hop's send to card 1. The logger now records the 2-D
copies' pitches: 2, 8, 2 and 10,240, as inferred for r5. There was one peek before each of the six layers' top-k.

**The replay (`gp10x_layer_test` built from r6's logs, no inferred values):**
- 341 launches, 2 copies and 6 2-D copies;
- 1,040 pointers relocated;
- 67 kernels from 34 cubins, including the attention layer's: the indexer, the sparse flash attention and its
  combine, the rope, the K/V cache writes, the top-k mask;
- **all 11 buffers byte for byte Miner Llama's**, in 43.8 s with the 33.1 s weight load.

**The router (QUEUES LA56).** With `layer_list.py --tensors`, the replay also runs Miner Llama's own
`mul_mat_vec_f` before each peek, with the layer's router weights (`ffn_gate_inp`, 512 rows), the same input and a
scratch output. It writes the result next to the peek, and `tools/launch_census/router_check.py` compares the two:
- Across the 6 layers × 4 tokens, about 290 of each token's 512 logits differ from cuBLAS's, by at most 2.16e-7 of
  the token's largest logit: the last bit or two, from another summation order.
- **The 10 experts picked are the same, in the same order, in all 24 cases.**
- The smallest gap between the 10th and 11th logit was 1.21e-3 of the largest, about 5,600 times the largest
  difference.

So the port can compute the router itself. Its expert weights will then differ from Miner Llama's in their last bits,
so a pass is no longer byte-identical after the first router; the experts chosen stay the same unless two of them are
almost tied.

## Cards 1, 2 and 3 (14:28–14:31, rig 1)

**Census run r7** snapshotted three cards in one run.
- Each window starts one launch after the card's hop receive of the first 4-token verify pass (`SNAP_SKIP=1`).
- Each ends before the card's last launch of the pass, Miner Llama's clock keep-alive. That kernel spins on its own
  stream while a card waits; the dumps are ordered on the pass's own stream, so it does not hold them up.
- The dumps went to the rig's model disk, 4.7 GB.

**The replays:** each card's replay loads only that card's weights. Every buffer came out byte for byte as Miner
Llama's:

| Card | Launches | Other operations | Buffers |
|---|---|---|---|
| 1 | 321 | 11 | 901.3 MiB |
| 2 | 301 | 9 | 599.6 MiB |
| 3 | 325 | 11 | 901.3 MiB |

The weights loaded in 32.6, 32.8 and 32.9 s; each run took 52 to 60 s.

## The whole pass: all nine cards, the hops between them, and the token (14:44–14:52, rig 1)

**Census run r8** snapshotted all nine cards' parts of the first 4-token verify pass in one run, with sampling seed 42.
Miner Llama's reply in that run begins "The user wants a short Python function that adds two numbers.".

**`gp10x_pass_test`** (generated from the layer replay's code by `tools/launch_census/gen_pass_test.py`, built by
`rig/build_pass.sh`) loads the whole model on the nine cards in 268.4 s, then for each card in pass order:
1. fills its buffers from their "before" dumps;
2. on cards 1 to 8, takes the hop's 43,520 bytes as the port computed them on the card before, compares them with
   what Miner Llama's hop delivered, and writes them over it, so each card computes from the port's own data;
3. runs the card's launches (40 cubins, 88 kernels in all);
4. compares every buffer.

**Result:**
- Cards 0 to 7: every buffer byte for byte Miner Llama's.
- All eight hops: byte for byte Miner Llama's.
- Card 8: 19 of its 20 buffers the same. One differs in 22 words, in two runs of 64 bytes: the radix top-k's candidate
  list (16 token ids and their logits), in an order the kernel's atomic gather decides. Confirmed word by word with
  card 8 replayed alone, twice (15:00): every differing word is a swap or rotation within the list, each id moving
  with its logit, and the two runs differ from each other (16 and 12 words), so the order changes from run to run on
  the port as it does under CUDA.
- Card 8's results to the host, which Miner Llama's server reads back, are the same: the top 20 candidates, their
  logits and probabilities, and the token drawn. **The token is 760, "The"**, drawn from two candidates left by top-p:
  "We" (0.692) and "The" (0.308). Miner Llama's reply begins with that token.

2,605 of Miner Llama's launches and 87 copies, peeks and fills ran through the port's own driver, from Miner Llama's
state and with cuBLAS's router logits from the snapshot. What is left before the cards produce a token from a prompt
on their own:
- the router's product on the port (`mul_mat_vec_f`, LA56: it picks the same experts);
- the hop without the host (the port's CPU-free hop is measured);
- the inputs the host prepares before a pass: the embeddings, the positions and masks, the n-gram table's rows, the
  sampler's random numbers;
- empty caches and the prompt fed in.

## The same pass with no byte from cuBLAS (15:03–15:11, rig 1)

With `layer_list.py --tensors --own-router`, each of the pass's 48 router products is Miner Llama's own
`mul_mat_vec_f` with the layer's `ffn_gate_inp` (512 rows), launched by the port into the buffer the top-k reads; no
peek, so no byte of the replay comes from cuBLAS.

**Drift, as expected:** the buffers differ from Miner Llama's from the first router on, and the differences grow from
card to card. Of each hop's 43,520 bytes, 5,150 differ into card 1 and 36,115 into card 8.

**Card 8's results:**

| | The port, own router | Miner Llama |
|---|---|---|
| Token drawn | 760, "The" | 760, "The" |
| Top two logits | 26.438, 25.687 | 26.587, 25.777 |
| Probabilities after top-p | 0.6794, 0.3206 | 0.6921, 0.3079 |

- The top 10 of the 20 candidates are the same, in the same order.
- Lower down, near-tied ones swap places, and the 20th differs.

The port can run a pass without cuBLAS and draw the same token. The router's last bits, carried through 48 layers,
move the final logits by about 0.15.

## What it shows, and what is next

- Every kernel of the layer is deterministic and runs on the port exactly as under CUDA: 42 kernel instances. 16 of
  them had not been replayed against a CPU reference: the Gated DeltaNet recurrence and its convolution, the IQ4_XS,
  Q4_K, Q5_K and Q5_0 products, the shared expert's fused gate and up product, the per-layer embedding's k-column
  product and its quantizer, the broadcast repeat, the row gather and scatter, the concatenation, the arange, the row
  sum and the strided copy. With the 34 replayed against the CPU, that is 50 of a verify pass's 87 kernel
  instances checked, covering 2,280 of its 2,690 launches (311 of card 0's 342; `replay_coverage.py` with the layer's
  launches).
- The census's buffers and pointer map (LA54) are complete for a layer. Every pointer of 87 launches landed in a
  dumped buffer or the weights.
- **Next:**
  1. Done at 14:08 for all of card 0's part (above).
  2. Every other card in turn (`SNAP_DEV`, with `SNAP_SKIP=1` to leave the hop's receive out).
  3. Then a whole pass with the hops between the cards: LA50, the CPU-free token loop. There, the router's product
     will be the port's own `mul_mat_vec_f` (LA56) instead of a peek.
