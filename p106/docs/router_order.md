# The router's drift: cuBLAS's summation order, measured (LA74)

The whole reply ([reply.md](reply.md)) drew Miner Llama's 24 tokens, but every buffer differed from Miner Llama's in
the last bits from the prompt's first router on, and one draw came within 0.0029 of flipping a token. This page finds
where that drift comes from and removes it.

## Where the drift comes from

Flash-Next's router is an F32 product: `ffn_gate_inp` (512 experts × 2,560) times the layer's input. Miner Llama's
`ggml_cuda_mul_mat` sends F32 weights on a compute 6.1 card to its own `mul_mat_vec_f` for 1 to 3 tokens
(`ggml_cuda_should_use_mmvf`) and to cuBLAS above that:

    cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 512, n_tokens, 2560, 1, W, 2560, x, 2560, 0, C, 512)

on a handle with `CUBLAS_TF32_TENSOR_OP_MATH`, the pass's stream and a 4 MiB workspace (`common.cuh`,
`cublas_handle()`; that workspace is the 4 MiB buffer each card allocates in the prompt's first pass).

- **The reply's 1-token passes:** the router is Miner Llama's own `mul_mat_vec_f<float, float, 1, 256>`, one block
  an expert, in the census just before each `topk_moe`. The port replays it as it is: no drift there.
- **The prompt's 4-token passes:** cuBLAS. Its launches are invisible to the census, so the port computed the router
  with Miner Llama's `mul_mat_vec_f<float, float, 4, 256>` (the shared-expert gate's instance) instead. Same sums,
  another order: about 290 of each token's 512 logits differ in the last bit or two (LA56). This was the only
  source of the drift: with cuBLAS's logits from the census instead, every buffer is byte for byte Miner Llama's
  ([prompt_replay.md](prompt_replay.md)).

## Naming cuBLAS's kernel: every tool refuses these cards

| Tried | What happened |
|---|---|
| `cuda-gdb`, break on each launch | "Debugging contexts created on Cryptocurrency Mining Processors (CMP) is not supported" |
| `nvprof --print-gpu-trace` | "nvprof does not support NVIDIA Crypto Mining Processors (CMP)"; no kernel profiled |
| CUPTI callbacks, an injection library (`tools/cublas_probe/cupti_launches.c`) | subscribes without an error, then no callback at all |
| a preloaded `dlsym` that wraps the driver entry points cuBLAS's own runtime asks for (`cublas_spy.c`) | it asks for `cuLaunchKernel` and `cuKernelGetFunction` but launches through the driver's private export table: no launch seen |
| `CUBLASLT_LOG_LEVEL=5` | silent: this call does not go through cuBLASLt |

## Measuring the order from outside

The order a dot product's terms are added in can be read from its results (the method of FPRev, "Revealing the order
of floating-point summation by numerical testing"). Set every term to 1 except two: 2^40 at position a and −2^40 at
b. Any partial sum that meets one of them before they cancel is lost in it (the 2,558 ones are far below 2^40's last
bit), so the result is 2,560 minus the size of the smallest group that holds both a and b. One call of the router's
shape tests 512 pairs at once, one a row (`sum_order_probe.cu`: the call exactly as ggml makes it).

**Result** (rig 1, 7,677 pairs: positions 0, 1 and 2,559 against all others; `sum_order_tree.py`), the same in all
512 rows and all 4 columns, and the same in three runs on card 0 and one on card 5:
- position 0 meets 16, 32, 48 … 240 one at a time: a chain of 16 products, in ascending order;
- then 16 positions at once at each of 10 levels (256 … 496, then 512 … 752, …): the class's other chains, each
  summed on its own, then added one after another;
- then 160 positions at once at each of 15 levels: the classes 1, 2 … 15, added one after another.

So cublasSgemm computes each of the router's logits as:

1. the 2,560 products split into 16 classes by position mod 16;
2. in each class, every 256 positions a chain of 16 products in ascending order: the first rounded, each next one
   fused into it (FMA);
3. the class's 10 chains added one after another;
4. the 16 class sums added in order, 0 to 15.

**Checked bit for bit** (`sum_order_emul.c`, this order on the CPU in single precision): on random inputs of the
router's shape, 2,048 of 2,048 outputs equal cuBLAS's, for each of two inputs. With each product rounded before it is
added instead of fused, 1,603 and 1,630 of 2,048 differ: the chains are FMAs.

**Where it holds:** 1 to 4 tokens. From 5 tokens on cuBLAS takes other orders, measured below
([More tokens](#more-tokens-la75)).

**Found on the way:** the probe's first runs disagreed in 6 of 7,677 tests (impossible values, −2^40). A
`cudaMemcpy` from pageable memory can return before its copy lands, and cuBLAS ran on a non-blocking stream that does
not wait for it; the probes now copy on cuBLAS's stream and wait.

## More tokens (LA75)

The v5 preset feeds prompts in micro-batches of up to 256 tokens (`-ub 256`; the taper's pieces of 64 and the
remainders between), verifies drafts in passes of up to 4, and the MTP draft reads prompts in micro-batches of 512
(its router, `blk.48.ffn_gate_inp`, has the same F32 512 × 2,560 shape). So every count from 4 to 512 tokens reaches
cuBLAS.

**The orders, from the same pair tests** (rig 1, 7,677 pairs at each of 5, 8, 16, 64, 128, 256 and 512 tokens; the
same in every row and every column at each count):

| Order | Tokens | Each output's products added as |
|---|---|---|
| 0 | 1 to 4 | 16 classes by position mod 16; in each, every 256 positions a chain of 16, the chains added in turn; the class sums added in order |
| 1 | 5 to 63 | 8 lanes, lane l the positions p with (p mod 32) / 4 = l (4 in a row every 32), one ascending chain of 320 each; then ((L0 + L1) + (L2 + L3)) + ((L4 + L5) + (L6 + L7)) |
| 2 | 64 to 384 | 5 slices of 512 consecutive positions, one ascending chain each; the slices added in order |
| 3 | 385 to 512 | one ascending chain over all 2,560 positions |

A chain is the first product rounded and each next one fused (FMA), in every order.

**Which count takes which order** (`router_sweep.cu`: at every count from 1 to 512, cuBLAS against the port's kernel in
each of the four orders, on the card): every count matches exactly one order bit for bit in all its outputs, the
boundaries at 4/5, 63/64 and 384/385; the same map, and every output the same, on a second random input. That is
134,479,872 outputs (512 × n for each n, twice), none different.

## The port's router in that order

`kernels_src/router_sgemm.cu`, `router_sgemm_tn`: 16 threads a row, one per class (so a row's loads are contiguous),
each class's chains with `__fmul_rn`, `__fmaf_rn` and `__fadd_rn` (the compiler can neither reorder nor fuse them);
then the row's first thread adds the 16 class sums in order. On the card (`router_sgemm_test.cu`): **4,096 of 4,096
outputs bit for bit cuBLAS's** (two random inputs of 4 tokens), and 512 of 512 at 1 token.

Since LA75 it takes an `order` argument (0 to 3, the table above): order 0 as described, orders 1 to 3 one thread an
output (row fastest), each chain and sum in the measured sequence. That is slow for large passes (each thread reads
its row of weights on its own); a tiled version that keeps every output's sequence is LA78.

In the replay, `layer_list.py --cublas-router` launches it where cuBLAS computed the router (the port's own cubin,
`llmasm_router.sm_61.cubin`, imported like Miner Llama's), in the order for the pass's tokens (`CUBLAS_ORDERS`; the
tokens are the top-k's row count), with the router's input taken from the shared-expert gate: its second operand, or
from 9 tokens on its first (ggml then runs the transposed vector product, the gate's weights second). Where Miner Llama
computed the router itself (1 to 3 tokens) the census's copy of the result is only dropped, as that launch is in the
list.

## Results (rig 1, 2026-12-03)

**The drift is gone: the port's state follows Miner Llama's bit for bit, with no byte from cuBLAS.**
`gp10x_reply_test` from census r15 with `--cublas-router` (binary md5 `43258bc648fdd13a1ae71dea5ca56be2`, 881 s):
- after the prompt's first and second pass, every buffer of all nine cards and every hop byte for byte Miner Llama's
  (before, with the port's other router order, every card differed from the first pass on);
- card 8's results to the host bit for bit Miner Llama's in all three passes with a census window: the reply's
  first token (1596 "We" 25.5269 and 760 "The" 25.5106, probabilities 0.5041 and 0.4959; the port had 25.4721 and
  25.0497), its second (1156 " user", 28.2348) and its fourth (264 " a", 28.3688);
- all 24 tokens Miner Llama's.

After the prompt's last pass and the reply's first and third, one buffer a card differs, each card's compute buffer,
and only where the server keeps its rotating input copies. Miner Llama uploads each pass's inputs into one of four
copies in turn, and on cards 1 to 8 receives the hop into one of four slots in turn; the port runs every middle pass
with the second pass's list, so it always uses that pass's copy. The other copies then hold different earlier inputs
(card 0: the embeddings' at +369,152 to +492,032, the n-gram rows' at +534,016 to +656,896, the pool-table updates'
and the small inputs'; card 3: the hop's slots at +43,520 to +174,080 and the same small copies). No pass reads another
pass's copy. On card 8 also a few words of the radix top-k's candidate list just before its results (+10,086,912 to
+10,087,112), whose order its atomic gather decides afresh each run, as the pass test found ([layer_replay.md](layer_replay.md));
the results themselves are the same. Every other byte, the caches and recurrent states included, and every result are
Miner Llama's.

**Left:** the rotating copies, if a fully clean comparison is wanted (each pass's list with its own copy, as the
census has them): done (LA76, below). cuBLAS's orders for 5 tokens and more: done (LA75, below).

## Real inputs of larger passes (LA75)

A census of Miner Llama's own run that dumps only the router's input and its logits: `run_census.sh` with
`SNAP_MAX=1` (no buffer dumped) and peeks before every `topk_moe` (cuBLAS's logits) and every 1-column
`mul_mat_vec_f` (from 9 tokens on the shared-expert gate, whose first operand is the router's input), card 0, the
window from the warm-up's first hop send on:
- **r16:** the preset's micro-batching without the draft or context checkpoints (`-ub 256`, the taper's pieces of 64),
  a 91-token prompt: passes of 64 and 27 tokens;
- **r17b:** `-ub 512 --ubatch-taper off`, a 430-token prompt: one pass.

`tools/cublas_probe/router_real_check.py` pairs each layer's input with cuBLAS's logits, cuts the layer's
`ffn_gate_inp` out of shard 1 and runs `router_sgemm_test` on a card in the order the table gives:

| Census | Pass | Order | Routers bit for bit Miner Llama's |
|---|---|---|---|
| r16 | 64 tokens | 2 | 6 of 6 (layers 0 to 5) |
| r16 | 27 tokens | 1 | 6 of 6 |
| r17b | 430 tokens | 3 | 6 of 6 |

With the reply's 4-token passes (order 0, above), every order is checked on Miner Llama's own inputs.

**The replay with the order-taking kernel** (the reply test rebuilt, census r15, binary md5
`f635a7668194fe9672d7465cde4b688d`, 881 s): every buffer of all nine cards bit for bit Miner Llama's after the
prompt's first two passes, all 24 tokens Miner Llama's, card 8's results bit for bit the previous run's in all 24
draws; the same comparisons otherwise, but for the order of the top-k's candidate list on card 8.

**Not yet a whole larger pass on the port:** from 5 tokens on Miner Llama also sends its BF16 products to cuBLAS (in
the 64-token pass card 0 converts the activations 48 times, `convert_unary_cont_vec4`, where the 4-token pass runs
`mul_mat_vec_bf16_pascal`), and hands the hop over through host memory. A replay of such a pass needs those products'
orders too (LA77), measured the same way.

**Found on the way:** census r17 aborted in the server's warm-up: its 4.7 MB peeks at every `mul_mat_vec_f` read
past the end of an allocation ("invalid argument"); r17b peeks only the 1-column instance the large passes use.

## The rotating input copies (LA76)

**What rotates** (census r15): in the prompt's 4-token passes each card's uploads go into one of four copies in turn
(pass 0 the first, pass 1 the second, pass 2 the third, pass 3 the fourth, pass 4 the first again; the copies are
40,960 bytes apart for the embeddings and the n-gram rows, 128 for the small inputs, 1,967,744 for the pool-table
update), and on cards 1 to 8 the hop is received into one of four slots in turn (43,520 bytes apart; the send's source
is fixed). The reply's 1-token passes use one copy and one slot throughout.

**The fix:** `prompt_inputs.py --reply` writes per prompt pass and card the ranges of the list's copies and slot and
how far that pass's lie from them (census r15: 730 ranges in all; none for the passes that run their own list);
`gp10x_reply_test`'s `reg_addr`, through which every address of a list goes (the inputs, every launch's pointers, the
copies and fills, the hop's bytes), moves an address in one of those ranges by the pass's shift.

**Result** (rig 1, census r15, `--cublas-router`, binary md5 `7720cce684a929d449cfbab442208599`, 894 s): after
every compared pass (the prompt's first, second and last, the reply's first and third) every buffer of cards 0 to 7,
and every hop, byte for byte Miner Llama's; all 24 tokens Miner Llama's. On card 8 only 16, 30 and 16 words of the
radix top-k's candidate list differ (+10,086,912 to +10,087,112, the same token ids in another order): its atomic
gather orders them afresh in every run, Miner Llama's own included, so no replay can match them; the results drawn from
it are the same.

**Did not work first:** the first run stopped at the first pass (a file not found): the inputs had been written to a
new folder the include names relative to the snapshot, and only r15's were on the rig (the same bytes; copied).
