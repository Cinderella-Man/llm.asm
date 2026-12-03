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

**Where it holds:** 4 tokens (Miner Llama's 4-token passes) and 1 token. From 5 tokens on cuBLAS takes another
algorithm: 2,365 of 2,560 outputs differ at 5 tokens, and as many at 8, 16 and 64. A prompt fed in passes of more than
4 tokens needs those orders too (to measure the same way).

**Found on the way:** the probe's first runs disagreed in 6 of 7,677 tests (impossible values, −2^40). A
`cudaMemcpy` from pageable memory can return before its copy lands, and cuBLAS ran on a non-blocking stream that does
not wait for it; the probes now copy on cuBLAS's stream and wait.

## The port's router in that order

`kernels_src/router_sgemm.cu`, `router_sgemm_tn`: 16 threads a row, one per class (so a row's loads are contiguous),
each class's chains with `__fmul_rn`, `__fmaf_rn` and `__fadd_rn` (the compiler can neither reorder nor fuse them);
then the row's first thread adds the 16 class sums in order. On the card (`router_sgemm_test.cu`): **4,096 of 4,096
outputs bit for bit cuBLAS's** (two random inputs of 4 tokens), and 512 of 512 at 1 token.

In the replay, `layer_list.py --cublas-router` launches it where cuBLAS computed the router (the port's own cubin,
`llmasm_router.sm_61.cubin`, imported like Miner Llama's), and where Miner Llama computed it itself (1 token) only
drops the census's copy of the result, as that launch is in the list.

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
pass's copy: every other byte, the caches and recurrent states included, and every result are Miner Llama's.

**Left:** cuBLAS's orders for passes of 5 tokens and more (a prompt fed in longer micro-batches, as the v5 preset
does), measured the same way; the rotating copies, if a fully clean comparison is wanted (each pass's list with its
own copy, as the census has them).
