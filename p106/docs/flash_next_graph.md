# Flash-Next's graph: what the port must compute

What one Flash-Next token is, operation by operation, as Miner Llama v5 computes it. This is the specification the
port's loader, graph and kernel imports follow. Source: Miner Llama's `pascal-p106-v5` at `2d839da1d` (the engine the
v5 Flash-Next preset runs): `src/models/qwen4exp.cpp` (2,074 lines), `src/llama-graph.cpp`, the CUDA back end in
`ggml/src/ggml-cuda/`; the model's metadata as recorded in llms-on-crypto-mining-rigs (its data folders quote the
GGUF's `qwen4exp.*` keys). The kernels each operation launches depend on shapes and on the preset's switches; which
ones run, how often and for how long is the census a rig measures (QUEUES row LA03).

## 1. The model in numbers

| Key (`qwen4exp.*`) | Value |
|---|---|
| layers (`block_count`), plus one MTP layer (index 48) | 48 |
| hidden size (`embedding_length`) | 2,560 |
| hyper-connection streams (`hyper_connection.count`), low rank | 4, 320 (so the residual is 4 × 2,560 FP32 = 40 KB a token) |
| attention heads, KV heads, key and value length | 24, 2, 256, 256 |
| RoPE dimensions, base | 64 of 256 (partial), 10,000,000 |
| sparse-attention indexer heads, key length, top-k | 4, 128, 2,048 |
| pooled-key compression ratio (`attention.compress_ratios`, per layer) | 4 on the attention layers |
| Gated DeltaNet: inner size, state size, groups (K heads), V heads (`ssm.time_step_rank`), conv kernel | 6,144, 128, 16, 48, 4 |
| experts, used per token, expert width, shared expert width | 512, 10, 640, 640 |
| n-gram table (PLE): layer, n-gram size, heads per n-gram, row width (`embedding_length_per_layer_input`), conv kernel | layer 1, 3, 8 (so 16 heads), 160, 4 |
| vocabulary (output rows) | 248,320 |
| RMS norm epsilon | 1e-6 |
| context (training) | 262,144 (the v5 preset runs 131,072) |

**Layer kinds:** the file gives the recurrent layers explicitly (`attention.recurrent_layers`, 48 booleans); Miner
Llama's notes count 36 Gated DeltaNet layers and 12 attention layers (every fourth, the `full_attention_interval` 4
pattern). Layer 1, a DeltaNet layer, also reads the n-gram table.

## 2. One token through the trunk

1. **Embedding:** the token's row of `token_embd` (248,320 × 2,560), repeated into the 4 residual streams.
2. **Per layer** (in order):
   1. at the first layer on each card: the residual is cast to Q8_0 for the transfer between cards and back
      (`build_hop_cast`, the preset's `LLAMA_HOP_CAST=q8_0`; KLD-checked as no measurable loss);
   2. at layer 1: the n-gram table step (section 4);
   3. **hyper-connection mix before the block** (`build_hc_mix`): RMS norm over the 4 × 2,560 streams times a weight;
      a down projection 10,240 → 320 (merged with a 10,240 → 4 "inject" projection), scaled by 1/4, SiLU; an up
      projection 320 → 10,240; the gated pre-mix of the 4 streams into one 2,560 vector (`ggml_dsv4_hc_pre_gated`);
   4. **the block:** Gated DeltaNet or attention (section 3) on that vector;
   5. **hyper-connection combine** (`build_hc_combine`): weights 2 × sigmoid(inject), each stream gets
      residual + weight × block output (`ggml_dsv4_hc_post`);
   6. the same mix, then the **MoE block** (section 3), then the same combine.
3. **Head:** a final hyper-connection mix (`hc_head_*`), a Hadamard input transform (`build_hadamard_input`), the
   output projection (2,560 → 248,320, with an output scale), and sampling on the cards (the preset's `-bs`:
   temperature 1.0, top-p 0.95, top-k 20).

## 3. The three blocks

**Gated DeltaNet** (36 layers, `build_layer_attn_linear`):
- projections: QKV and the output gate z (merged `attn_qkv_gate`, 2,560 → 2 × 2,048 + 6,144 + 6,144), and beta and
  alpha (merged, 2,560 → 48 + 48);
- beta = sigmoid; gate = softplus(alpha + dt bias) × A;
- causal convolution over the last 4 positions with SiLU and L2 norm of Q and K, fused (`ggml_gdn_conv`, F32 kernel)
  or not (`ggml_ssm_conv`), against the layer's conv state;
- the recurrent update (`build_recurrent_attn`, op `GATED_DELTA_NET`): one 128 × 128 state per V head, 48 heads;
- RMS norm of the output gated by sigmoid(z) (`build_norm_gated`), then the output projection 6,144 → 2,560.

**Attention** (12 layers, `build_layer_attn`):
- Q with its gate (2,560 → 2 × 24 × 256), K and V (2,560 → 2 × 256 each); RMS norm of Q and K; RoPE on 64 of 256
  dimensions;
- **sparse selection** when the layer's compression ratio is set (`build_qsa_sel`): an indexer (Q 2,560 → 4 × 128,
  K 2,560 → 128, normed) scores pooled keys (`ggml_lightning_indexer`, `_rows`), keeps the top 2,048 positions
  (`ggml_top_k`, `ggml_top_k_mask`, `ggml_range_mask`), against a key pool kept on each card (`build_kpool_dev`);
- attention over the kept cells (`build_attn_qsa`, the preset's sparse Pascal flash-attention kernels) or dense
  (`build_attn`);
- output × sigmoid(gate), then the output projection 6,144 → 2,560.

**MoE** (every layer, `build_layer_ffn`):
- router 2,560 → 512, softmax, top 10, weights normalized;
- experts: gate and up (fused `ffn_gate_up_exps`) 2,560 → 2 × 640, SiLU, down 640 → 2,560, in the routed experts'
  type (Q2_0 in the Swift file);
- the shared expert (640 wide), scaled by sigmoid(2,560 → 1), added.

## 4. The n-gram table (layer 1, `build_ple`)

- **On the host:** for each token the previous 2 tokens give 16 hashed row indices into `per_layer_tok_embd`, the
  28.8 GB table (IQ4_NL) that stays on the SSD, memory-mapped; Miner Llama asks for the rows a verify pass will read as
  soon as each token is drafted (`LLAMA_DRAFT_PREFETCH=1`). The rows (16 × 160 = 2,560 values) form the embedding
  `emb`.
- **On the card:** key = `ple_key` × emb (2,560 → 10,240), value = `ple_value` × emb (2,560 → 2,560); per-stream RMS
  norms; a score per stream from key · query (the residual), sqrt-magnitude sigmoid gate; the gated value through
  another norm, then a depthwise causal convolution (kernel 4, dilation 3) over a state of past positions, added into
  the residual streams.

## 5. The MTP draft (layer 48, `graph_mtp`)

The draft head drafts three tokens a step in the preset: RMS norms of the token's embedding and of the trunk's last
hidden state, a projection of both (5,120 → 2,560 per stream, `nextn.eh_proj`), one attention block and one MoE block
with hyper-connections as in the trunk, its own head mix, and the output projection through a vocabulary shortlist
(`LLAMA_DRAFT_SHORTLIST=32768,8192,2`). Its caches and graphs have their own switches in the preset (`LLAMA_MTP_*`).
A verify pass then runs the trunk on the drafted tokens (multi-token kernels: `GGML_CUDA_MMVQ_PASCAL_*_MT`), with
probabilistic acceptance (`--spec-draft-sampling probabilistic`).

## 6. Operations and where their CUDA code is

| Operation (ggml) | Used for | CUDA entry | Fork source |
|---|---|---|---|
| `MUL_MAT`, `MUL_MAT_ID` | every projection; the experts | `ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id` | `mmvq*` (24 files, incl. the Pascal one- and multi-token kernels), `mmq*`, `mmvf*` |
| `DSV4_HC_PRE` (gated), `DSV4_HC_POST`, `DSV4_HC_COMB` | hyper-connection mix and combine | `ggml_cuda_op_dsv4_hc_*` | `dsv4-hc.cu` |
| `GDN_CONV`, `SSM_CONV` | DeltaNet convolution | `ggml_cuda_op_gdn_conv`, `_ssm_conv` | `gdn-fused.cu`, `ssm-conv.cu` |
| `GATED_DELTA_NET` | DeltaNet recurrence | `ggml_cuda_op_gated_delta_net` | `gated_delta_net.cu`, `gated-delta-net-mma.cu` |
| `LIGHTNING_INDEXER` (and `_ROWS`) | sparse-attention scores | dispatched in `ggml-cuda.cu` | `lightning-indexer.cu` |
| `TOP_K`, `TOP_K_MASK`, `RANGE_MASK` | sparse selection; routing | `ggml_cuda_op_top_k`, `_range_mask` | `topk-moe.cu`, `top-k-mask.cu`, `moe-tail.cu` |
| `FLASH_ATTN_EXT` | attention (dense and the sparse Pascal kernels) | `ggml_cuda_flash_attn_ext` | `fattn*.cu` |
| `RMS_NORM`, `MUL`, `ADD`, `SCALE`, `SIGMOID`, `SILU`, `SOFTPLUS`, `SQRT`, `ABS`, `SGN`, `CLAMP`, `SUM_ROWS`, `CUMSUM`, `CONCAT`, `CPY`/`CAST`, `CONT`, `GET_ROWS`, `SET_ROWS`, `FILL` | the glue | the elementwise, norm, row and copy kernels | `norm.cu`, `binbcast.cu`, `unary.cu`, `getrows.cu`, `set-rows.cu`, `cpy.cu`, `concat.cu`, `cumsum.cu`, `sumrows.cu` |
| `ROPE` | Q and K | `ggml_cuda_op_rope` | `rope.cu` |
| sampling on the cards (`-bs`) | the token | a ggml graph built by `src/llama-sampler.cpp`: top-k, softmax, cumulative sum, argsort, the draw | `top-k.cu`, `softmax.cu`, `cumsum.cu`, `argsort.cu` |

## 7. Host work in Miner Llama v5 (the Celeron's share)

The n-gram hashes and the table's rows (section 4), the KV and recurrent-state bookkeeping and checkpoints, the QSA
k-pool's changed rows (`LLAMA_QSA_KPOOL_DEV=1` keeps the pool on the cards), the server, tokenizer and speculative
bookkeeping. In the port these are NASM on the Celeron (the host profile in [host_kbl.md](host_kbl.md)).

## 8. What this means for the port

- **llm.asm's Qwen3.5/3.6 engine covers the design of three parts:** Gated DeltaNet (its recurrence and convolution),
  MoE routing and grouped experts, and attention with a KV cache. Its kernels are Ampere code and are replaced by
  Miner Llama's imported ones.
- **New for llm.asm:** the four-stream hyper-connections (two mixes and two combines per layer, the 40 KB residual
  between cards), sparse attention with an indexer and a key pool, the n-gram table on the SSD, the boundary cast to
  Q8_0, the MTP draft with its shortlist and probabilistic acceptance, and the layer split itself.
- **The loader** (QUEUES LA31) reads the tensors listed in `load_arch_tensors` (section 1's shapes) from the three
  shards, puts each on its card by the preset's split (`-ts 6,6,6,6,5,6,5,6,3`) and maps the table.
- **The census** (LA03) turns section 6 into the exact kernel list: which instantiations run for a one-token decode,
  a draft pass, a three-token verify pass and a 256-token prompt micro-batch.
