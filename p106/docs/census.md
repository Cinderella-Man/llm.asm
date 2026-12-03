# The kernel census: what Miner Llama launches for Flash-Next (LA03)

**Why:** the port runs Miner Llama's own compiled kernels (imported byte for byte), so to compute a Flash-Next token it
must launch the same kernels, with the same shapes and parameters, in the same order, on the same cards. The census is
that list, recorded from Miner Llama itself on a rig with the release preset.

**How (2026-12-03):** `p106/tools/launch_census/`:
- `launch_log.c`, a library preloaded into `llama-server` (`LD_PRELOAD`), records every launch: CUDA's runtime
  `cudaLaunchKernel` (every `<<<>>>` launch of ggml-cuda) and the driver's `cuLaunchKernel` / `cuLaunchKernelEx` (the
  fork's hand-written PTX kernels): time, card, kernel name, grid, block, dynamic shared memory, stream. It writes the
  record and calls the real function; nothing else changes. CUDA graphs are turned off for the run
  (`GGML_CUDA_DISABLE_GRAPHS=1`, and the preset's `GGML_CUDA_GRAPHS_FORCE` left out), so every launch passes through
  the logged calls; upstream already keeps graphs off on compute 6.1 except where the preset forces them. Launches made
  inside cuBLAS (the router's F32 product on some shapes) may not pass through `cudaLaunchKernel`; the census says
  where it sees them.
- `run_census.sh` starts the server with the release preset (`release/flash-next-v5/settings.env` of the public
  `llms-on-crypto-mining-rigs`, sourced as the release does), sends one chat request and stops it.
- `census_table.py` cuts the log into passes where the cards go quiet, and per pass and kernel counts launches, cards
  and shapes, matched to the cubin tables by mangled name (`kernel_params.py`'s table), so each launch's parameter
  block can be read field by field.

## The first census (2026-12-03, rig 1)

Miner Llama's server with the release preset, CUDA graphs off, the build `pascal-p106-v5-hop-paths` `c38235f98` (the
v5 engine `2d839da1d` plus six hop-path commits whose switches the preset leaves off; the exact `2d839da1d` tarball was
not on a rig), the maker's Swift GSQ-RCO Q2_0 with the MTP draft; one chat request (a 20-token user message, 24 tokens
generated, all reasoning, correct). With the logger in place the server loaded, answered and stopped normally.

- **30,247 launches** of 65 kernel functions (180 distinct instantiations), all through the CUDA runtime: none through
  the driver's `cuLaunchKernel` (the preset does not take the hand-written PTX kernels) and none seen from inside cuBLAS.
- **Every one of the 180 is in the port's cubin tables** (`kernel_params.py`'s table from the v5 build's 206 cubins),
  with its parameter layout, once the per-build hashes in file-local and anonymous-namespace names are set aside
  (`_INTERNAL_<hash>_`, `_GLOBAL__N__<hash>_`, `_cu_<hash>`). So every kernel this generation needs can be imported as
  it is.
- **The shape of a step:** the prompt is one pass of 3,005 launches over all nine cards (47.8 ms of launches); then each
  speculative step is a pass of about 2,690 launches through all nine cards (25.7–27.7 ms of launches; 241–631 a card,
  card 8 the most when the draft's catch-up joins it) and the draft's passes of 391 launches on card 8 alone (11.2–11.4
  ms). At the 5.5 µs a launch the kit measured for the port's own push buffers (one more launch back to back), a pass of
  2,690 launches costs about 15 ms of launching if every launch is a QMD of its own: the launch graph (LA32) has to
  keep that off the critical path (all cards' push buffers built once, patched per token, submitted together).
- Tables (kernel function, launches, cards, instantiations): [the verify pass](tables/census_verify_pass.tsv) (2,690
  launches, 51 functions: `mul_mat_vec_bf16_pascal` 387, `quantize_q8_1` 312, `unary_op_kernel` 234, `k_bin_bcast` 229,
  `rms_norm_f32` 148, ...), [a draft pass](tables/census_draft_pass.tsv) (391, 36 functions) and
  [the prompt pass](tables/census_prompt_pass.tsv) (3,005, 37 functions: `mul_mat_q` and its quantizer 445 each, ...).

**Parameter blocks (09:52–09:57, rig 1, the same run with `LAUNCH_PARAMS=1`):** every launch's parameter block
recorded (each parameter's bytes at its offset, from the driver's `cuFuncGetParamInfo`), 30,236 launches, the reply
again correct. `census_params.py` reads them field by field from the cubin tables: in a verify pass on card 0,
`rms_norm_f32` gets `ncols=2560, nchannels=4, stride_row=2560, eps=1e-06`, the activation quantizer `quantize_q8_1`
gets `ne00=2560, ne1=4` (the four tokens of a verify pass at Flash-Next's row length: the shape the kit's step 4d
checks on the card), the bf16 products their row counts (320, 10,240, 48) and strides, the hyper-connection and Gated
DeltaNet kernels theirs. That is what the port's launches must be filled with (LA32). The raw log (device addresses
of that run) stays with the run's records.

**Where every weight pointer points (10:15, from that run's parameter blocks):** Miner Llama gives each card one
VRAM buffer for its weights and lays the tensors out in the order the model code creates them
(`src/models/qwen4exp.cpp`, `load_arch_tensors`: per layer the two hyper-connection mixers, the token mixer, the
per-layer embedding block, then the router, the three expert tensors and the shared expert; card 8 starts with the
output layer's four tensors), each at ggml-cuda's 128-byte alignment, quantized tensors padded to whole 512-value
rows. `census_tensors.py` rebuilds that layout from the GGUF's tensor table (`p106/tools/gguf_tensors.py`, which
reads only the start of each shard), finds each card's buffer base in the parameter blocks and checks every pointer:

| | |
|---|---|
| tensors placed | 1,222 on the nine cards (157, 152, 151, 152, 126, 151, 127, 151 and 55), the two embedding tables on the host |
| pointers into a card's weight buffer at a tensor's first byte | all of them, on every card (156 on card 0 … 54 on card 8); none elsewhere |
| each quantized kernel's type against its tensor's | the same everywhere (`mul_mat_q<23>` on IQ4_XS, `<12>` on Q4_K, `<42>` on Q2_0, …) |
| read through a struct parameter | `output.weight` (the head's kernel takes an argument struct) |
| not read in this census | `blk.1.ple_conv1d.weight` (open: the per-layer embedding's convolution reads it some other way) |

So a launch's parameter block from the census can be replayed by the port with its own base per card in place of
Miner Llama's, now that the port's loader lays the tensors out the same way (LA53: on rig 2 at 10:32 every one of the
1,222 tensors landed at the census layout's card and offset, [loader.md](loader.md)). The layout is in
[tables/flash_next_v5_layout.tsv](tables/flash_next_v5_layout.tsv) (card, offset, bytes allocated, tensor, type) and
the file's tensor table in [tables/flash_next_v5_tensors.tsv](tables/flash_next_v5_tensors.tsv). The pointers outside
the weight buffers (the compute buffer, the caches and recurrent states, the host's hop and input buffers) are next
(LA54).

**The other pointers, a first map (card 0, by the kernels and parameters that use them):**

| region | values, uses | read or written by | what it is |
|---|---|---|---|
| 3.0 MiB at the start of a 32 GiB reservation per card (card 1's 32 GiB above card 0's) | 12, 922 | `quantize_mmq_q8_1` (`vy`), `mul_mat_q` (`y`), flash attention's `dst_meta`, `VKQ_meta` | ggml-cuda's virtual-memory pool: quantized activations and attention scratch, reused within a pass |
| 127.3 MiB | 135, 7,166 | `k_bin_bcast`, `cpy_scalar_contiguous`, the norms, every activation | the compute buffer (ggml's graph allocator) |
| two 16-byte words | 2, 12 | `ggml_cuda_keepalive_kernel` | the keep-alive kernel's word (v5's `GGML_CUDA_KEEPALIVE`) |
| two buffers | 2, 40 | `k_set_rows` (`dst`), `lightning_indexer` (`K`, `R`), `top_k_mask` | the indexer's key cache (layer 3, the card's attention layer) |
| two buffers | 1 + 1, 38 | `rope_multi` (`dst`) and `k_set_rows` into them, flash attention's `K_ptr`, `V_ptr` | the attention layer's K and V cache |
| 51.8 MiB | 11, 242 | `gdn_conv_f32` (`cache`, `tails`), `gated_delta_net_cuda` (`state`), `fill_kernel` | the five Gated DeltaNet layers' convolution and recurrent states |

**What changes from pass to pass (10:30):** the census's later passes repeat in two shapes, a verify pass of 2,690
launches over the nine cards and a draft pass of 391 on card 8, the same kernels with the same grids. Between two
verify passes (the census's passes 215 and 217) 2,626 of the 2,690 parameter blocks are byte for byte the same; of the
other 64, 48 are the MoE router's `topk_moe_cuda`, whose blocks differ only in three padding bytes of its
`topk_moe_config` (after the `tail` flag: stack bytes, not a value), and 16 are the hop mailbox's `k_hop_mb_send` and
`k_hop_mb_recv`, whose argument block's last word is the mailbox's sequence number (25, 41, 49 in passes 212, 215,
217). Between draft passes 388 of 391 are the same, the other 3 the router's padding. So the positions, the token
count and the caches' fill are not in the parameters (Miner Llama uploads them as tensors before each pass): a pass's
launches can be built once, as the port's push buffers, and submitted again each pass with only the hops' sequence
numbers and the input uploads new. That is what v5's forced CUDA graphs do; here it falls out of the data.

**Every allocation, and each card's memory (10:34–10:50, rig 1, the census again with `ALLOC_LOG`):** the logger
also recorded every allocation (336: 105 `cudaMalloc` and their frees, 53 `cudaMallocHost`, 25 `cudaHostAlloc`, 10
reservations of ggml-cuda's virtual-memory pool and 19 mappings into them), 32,994 launches, the reply again correct.
Each card's weight buffer is one `cudaMalloc` of exactly the rebuilt layout's size (4,431.2 MiB on card 0 …), and the
MTP draft's is one of 2,562.0 MiB on card 8 that starts with the draft's own token embeddings (675,430,400 bytes), then
its head, block 48 and its `nextn` tensors. With the allocations live during a pass as the regions, every pointer of a
verify pass and of a draft pass falls in one, and each region gets its true size. The device memory a verify pass
uses, MiB (the K/V cache sized for Flash-Next's 131,072-token context; the pool reserves 32 GiB of addresses a card
and maps 4 MiB of it):

| card | weights | MTP draft | compute | K/V cache | indexer caches | recurrent states | other | pool | all, of 6,144 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 4,431.2 | | 207.4 | 257.0 | 65.6 | 63.8 | | 4.0 | 5,029.0 |
| 1 | 4,384.9 | | 175.9 | 513.0 | 129.6 | 49.9 | | 4.0 | 5,257.3 |
| 2 | 4,399.6 | | 175.5 | 257.0 | 65.6 | 62.3 | | 4.0 | 4,964.1 |
| 3 | 4,401.3 | | 175.9 | 513.0 | 129.6 | 49.9 | | 4.0 | 5,273.6 |
| 4 | 3,677.9 | | 175.5 | 257.0 | 65.6 | 49.9 | | 4.0 | 4,229.9 |
| 5 | 4,415.9 | | 175.5 | 257.0 | 65.6 | 62.3 | | 4.0 | 4,980.4 |
| 6 | 3,683.8 | | 175.9 | 513.0 | 129.6 | 37.4 | | 4.0 | 4,543.7 |
| 7 | 4,427.4 | | 175.5 | 257.0 | 65.6 | 62.3 | | 4.0 | 4,991.8 |
| 8 | 1,907.9 | 2,562.0 | 570.7 | 514.0 | 292.2 | 12.5 | 5.0 | 6.0 | 5,870.3 |

(Cards 1, 3 and 6 hold two attention layers, so twice the K/V and indexer caches; card 8 holds the draft's own
contexts too. Buffers no pointer of the pass touches, such as the context checkpoints' stores, are not counted.)
The replay tables below are from this run (passes 220 and 219); the first run's clustered regions gave the same
counts.

**What the host copies around a verify pass (10:52–11:05, rig 1, the census a third time, the logger now also
recording every copy and fill; `census_replay.py --copies`, pass 221):** 135 copies from the end of the draft pass
before to the start of the next, every card address resolved to its buffer:

| card | host to card | card to card (during the pass) | card to host |
|---|---|---|---|
| 0 | 9 before the pass, 85,296 B: four small inputs (4, 3,208, 64 B and three of 32 B) and the four tokens' two 40,960-byte input rows (4 × 2,560 floats), all into its compute buffer | 8, 251,016 B (the per-layer embedding's convolution weights copied out in four 20,480-byte rows, a 163,840-byte state, the 3,208-byte input, two 1,024-byte rows) | |
| 1 to 7 | 7 each, 3,376 B, uploaded just before the card's part: the same four small inputs | 3 or 5 each (5,256 or 7,304 B) | |
| 8 | 13, 3,440 B during the pass; 7, 44,328 B after it (the next draft pass's inputs) | 4, 46,216 B | 2 × 40 B before; 16, 976 B after: 4 × 4 B and 12 × 80 B, the verify's results |

So beyond the fixed launches, a pass needs per card a handful of small input uploads (3,376 bytes on cards 1 to 7),
the two input rows on card 0 and under 1 KB of results read back from card 8: about 127 KB of host traffic for the
whole pass. Which input each small upload is (positions, masks, the n-gram rows' ids) is next to name, from the
compute buffer offsets they land at and the launches that read them.

**A verify pass as a replay table (10:30, `census_replay.py`):** every launch of one verify pass (the census's
pass 217) with its kernel, grid, block, shared memory and parameter block, and every pointer in the block resolved to
a region and an offset: the weights by tensor (from the layout above), the other buffers as clusters of the
pointer-typed parameters' addresses over the whole census, and inside struct parameters (the hop mailbox's argument
block, the bf16 products' and others' argument structs) each 8-byte-aligned word that falls in one of those regions.
2,690 launches on the nine cards; 1,245 pointers into the weights, 6,855 into the other regions (1,256 of them words
inside structs); no pointer parameter outside every region (with the allocation log's regions, pass 220 of the second
run: the same 1,245 and 6,855, of them 1,256 struct words, none outside; a pool reservation counts only as far as it
is mapped, and a struct word must be 4-byte aligned, or packed constants such as a `uint3`'s two words read as an
address inside the 32 GiB reservation). The table keeps each block with its relocated words
zeroed, which is what stays the same whatever addresses the port's buffers get:
[tables/replay_verify_pass.tsv.gz](tables/replay_verify_pass.tsv.gz) (the regions' sizes at its end). The MTP draft
file's weights sit in a buffer of their own on card 8, laid out the same way (its output head first, then block 48 in
`load_block`'s order, then the block's six `nextn` tensors; `census_tensors.draft_layout`): all 17 of its pointers at a
tensor's first byte and all 33 tensors read. A draft pass (pass 216, 391 launches on card 8) then resolves fully: 113
pointers into the draft's weights, 984 into the other regions, none outside (the second run's pass 219 with the draft's
embeddings in its layout: 117 and 977):
[tables/replay_draft_pass.tsv.gz](tables/replay_draft_pass.tsv.gz). The draft file's tensor table is
[tables/flash_next_v5_draft_tensors.tsv](tables/flash_next_v5_draft_tensors.tsv).

**Replayed on the port (LA55):** five launch kinds of the pass, Miner Llama's `rms_norm_f32`,
`mul_mat_vec_bf16_pascal`, the SiLU and the broadcast add and multiply, launched by the port's own driver with these
blocks (only their pointers moved), each output against a CPU reference (the add and multiply bit for bit): all pass
on rig 2 ([first_light.md](first_light.md)). With the BF16 product's four instances, the sigmoid, the scale, the
activation quantizer, the hyper-connection mixer's input and output, the MoE's weighted sum and the gated norm that
is fifteen of the pass's 87 kernel instances, 1,593 of its 2,690 launches. With the 32- and 128-thread norms, the
softplus, the log, the absolute value, the sign, the step and the square root (each built with its negative control
by `replay()` in `rig/build_first_light.sh`, run by `rig/replays.sh`) that is 23 instances, 1,692 launches (224 of
card 0's 342; `tools/launch_census/replay_coverage.py` counts it from the replayed launches). With the MoE's Q2_0
expert products for several tokens at once (`mul_mat_vec_q2_0_pascal_mtok`: up and gate fused with SwiGLU, with and
without the shared expert in the same launch, and the down rows; `gp10x_replay_mtok_test.asm`) 25 instances, 1,788
launches (236 of card 0's 342). `tools/launch_census/find_cubin.py` names the carved cubin that holds a launch's
kernel. With the router's top-k (`topk_moe_cuda<512>`: the softmax over 512 experts, the top 10, normalised) and the
shared expert's gate (`mul_mat_vec_f`, an F32 row times each token) 27 instances, 1,884 launches (248 of card 0's
342). The tests from here on share their steps through `tests/fakerm/replay_common.inc`. The router's own F32 product (`ffn_gate_inp`, 2,560 × 512, for 4 tokens) is not in the census: on compute 6.1 Miner Llama sends an F32 product of more than 3 tokens to cuBLAS, whose launches do not pass through the logged calls ([first_light.md](first_light.md); QUEUES LA56). With
seven small element-wise kernels (the float-to-int and half-to-float copies, the float and half fills, the gated
sigmoid and SiLU, the clamp; `gp10x_replay_elem_test.asm`) 34 instances, 2,011 launches (265 of card 0's 342).

**A whole layer replayed against Miner Llama's own buffers (13:53, rig 1, [layer_replay.md](layer_replay.md)):** a
census run with the logger's snapshot (`SNAP_DIR`) recorded card 0's buffers before and after the first 4-token verify
pass's layer 0. The port ran the layer's 87 launches and copies on the "before" buffers, and every one of the 11 buffers
(633.6 MiB) came out byte for byte as Miner Llama's "after" buffers. With it, 50 of the pass's 87 kernel instances are
checked, covering 2,280 of its 2,690 launches (311 of card 0's 342). What the host uploads before each pass, and what each upload is: [pass_inputs.md](pass_inputs.md). `replay_block.py` makes any launch of
the table into the include such a test reads.

Card 8 has the same kinds plus the MTP draft model's own weights (`mul_mat_q<8>`, Q8_0) and compute buffer, and a
second pool reservation for the draft's context. For the replay each region gets the port's own base, the same
offsets; the values that change from pass to pass (positions, token counts, the cache's fill) come from comparing the
passes' blocks (LA54).

Left for LA03: the time each launch takes (with `GGML_CUDA_PROFILE` or events), the per-layer outputs for a fixed
greedy prompt, and the agent check's numbers on the rig for the bar.
