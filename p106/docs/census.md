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

## Every pass shape and a long context (2026-12-04, rig 1, LA84)

**Why:** the reply test replays the lists census r15 recorded at positions 0 to 88. A longer chat runs other lists:
the cache view grows in steps of 256 cells and the sparse attention's pool tables in steps of 64 rows, and a prompt
whose length is not a multiple of 4 ends with a pass of 1 to 3 tokens. These three censuses record such passes with
every launch's parameter block, for the port's lists at any position (LA85); their replies are the references for
the port's chat (LA87).

**How:** census r15's settings (no MTP draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, the request's seed 42,
graphs off, every launch's parameter block, every allocation and every upload's bytes), no snapshot windows.
`run_census.sh` now takes `REM=<r>`: with `ALIGN=4`, the first of the message and the message with a short sentence
added whose templated prompt has 4k+r tokens (the server's own `/tokenize`); if none has, no request is sent.
`census_passes.py <run> <kernel_named.tsv> <kernel_structs.tsv> <out>` cuts each log into passes per card (a card's
pass: its launches with no other card's launch between them; the k-th run of each card is the k-th pass) and writes
per pass and card the tokens, the first position (card 0's positions upload), the launch count, a signature of the
list without the parameter blocks (kernel, grid, block, shared memory) and one with them, a letter per distinct list
on the card (its shape), the fields that differ from the card's previous pass of the same shape, and, where the shape
changes, what changed. `census_shapes_across.py` lines the lists of several runs up by signature. The clock keep-alive
kernel (`GGML_CUDA_KEEPALIVE`, launched when a card has been idle: one launch in 152, 53 and 62 of the three runs'
card-passes) is counted apart and is no part of a shape. Each reply is kept as token ids: Miner Llama's tokenizer
(`tok_oracle`) on the reply's text (`reply_records.py` writes the candidates for the joint the server strips between
the reasoning and the answer), checked by `reply_tokens.py`: as many tokens as the server generated, and each fed
token's row equal to the embedding row the server uploaded for it (one row a token, one token a row, over the prompt
and the reply).

| run | message | prompt | passes (warm-up, prompt, reply) | generated | launches | request |
|---|---|---|---|---|---|---|
| r18a | a code listing (a job runner, 109 lines) and three questions about it | 999 = 4·249+3 | 571 (2, 249×4 + 1×3, 319) | 320 (the limit) | 1,513,712 | 39.6 s |
| r18b | "Write a short Python function that adds two numbers. Thank you." | 65 = 4·16+1 | 82 (2, 16×4 + 1×1, 63) | 64 (the limit) | 221,106 | 7.3 s |
| r18c | "Write a short Python function that adds two numbers." | 62 = 4·15+2 | 76 (2, 15×4 + 1×2, 58) | 59 (end of turn) | 204,860 | 6.8 s |

The messages, prompts, prompt token ids, replies and reply token ids:
[tables/census_r18_replies.json](tables/census_r18_replies.json) (all three replies checked; r18c's ends on the
end-of-turn token). r18c's reply starts as r15's did ("The user wants a short Python function that adds two numbers.").

**How many lists:** 17 a card over the three runs ([tables/census_r18_lists.tsv](tables/census_r18_lists.tsv)); every
list of census r15 is among them except card 8's 4-token last prompt pass with the output head, which only a prompt of
4k tokens has (r15 has it). Card 0 (card 8 in brackets):

| list | launches | passes |
|---|---|---|
| warm-up (2 passes of 2 tokens) | 356 (182) | every run's passes 0-1 |
| the prompt's first pass (the recurrent states filled: 11 more fills, 2 on card 8) | 350 (103) | every run's pass 2 |
| a 4-token prompt pass, cache view 256 | 339 (101) | positions 4-248 |
| the same at each later step (below) | 339 (101) | six lists in r18a, positions 252-992 |
| the 3-token last prompt pass | 345 (180) | r18a, at 996 |
| the 2-token last prompt pass | 345 (180) | r18c, at 60 |
| a 1-token pass, cache view 256, pool rows 64: the reply's, and the 1-token last prompt pass | 346 (182) | r18b at 64-127, r18c at 62-119 |
| the same at 1,024 cells and pool rows 256, and each step after | 346 (182) | five lists in r18a, positions 999-1,317 |

On card 8 the prompt's last pass (3 or 2 tokens) adds the output head and the sampler (180 launches against 101); a
1-token prompt tail is a reply pass. Passes of 2 to 4 tokens attend with `flash_attn_tile<256,256,4,4>` (grid
1,5,6) and `flash_attn_combine_results`; 1-token passes with `flash_attn_mask_to_sparse_indices` and
`flash_attn_ext_sparse_pascal` (the preset's sparse decode attention), and their products with the 1-token kernels.
(Correction, LA85: the 2-token passes, the warm-up's and r18c's last prompt pass, attend with the sparse decode kernels
too: the preset's rule V ≥ 0.45 · n · (4R+3) holds for them; [list_rules.md](list_rules.md).)

**Where a list changes with the position:** at two quantities only, both stepping every 256 positions. With s the
pass's first position and n its tokens: the pool tables' rows R = max(64, ⌈(⌊(s+n)/4⌋+1)/64⌉·64), which steps on
the pass whose last token is at 256k−1 (r18a: 252, 508, 764 in the prompt; 1,023, 1,279 in the reply), and the cache
view V = max(256, ⌈(s+n)/256⌉·256), which steps on the next pass (256, 512, 768; 1,024, 1,280). So each step is two
lists, one pass long and then the rest; nothing else in any list moves with the position.
- With R (the indexer's side): `lightning_indexer_kernel_vec` grid (R/64, n, 1), `n_kv` = R and its strides;
  `range_mask_kernel` `n` = R, `nb1`, grid (⌈R/256⌉, n, 1); `k_argsort_f32_i32` block the power of two ≥ R (at least
  64), shared memory 4 × block, `ncols` = R, `ncols_pad`; `top_k_mask_kernel` `n_top`, `n_pick`, `sk1-3`, `ss1-3`;
  in 1-token passes `flash_attn_ext_sparse_pascal` grid (R/16, 2, 1) and `a.n_kv_max` = 4R+3, as
  `flash_attn_mask_to_sparse_indices`' `n_kv_max`. (LA88: the grid is min(R/16, 20), already 20 at R = 384 in r18a,
  and `n_kv_max` = 4·min(R, 512)+3; the next section.)
- With V (the cache's side): the half fill's grid (V/256) and `k` = V; `top_k_mask_kernel` `n_kv` = V, `sm1-3`,
  `sd1-3`; in passes of 2 to 4 tokens `flash_attn_tile` `ne11` = V, `nb31-33`; in 1-token passes
  `flash_attn_mask_to_sparse_indices` `ne30`, `s31`, `s33` and `flash_attn_ext_sparse_pascal` `a.m_nb1`, `a.m_nb3`.
  (Strides scale with V and, where they span the tokens, with n.)

**What changes inside one list:** only three things, on every card. (1) In prompt passes the server's four rotating
input copies: each pointer to a pass's inputs (positions, cache rows, pool ranges, the embedding and n-gram rows, the
recurrent states' ids, the hop's destination) takes four values in turn (in r18a's list at positions 4-248, 61 changes
in 62 passes); reply passes keep one copy (r18a: no change in 24, 255 and 38 passes). (2) The hop mailbox's sequence
number, 8k+1 in the server's pass k (the same in every card's send and receive). (3) Padding bytes no field covers
(`topk_moe_config` +16, as before; one word of `mul_mat_vec_q_pascal_glu`'s arguments once in the warm-up). The token
count, the positions and the cache's fill are not in the parameter blocks otherwise; they are in the uploads (LA54).

**Not recorded:** a cache view of 3,840 cells and more, where the preset moves passes of up to 4 tokens to the sparse
kernel too (`GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO` 0.45); pool rows over 384 and views over 1,536 (expected to
follow the same rules, not seen). Recorded since by census r19 (LA88), the next section.

## Past a cache view of 3,840 cells (2026-12-04, rig 1, LA88)

**Why:** LA84's censuses reached position 1,318 (pool rows to 384, views to 1,536). From a cache view of 3,840 cells
the preset (`GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO` 0.45) moves 4-token passes to the sparse attention kernel, so a
chat whose prompt or history passes about 3,600 tokens runs lists nobody had recorded.

**How:** census r19 with r18a's settings exactly (no MTP draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, the
request's seed 42, graphs off, every launch's parameter block, allocation and upload, no snapshot windows), a longer
coding request (a log-structured key-value store: three files, its command-line tool and tests, eight reported
problems) whose templated prompt is 4,211 = 4·1052+3 tokens (counted beforehand with `tok_oracle`, which gives r18a's
999 ids exactly), 64 tokens generated. 1,118 passes (2 warm-up, 1,052×4 + 1×3 prompt, 63 reply), 2,865,826 launches;
the request took 72.5 s with the logger (prompt 67.85 s, reply 4.69 s). The reply is the 64 tokens of reasoning the
limit allowed, kept as checked token ids ([tables/census_r19_reply.json](tables/census_r19_reply.json): the count the
server's, 48 of the 63 fed reply tokens with a row seen earlier, every row consistent). New tools:
`census_upload_select.py` (which upload files a copy needs: card 0's positions and token rows of every pass, and every
upload of the passes asked for and of those where the 4-token attention changes), `census_rule_check.py` (the rule
below checked per card, the fields that change inside a list against r18's, the new kernels' parameters decoded) and
`census_list_diff.py` (two passes' lists, kernel by kernel).

**The switch:** pass 898, position 3,584, on every card: the pass where the cache view steps to 3,840 cells, so it is
one of LA84's cache-view steps. `flash_attn_tile` (grid 1,5,6) and `flash_attn_combine_results` (grid 4,24,1) give way
to `flash_attn_mask_to_sparse_indices` (grid n,1,1; `ne30` = `s31` = V, `s33` = nV, `n_queries` = n, `n_kv_max` 2,051)
and `flash_attn_ext_sparse_pascal` (grid 5,2,4, block 32,3,1; `n_q` 4, `n_kv_max` 2,051, `m_nb1` = V, `m_nb3` = 4V);
the launch count stays (card 0: 339). The engine's rule (`fasp_rule_takes`): a call of at most 8 query tokens takes the
sparse kernel once V ≥ 0.45 · n · `n_kv_max`, where `n_kv_max` = 4·min(R, 512)+3 (the indexer keeps 512 pools of 4
cells: 4R+3 seen to R = 384, 2,051 from R = 960 on). For n = 4 past R = 512 that is V ≥ 3,692, so the first view is
3,840; a 1-token pass always qualifies. The 3-token last prompt pass at 4,208 (view 4,352) is sparse too (grid 7,2,3);
2- and 3-token tails at other views follow the same inequality (not recorded). The kernel's splits are grid x =
min(⌊`n_kv_max`/64⌋, ⌈40/2n⌉) (`fasp_pick_splits`, NSM 10, two KV heads): 5 for 4 tokens, 7 for 3, 20 for 1, so past
R = 512 nothing in the sparse kernel moves with R, and the 1-token grid is R/16 only up to R = 320.

**A new change at 1,024 pool rows:** at pass 1025 (position 4,092, the pool-row step from 1,024 to 1,088 rows) every
QSA layer's top-k over the pools leaves the bitonic `k_argsort_f32_i32` (grid n, block 1,024, shared memory 4,096) for
the radix top-k: `top_k_radix_init` (grid 1; `nrows` = n, `k` = 512), four rounds of `top_k_radix_histogram` (grid
2n; `ncols` = R, `block_cols` 768, `blocks_per_row` 2, `shift` 24, 16, 8, 0) and `top_k_radix_select` (grid n), then
`top_k_radix_gather` (grid 2n): 9 launches more per QSA layer (card 0: 339 → 348; cards 1, 3 and 6 hold two of the 12
QSA layers: +18). The 1-token reply passes (R 1,088) take CUB's argsort instead (`init_indices` grid 5,
`init_offsets`, `DeviceRadixSortSingleTileKernel`): 2 launches more per layer (card 0: 346 → 348). The engine's choice
(`top_k_pick`): bitonic while R ≤ 1,024 for 2 to 5 rows (R ≤ 512 for 1 row); past that the radix top-k for 2 or more
rows, and for 1 row CUB's argsort up to R = 4,096, the radix top-k beyond. The radix kernels' `blocks_per_row` =
min(⌈R/1,024⌉, 64) and `block_cols` = ⌈R/(256·`blocks_per_row`)⌉·256 move only with R. Not recorded: 1-token passes
at R 576 to 1,024 (CUB's argsort by the source), the radix top-k past R = 1,088, views past 4,352.

**LA84's rule past 1,536 cells: it holds.** On every card the 4-token prompt list changes 32 times between positions 4
and 4,204, every time at a pool-row step (the pass at 252 mod 256) or a cache-view step (the pass at 0 mod 256), never
elsewhere. The switch and the radix top-k arrive on such steps (the switch on a view step, the radix on a row step),
so a step can bring other kernels, not only other sizes. Inside a list nothing new changes: r19's fields that change
within a list are among r18's (the rotating input copies, the hop's sequence number, `topk_moe_config`'s padding). r19's
lists up to position 1,016 are r18a's, signature for signature; the four runs have 45 lists a card
([tables/census_r19_lists.tsv](tables/census_r19_lists.tsv)). Card 0 past position 1,536 (card 8 in brackets):

| list | launches | passes |
|---|---|---|
| a 4-token prompt pass, dense attention, two lists a 256-cell step to view 3,584 | 339 (101) | positions 1,532-3,580 |
| a 4-token prompt pass, sparse attention, views 3,840 and 4,096 | 339 (101) | 3,584-4,088 (two lists a step) |
| the same with the radix top-k (R 1,088): the pool step, then view 4,352 | 348 (110) | 4,092; 4,096-4,204 |
| the 3-token last prompt pass, sparse attention, radix top-k | 354 (189) | 4,208 |
| a 1-token reply pass, R 1,088, view 4,352, CUB's argsort | 348 (184) | 4,211-4,273 |

**Copies:** the run is on rig 1, and all of it on the build host (sizes and md5 the same; the 73,473 upload files by
count, total size and an md5 of every file's md5). `census_upload_select.py` picked the 8,401 needed first (card 0's
positions and token rows of every pass, and every upload of 31 passes around positions 3,584, 3,840, 4,096, the
prompt's end and the reply's ends); they took 11 s, so the rest followed (35 s).

## The steps r19 did not reach (2026-12-04, rig 1, LA89)

**Why:** r19 (LA88) left four kinds of list unrecorded: 1-token passes at pool rows 576 to 1,024, the 2- and 3-token
last prompt passes where they move to the sparse kernel, the radix top-k's own steps past R = 1,088, and, past about
16,000 tokens, the 1-row top-k past R = 4,096.

**What the engine's source says** (Miner Llama at the rig's commit): the sparse switch is V ≥ 0.45 · n · `n_kv_max`
(`fasp_rule_takes`) with `n_kv_max` = 4·min(R, 512)+3 (`qwen4exp.cpp`: 512 pools of 4 cells kept, plus 3). For a
prompt of 4k+n tokens the last pass has V = 4R while R ≤ 512, so a 2-token pass is sparse at every view (0.9·(V+3) ≤ V)
and a 3-token pass at none while R ≤ 512, then from V ≥ 1.35 · 2,051 = 2,768.85, the view 2,816. (r18c's 2-token tail at
position 60 was sparse already, grid 4,2,2; the LA84 table above that puts 2- to 4-token passes on `flash_attn_tile`
holds for 3 and 4 there, not for 2.) The top-k (`top_k_pick`, CUB's own top-k not built with CUDA 12.9): bitonic while R ≤ 512, and
for 2 or more rows (up to the card's SM count) while R ≤ 1,024; past that the radix top-k for 2+ rows, and for 1 row CUB's argsort while R ≤ 4,096, the radix top-k
beyond.

**How:** four censuses with r19's settings exactly (no MTP draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, the
request's seed 42, graphs off, every launch's parameter block, allocation and upload, no snapshot windows), prompt
lengths counted beforehand with `tok_oracle` (the server's `/tokenize` agreed on each):

| run | message | prompt | passes (warm-up, prompt, reply) | generated | launches | request |
|---|---|---|---|---|---|---|
| r20a | a request about a small asynchronous web crawler (three files, ten reported problems) | 2,038 = 4·509+2 | 2,607 (2, 509×4 + 1×2, 2,095) | 2,096 (the limit) | 7,074,934 | 218.2 s |
| r20b | the same request with the crawler's command-line tool and its tests | 2,611 = 4·652+3 | 718 (2, 652×4 + 1×3, 63) | 64 | 1,843,278 | 52.8 s |
| r20c | the same request with the tests and two more problems | 2,343 = 4·585+3 | 651 (2, 585×4 + 1×3, 63) | 64 | 1,672,544 | 43.6 s |
| r20d | a refactoring request around eight of this folder's census scripts, pasted as files | 16,346 = 4·4086+2 | 4,152 (2, 4,086×4 + 1×2, 63) | 64 | 10,927,277 | 388.5 s |

The messages, prompts, prompt ids and replies' ids: [tables/census_r20_replies.json](tables/census_r20_replies.json)
(r20a: 2,096 reply tokens from position 2,038; r20d: 16,346 prompt ids). `census_rule_check.py` now checks the 1-token
passes as it checks the 4-token ones (each change named by whether R or V moved between the two passes, by LA84's
formulas) and lists the 2- and 3-token passes apart.

**r20a, 1-token passes from R 512 to 1,088:** the 2-token tail at position 2,036 (R 512, V 2,048) is sparse (grid
10,2,2, `n_kv_max` 2,051; bitonic top-k over 2 rows). The 1-token list changes 18 times a card between positions 2,047
and 4,096, at every R step (s = 255 mod 256) and V step (s = 0 mod 256), nowhere else. At pass 521, position 2,047 (R
512 → 576), the bitonic argsort gives way to CUB's: `init_indices` (grid ⌈R/256⌉), `init_offsets` (grid 1) and
`DeviceRadixSortSingleTileKernel` (grid 1, block 256, R items), 2 launches more per QSA layer (card 0: 346 → 348). From
there to R 1,088 only R-sized fields move. r20a's lists at positions 2,304-2,558, 2,560-2,814 and 4,096-4,132 are r20c's,
r20b's and r19's reply lists, signature for signature.

**r20b and r20c, the 3-token tail either side of its switch:** at view 2,560 (r20c, R 640) `flash_attn_tile` (grid
1,5,6) and `flash_attn_combine_results` (grid 3,24,1); at view 2,816 (r20b, R 704) `flash_attn_mask_to_sparse_indices`
(grid 3,1,1) and `flash_attn_ext_sparse_pascal` (grid 7,2,3, `n_kv_max` 2,051). The launch count is the same (card 0:
345).

**r20d, to position 16,408:** the 4-token list changes 126 times a card (63 R steps, 63 V steps), each at a step. The
radix top-k's fields follow `blocks_per_row` = min(⌈R/1,024⌉, 64) and `block_cols` = ⌈R/(256·`blocks_per_row`)⌉·256,
the histogram and gather grids n·`blocks_per_row`:

| R | pass, first position | `blocks_per_row` | `block_cols` | histogram grid (4 tokens) |
|---|---|---|---|---|
| 1,088-1,536 | 1025-1536, 4,092-6,136 | 2 | 768 | 8 |
| 1,600 | 1537, 6,140 | 2 | 1,024 | 8 |
| 2,112 | 2049, 8,188 | 3 | 768 | 12 |
| 2,368 | 2305, 9,212 | 3 | 1,024 | 12 |
| 3,136 | 3073, 12,284 | 4 | 1,024 | 16 |

The 2-token tail at 16,344 (R 4,096, V 16,384): the radix top-k over 2 rows (grid 8), sparse attention grid 10,2,2. The
1-token passes at R 4,096 (positions 16,346-16,382) still sort with CUB in one tile (4,096 items; `init_indices` grid
16). At pass 4126, position 16,383 (R 4,160), the 1-row radix top-k: `top_k_radix_init` (`nrows` 1), four rounds of
histogram (grid 5, `blocks_per_row` 5) and select, and the gather (grid 5): 7 launches more per QSA layer than CUB's
three (card 0: 348 → 355; cards 1, 3 and 6, two QSA layers each: +14).

**The rule holds** on every card of every run: no list change at neither step, and no field that changes inside a list
other than those r18 and r19 showed (the rotating input copies, the hop's sequence number, `topk_moe_config`'s
padding). The eight runs r18a/b/c, r19 and r20a-d have 164 lists a card
([tables/census_r20_lists.tsv](tables/census_r20_lists.tsv)). Card 0's launches in the new lists (card 8 in brackets):
2-token tail at R 512, 345 (180); 1-token at R ≤ 512, 346 (182); 1-token with CUB, 348 (184); 3-token tail, either
kernel, 345 (180); 4-token with the radix top-k, 348 (110); 2-token tail at R 4,096, 354 (189); 1-token with the radix
top-k, 355 (191).

**A reply's text does not always give back its tokens.** r20b's reasoning has "aiohttp/stdlib": Miner Llama's tokenizer
splits it `/` + `stdlib`, but the model drew `/std` + `lib` (ids 20,886 and 2,653 for 14 and 12,767), so the text gives
64 tokens with one wrong row. The ids were read off the rows instead (`reply_rows.py`: each fed token's embedding row
looked up among the rows of other censuses' checked tokens, 2,291 known; index 34's row is `lib`'s, and index 33 must
then be the one vocabulary token "/std", `vocab_pieces.py`); with them `reply_tokens.py` passes. So the port's chat must
keep the ids it draws for a reply, and build a later turn's prompt by tokenizing the text, as the server does.

**Not reached:** CUB's single-tile limit (the 1-row path leaves CUB at R 4,096 with one tile; CUB's tile for 4-byte keys
on this architecture is 256 × 19 = 4,864 items by its source, not recorded); `blocks_per_row` past 4 in passes of 2+
tokens (prompts past 16,383 tokens); 2- and 3-token tails at views between those recorded (by the inequality); views
past 16,640.

**Copies:** all four runs stay on rig 1. On the build host: all of r20a and r20b (sizes, md5 and every upload file's md5
compared), and of r20c and r20d all but the upload files plus the upload files the tables need
(`census_upload_select.py`: 4,360 and 30,784 of 43,118 and 270,683), compared the same way.
