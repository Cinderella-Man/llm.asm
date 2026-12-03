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

Left for LA03: the time each launch takes (with `GGML_CUDA_PROFILE` or events), the per-layer outputs for a fixed
greedy prompt, and the agent check's numbers on the rig for the bar.
