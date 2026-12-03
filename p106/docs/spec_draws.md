# The speculative step's host part, bit for bit

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_spec.asm` drafts, accepts and rejects exactly as Miner Llama
v5's host code does for the same seed and the same card outputs: 20,000 draft samples and 20,000 verify steps
identical to the fork's own functions, compiled as they are (natively, and 4,000 more under qemu with the rig's CPU
model).

## What the preset does

The v5 Flash-Next preset drafts with the model's MTP head and verifies by rejection sampling
(`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic --spec-draft-p-min 0`,
`LLAMA_SPEC_REJECT_STOP=1`, sampling `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`, `-bs`). Three random streams take
part in a step:

| Stream | Where | Seed (request seed S) | Ported in |
|---|---|---|---|
| the target's token per row | on the card (`-bs`), one uniform number a row, keyed by position | S | `gp10x_rng.asm` ([sampler_draws.md](sampler_draws.md)) |
| the draft's token per drafted position | on the host: the card keeps the draft head's ten best tokens, the host samples them with top_k(10) → temperature (the request's) → dist | S ^ 0x85ebca6b (`spec_retune`) | `gp10x_draft_sample` |
| the verifier's accept/reject draws | on the host: `common_sampler::rng` | S ^ 0x9e3779b9 (`common_sampler_init`) | `gp10x_reject_verify` |

A seed of 0xFFFFFFFF (the default) means a random seed in Miner Llama; comparisons token for token need an explicit
one in the request.

**The draft's host sampler** (`src/llama-sampler.cpp`): `top_k` sorts the ten candidates with `std::partial_sort`
(libstdc++'s heap select and heap sort, which fixes the order of tied logits), the temperature divides the logits, and
dist takes `expf(logit − max)` per candidate ([host_expf.md](host_expf.md)), sums them in double, draws one
`uniform_real_distribution<double>` number, picks the first candidate whose running sum reaches `sum × u`, and stores
each probability as `float(p / sum)` in double. The candidates as left (sorted, with probabilities) are q.

**The verifier** (`common_sampler_sample_and_accept_n_rejection`, `common/sampling.cpp`): for each drafted token, p
and q are its probabilities under the target row and the draft; if p ≥ q it is accepted without a draw, otherwise one
`uniform_real_distribution<float>` number decides (accept when u < p/q). On a rejection one more draw walks the
residual max(0, p − q) in the card's candidate order, and the step ends. With `LLAMA_SPEC_REJECT_STOP=1` the step also
ends after an accepted end-of-generation token (when drafted tokens follow it) and after a row where the screen head's
grammar stop applies. When every drafted token is accepted, the card's own sample at the last row is added. A grammar
enters as the candidates it rejects (they carry no probability, and what is left is rescaled).

## Tests (`p106/tests/spec/check_spec.sh`, in the build image)

The oracle `spec_oracle.cpp` holds the fork's `llama_token_data_array_partial_sort(_inplace)`,
`llama_sampler_top_k_impl`, `llama_sampler_temp_impl`, `llama_sampler_dist_apply`, `prob_of` and
`common_sampler_sample_and_accept_n_rejection` verbatim (from `2d839da1d`, the commit the v5 rig build was made from),
with stubs for the context: each row's candidates and sampled token come from the record, the grammar is the record's
mask. It is built as Release builds are (`-O3 -DNDEBUG`, baseline x86-64) and run with libm's SSE2 `expf`.

| Test | Result |
|---|---|
| 20,000 draft samples: 0–200 candidates, top-k 10 (and 0, −1, 1, 3, 20, 64, 128, 500), temperatures 1.0, 0.6, 0.7, 1.3, 2.0, 0.05, 0 and −0.5, logits random, tied (pools of 1–4 values, halves, all equal), wide (±120, the `expf` edges) and partly −inf; generators seeded and advanced 0–2,000 outputs | selected token, kept candidates in order, logits, probabilities and the generator's next output all identical |
| 20,000 verify steps: 0–6 drafted tokens, rows of 1–20 candidates in random order, q of 1–10, drafted tokens from q, outside q and end-of-generation, 11,203 rows with a grammar mask (some rejecting everything), screen-head stops, the stop switch on and off | output tokens, draw counts (32,360 draws in 17,023 steps) and the generator's next output all identical |
| the same records' kind, 4,000 more, under qemu with the rig's CPU model (glibc picks its SSE2 `expf` itself) | identical |
| controls: heap ties broken the other way; an acceptance draw where p equals q; the grammar's rescaling left out; the softmax summed in float | each refused |
| host ISA | 463 instructions, none outside the Kaby Lake Celeron's |

## Not here yet

The grammar itself (`llama-grammar`, for tool calls) and the host resample when the grammar rejects the card's token;
top-k above 128 on the host (the bucket sort; the draft uses 10); `LLAMA_SPEC_BLOCK_VERIFY` (not in the preset); which
of the card's position-keyed draws a rejected row leaves unused (`LLAMA_SPEC_KEEP_DRAWS`, not in the preset).
