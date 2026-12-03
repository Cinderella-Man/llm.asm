# How a call's tokens are split into micro-batches

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_taper.asm` splits a call's tokens into micro-batches exactly
as Miner Llama's micro-batch taper does (`--ubatch-taper`; the v5 preset: `short=600:64` with `-ub 512`): for 60,000
calls its micro-batch ends are identical to Miner Llama's `llama_ubatch_taper_plan`, compiled from its source as it
is, and a version that halves a pair the other way round is caught.

## Why it matters

Batch shape picks the kernels: one to eight tokens take the matrix-vector products, which round differently from the
kernels a prompt's micro-batches run (Miner Llama's own comment on `llama_ubatch_taper_floor`). To give the same
results as Miner Llama on the same prompt, the port must cut the prompt in the same places.

## The rule (`src/llama-batch.cpp`)

- A call that starts with nothing in flight (`head`) and that the caller waits for (`tail`), with `short_n` tokens or
  fewer, is laid out in pieces of `short_s` (the v5 preset: 600 and 64), the remainder last.
- Otherwise the head's first `head_n` tokens go in pieces of `head_s` (remainder first), the tail's last `tail_n` in
  pieces of `tail_s`, the body in pieces of `n_ubatch`; a call no rule touches keeps the plain split.
- No planned piece is below `min_s` (9): a short piece joins its neighbour, and a pair above `n_ubatch` is halved
  (`t - t/2`, then `t/2`).
- With `cuts=1` each segment between the call's in-call checkpoints is planned on its own.
- A plan equal to the plain split (`n_ubatch` at a time, the remainder last) is returned as no plan.

## Tests (`p106/tests/taper/check_taper.sh`, in the build image)

| Test | Result |
|---|---|
| 60,000 calls against `taper_oracle.cpp` (Miner Llama's two functions and the struct, copied from its source by the test's author and compiled): the v5 rules with `-ub 512` over 0 to 20,000 tokens and all head/tail cases; the `on` rules; random rules (each on or off, sizes 1 to 1,024, `min` 1 to 300, `cuts` 0 or 1) with `n_ubatch` 1 to 4,096 and up to 12 cuts | 425,610 words identical; 14,500 calls planned, 45,500 left to the plain split |
| negative control: the floor step's halves swapped | refused (first difference at word 791) |
| host ISA | 402 instructions, none outside the Kaby Lake Celeron's |
