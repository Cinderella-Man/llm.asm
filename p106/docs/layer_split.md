# Which card each layer goes to

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_split.asm` places layers on cards exactly as Miner Llama
(llama.cpp) does for a given `-ts` / `--tensor-split`: in 20,002 cases its answer is byte-identical to llama.cpp's own
split code, and for the v5 preset's `-ts 6,6,6,6,5,6,5,6,3` it gives the layer counts the rig logs show:
6, 6, 6, 6, 5, 6, 5, 6 and 3 (Flash-Next's 48 layers, then the output layer, which goes to card 8).

## The rule (llama.cpp `src/llama-model.cpp`, `load_tensors`)

- The split values are summed into running split points, each divided by the sum (float32). If they are all zero,
  llama.cpp uses each card's free memory instead; with a sum of zero the points are (i + 1) / n_cards.
- With `i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0)` and `act_gpu_layers = min(n_gpu_layers, n_layer + 1)`, layer
  `il` (0 to `n_layer`, where `n_layer` itself is the output layer) stays on the host when it lies outside the
  offloaded range; otherwise it goes to the first card whose split point is greater than
  `float(il - i_gpu_start) / act_gpu_layers` (`std::upper_bound`).
- The input layer (token embeddings) stays on the host unless `LLAMA_INPUT_ON_GPU=1`; Miner Llama's `--mtp-device`
  moves the MTP layers of a draft context to one card. Both are the caller's choice, outside this function.

For the v5 preset (`-ngl 99`, 48 layers) every layer `il` goes to the first card whose running count of split
values exceeds `il`, so the split values are the layer counts themselves, the output layer counting on the last card.

## Tests (`p106/tests/split/check_split.sh`, in the build image)

| Test | Result |
|---|---|
| `split_oracle.cpp`, llama.cpp's split lines compiled as they are, against the NASM, 20,002 records: the two rig splits and 20,000 random ones (1 to 16 cards, 0 to 200 layers, `n_gpu_layers` from 0 past the layer count; split values integer, fractional, zero, all zero, or across 12 orders of magnitude) | 8,139,680 bytes identical |
| the rig logs (`load_tensors: layer N assigned to device CUDAk`), `-ts 6,6,6,6,5,6,5,6,3` and `-ts 6,5,5,6,5,5,6,5,6` | the same layer counts on every card |
| negative control: the first point greater than or equal to x (`lower_bound`) | refused (first difference at byte 24) |
| host ISA | 73 instructions, none outside the Kaby Lake Celeron's |
