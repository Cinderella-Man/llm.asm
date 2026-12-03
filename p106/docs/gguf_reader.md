# Reading the Swift Flash-Next GGUF (three shards)

**Result (2026-12-03):** `00-engine/kernels/sm61/gguf_p106.asm` opens a GGUF model split over several files as
Miner Llama does (the Swift file: `...-00001-of-00003.gguf` and two more), maps every shard read-only, keeps the first
shard's metadata, and lists every tensor with its shard, its offset in that file and its byte size. Sizes come from
the fork's own type table (`ggml_types.inc`, generated from Miner Llama's gguf-py by `p106/tools/gen_ggml_types.py`),
which includes its Q2_0 (type 42: 64 values in 18 bytes). On models written by Miner Llama's gguf-py, its answer is
identical to gguf-py's reader, line for line; a missing shard and a shard with the wrong `split.no` are refused.

## What it reads

- **Shards:** from the first shard's `split.count`; the others' names by replacing the five digits of `-00001-of-`;
  each shard's own `split.no` and `split.count` must agree (else -6).
- **Metadata:** every key of the first shard with its value type and a pointer to the value (strings, scalars,
  arrays of scalars or strings), e.g. `qwen4exp.block_count`, `qwen4exp.attention.recurrent_layers` (48 booleans),
  `qwen4exp.ple.layer_multipliers` (u64), `tokenizer.ggml.tokens`.
- **Tensors:** name, dimensions (1 to 4), type, shard; the data offset is made absolute in its file (the data section
  starts at `general.alignment`, 32 by default); bytes = ne0 / block × block bytes × ne1 × ne2 × ne3, a row being whole
  blocks; every tensor must end inside its file.
- Errors as negative returns: open or map, not GGUF v3, truncated, unknown type or shape, too many, split mismatch.

The logs of Miner Llama's own runs give the Swift file's 75 metadata keys, its 1,224 tensors and their type counts
(202 Q2_0, 387 BF16, 388 F32, 91 Q3_K, 56 IQ4_XS, 38 Q4_K, 16 Q4_0, 16 Q5_K, 12 Q6_K, 8 IQ4_NL, 7 Q5_0, 2 Q8_0, 1 F16),
not each tensor's type; the test models use the same keys, names and types.

## Tests (`p106/tests/gguf/check_gguf.sh`, in the build image, with Miner Llama's gguf-py)

| Model (written by gguf-py) | Result |
|---|---|
| A: three shards from gguf-py's splitting writer; Flash-Next's metadata keys and value types (strings, u32, i32, f32, bool, i32, u64 and string arrays, the split keys); 54 tensors with Flash-Next's names in 11 types (Q2_0, BF16, F32, F16, Q4_0, Q8_0, Q3_K, Q4_K, Q6_K, IQ4_NL, IQ4_XS), 1 to 4 dimensions | 54 tensors and 25 metadata entries identical to gguf-py's reader |
| B: one file, `general.alignment` 64, every scalar value type (u8 to f64, bool, string), one tensor in each of the Swift file's 13 types | 13 tensors and 14 metadata entries identical |
| negative control: shard 2 missing | refused (exit 1: open) |
| negative control: shard 3's `split.no` changed to 1 | refused (exit 6: split mismatch) |
| `ggml_types.inc` regenerated from gguf-py | current |
| host ISA | 534 instructions, none outside the Kaby Lake Celeron's |

What did not work at first: arrays of 64-bit values were refused as if nested (only model A has them); the
three-shard test caught it.

## Next (LA31)

The tensor-to-card table (layer `il` of each `blk.il.*` tensor through [layer_split.md](layer_split.md), the token
embeddings and the n-gram table on the host, the output on the last card), and the upload: each tensor's bytes from the
mapping through a small pinned buffer to its card, then the same against the real Swift files on the rig (LA31r).
