# The n-gram table rows each token reads

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_ple.asm` computes, on the host, which 16 rows of Flash-Next's
28.8 GB n-gram table (the PLE at layer 1, [flash_next_graph.md](flash_next_graph.md) section 4) a token reads, exactly
as Miner Llama does: for 200,000 tokens its 3,399,382 rows are identical to Miner Llama's own function
(`llama_ngram_prefetch::token_rows`, compiled as it is), and a version that ignores the end-of-sequence cut is caught.

## The rule (Miner Llama `src/llama-ngram-prefetch.cpp`)

1. The context is the token and its `n_gram - 1` predecessors (Flash-Next: 3). A missing predecessor (before the
   sequence start) or an end-of-sequence token cuts it: that position and every older one read as end-of-sequence
   (`ple.eos_token_id`, 248044). The token itself never cuts.
2. For each n-gram length n = 2 .. n_gram: `mixed = ctx[0]·m[0] ^ ctx[1]·m[1] ^ ... ^ ctx[n-1]·m[n-1]` (64-bit
   products, wrapping; `m` = `ple.layer_multipliers`).
3. Each of that length's heads (`ple.heads_per_ngram`, 8) takes row `mixed mod vocab[h] + offset[h]`
   (`ple.head_vocab_sizes`, primes near 20,000,000; `ple.head_offsets`, about 20,000,003 apart).

So a token costs 16 64-bit divisions on the Celeron, and 16 rows of 160 values (IQ4_NL: 90 bytes a row) read from the
memory-mapped table on the SSD: 1,440 bytes, which Miner Llama asks the kernel to read ahead as soon as a token is
drafted (`LLAMA_DRAFT_PREFETCH=1`).

## Tests (`p106/tests/ple/check_ple.sh`, in the build image)

| Test | Result |
|---|---|
| 200,000 records against `ple_oracle.cpp` (Miner Llama's function body, compiled): half with Flash-Next's shape (n-gram 3, 8 heads an n-gram, its EOS, head sizes and offsets as its GGUF keys begin) and random 64-bit multipliers, half random shapes (n-gram 2 to 8, 1 to 8 heads, any 32-bit sizes and offsets); tokens across the vocabulary, with EOS and missing predecessors at every position | 3,399,382 rows identical |
| negative control: EOS and missing predecessors no longer cut the context | refused (first difference at row 8) |
| host ISA | 74 instructions, none outside the Kaby Lake Celeron's |

The GGUF's own multipliers, sizes and offsets are read from the file at load time (`gguf_p106.asm`); the rig logs show
only their first values.
