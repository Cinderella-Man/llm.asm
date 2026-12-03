# What the host gives the cards before a pass (LA54, toward M3)

The parameter blocks of a pass do not change from one verify pass to the next (2,626 of 2,690 byte-identical; the rest
are padding and the hop's counter, [census.md](census.md)). So everything that makes a pass compute this token at
this position is in a few host uploads before it. To run Flash-Next from a prompt, the port's host code has to produce
them. This page names each one, from census run r8's snapshot of the first 4-token verify pass (positions 58 to 61;
the prompt was 58 tokens) and Miner Llama's source (`src/models/qwen4exp.cpp`, `src/llama-ngram-prefetch.cpp`).

## The uploads of a 4-token verify pass

Every card gets the same small set, from the same host buffers. Card 0 also gets the two input rows, and card 8 the
sampler's values. The readers are the launches whose parameter blocks hold the upload's address (r8's card 0).

| Bytes | Card(s) | Read by | What it is | r8's values |
|---|---|---|---|---|
| 40,960 | 0 | the pass's first launch, the broadcast into the hyper-connection streams | the 4 tokens' embeddings: rows of `token_embd` (Q3_K, 2,560 × 248,320), dequantized to F32 on the host | |
| 40,960 | 0 | the per-layer embedding's key product (`mul_mat_kcol` after `quantize_records`) and value product (BF16) | the n-gram table's rows for the 4 tokens: 16 rows of `per_layer_token_embd` (IQ4_NL, 160 × 320,001,536, on the SSD) a token, dequantized to F32 on the host (below) | |
| 4 + 4 | all | the Gated DeltaNet's convolution and recurrence, a row gather | the recurrent-state slot of the sequence | 0, 0 |
| 64 | all | both ropes (`rope_multi`) | the M-RoPE positions: the 4 positions for each of 3 sections, then zeros | 58 59 60 61, three times |
| 32 | all | the rope that writes the K cache (`rope_multi<…, half>` with row indices) | the cache rows of the 4 tokens (I64) | 58 59 60 61 |
| 32 | all | `k_set_rows<float, int64, half>` | the same rows for the other cache (I64) | 58 59 60 61 |
| 32 | all | `range_mask_kernel` | the sparse attention's pool mask as ranges: per token the [start, end) of the key pools it sees (`kpool_pool_mask`, I32 [2, n_tokens]) | (0,14) (0,15) (0,15) (0,15) |
| 3,208 | all | the QSA layers' table updates and small casts | `kpool_upd`: the sparse attention's key-pool tables update, whole numbers as F32: the changed rows' cells and member indices, then `k_idxs`, `tail_idxs`, `new_pool_idxs`, `new_pool_rep`, `new_pool_pos` (`set_input_small`) | 14.0, 15.0, … 59.0, … |
| 4 + 4 + 32 | 8 | the sampler | the draft count, the sampler's uniform random number, the rows to sample (I64) | 3; 0.796543; 58 59 60 61 |

The draw checks out against card 8's result: the two candidates left by top-p had probabilities 0.692 ("We") and
0.308 ("The"), and 0.797 falls in the second, so "The" ([layer_replay.md](layer_replay.md)).

The pools are 4 cache cells each (`indexer_kpool`). Pool 14 (cells 56 to 59) is complete only once cell 59 exists, so
token 58 sees pools 0 to 13 and tokens 59 to 61 see 0 to 14.

## The n-gram rows (host side)

`llm_graph_input_qwen4exp_ple::set_input` and `llama_ngram_prefetch::token_rows`, per token:
1. Take the token and its 2 predecessors from the cache's cells. An EOS, or a missing predecessor, cuts the window, and
   everything before the cut reads as EOS.
2. For n = 2 and 3: `mixed = Σ ctx[j] · multiplier[j]`, combined with XOR, j < n (64-bit).
3. For each of the n-gram's 8 heads h: `row = mixed % head_vocab[h] + head_offset[h]`.

That gives 16 rows (I32). ggml's CPU backend gathers them from the memory-mapped table and dequantizes them (IQ4_NL,
160 values each): 16 × 160 = 2,560 floats a token. The multipliers, head vocabulary sizes, offsets and the EOS id are
GGUF metadata (`LLM_KV_PLE_*`).

## What the port needs, and what is open

- **To produce these for one sequence fed in order** (the prompt, then one token or four at a time, nothing
  rejected):
  - the token embedding (Q3_K row dequantization);
  - the n-gram rows (the hash, IQ4_NL rows from the table on the SSD);
  - positions, cache rows and the state slot;
  - the pool ranges;
  - the k-pool update: which pools completed, their members and rows, the rope position of each new pool's first
    cell.
- **Open:**
  - the exact layout `kpool_upd` takes for a pass (sizes padded "to a stable bound");
  - the draft count's role;
  - the sampler's random number source (Miner Llama's seeded generator, to draw the same tokens).

Census run r9 (seed 42) saves the bytes of every upload of a whole request and the prompt's token ids
(`launch_log.c` with `UPLOAD_DIR`; `run_census.sh` asks the server's `/apply-template` and `/tokenize`). That gives the
port's generator its byte-for-byte check.
