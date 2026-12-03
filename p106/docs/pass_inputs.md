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

## The k-pool update and the small inputs, decoded (census r9 and r10)

`pass_bookkeeping.py` computes every small input of a pass for one sequence fed in order and checks it against a census
run's uploads. **Every input of every pass is byte for byte Miner Llama's:** r9 (the 62-token prompt as passes of 42,
16 and 4 tokens, then 8 verify passes; cards 0 to 7, 12 passes each) and r10 (the 64-token prompt in 4-token passes
without the draft, then 1-token passes; cards 0, 4 and 8, 42 passes each). With `pass_inputs.py` the embeddings and
n-gram rows match too (r9: all three prompt passes; r10: all 16).

Per pass of n tokens at positions s to s+n-1 (cells are positions: one sequence, written in order; a verify pass's
rejected drafts are overwritten by the next pass, which starts at the first rejected position):
- **positions** (I32, 4n): the n positions for M-RoPE's 3 sections, then n zeros;
- **cache rows** (I64, n), twice: the positions;
- **pool ranges** (I32, [2, n]): (0, (p+1) // 4) for the token at p (a pool of 4 cells is complete with its last);
- **the state slot** (I32) twice: 0;
- **`kpool_upd`** (F32), the pool tables' update (`kpool_dev_build`, `set_input_kpool_upd`, `set_input_small`):
  - the tables have `kpool_pad(n_pool) = max(64, pad(n_pool + 1, 64))` rows, n_pool = (s+n) // 4 complete pools;
    row i of a complete pool holds its last cell (4i+3) and its 4 cells; the padded rows hold the pass's first cell s
    and the sentinel n_kv (the used cells padded to 256) 4 times;
  - only the rows that changed since the last update are sent (every row the first time: the server's warm-up);
    their number is padded to `pad(64 + n/4 + 2 + 8, 64)` (128 here) with rows numbered from 32,832 (the tables'
    capacity, `kpool_pad(32,768)`), cell 0 and members 0;
  - laid out as: the rows' numbers, their cells, their 4 members each; then `k_idxs` (the n cells), `tail_idxs`
    (per token the cells of its incomplete pool, newest first, (p+1) % 4 of them, the rest the sentinel),
    `new_pool_idxs` (4 cells per pool completed in this pass, then padded entries: the lowest cells that are no pool's
    last cell, 4 times each), `new_pool_rep` (their last cells, or the padded cell), `new_pool_pos` (4 sections of
    the pool's first position, zeros for the padded entries); the new pools' list has max(new, 1, n/4 + 1) entries.

## How Miner Llama cuts a prompt into passes

- Its server cuts a prompt for its context checkpoints (`--ctx-checkpoints`): at the start of the last user message,
  4 + n_ubatch tokens before the end and 4 before the end (r9: 42 + 16 + 4 tokens; r10 with -ub 4: 2-token passes
  at 40 and 54).
- With the MTP draft it also keeps a call's last 4 tokens in one micro-batch (`n_keep_tail`, the draft's rollback),
  so its micro-batches must be over 4 tokens.
- For a reference of 4-token prompt passes: no draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0` and a prompt of
  a multiple of 4 tokens (`run_census.sh` with NO_DRAFT, EXTRA_ARGS and ALIGN=4; census r10, r11). Then every prompt
  pass is a 4-token pass. The first runs 11 launches more on card 0 (first-time work), the last runs card 8's output
  head and sampler, and the middle ones differ only in which of the server's rotating input copies their launches
  read.

## What the port needs, and what is open

- **Done at the desk:** the embeddings, the n-gram rows and every small input, for one sequence fed in order.
- **Next:** these in assembly; the sampler's random number (Miner Llama's seeded generator); the draft count's role.
