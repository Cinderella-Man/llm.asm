# The MTP draft: drafting, verifying and the catch-up on the cards (LA40)

**Where it stands (2026-12-04):** the reference is recorded and read. Miner Llama v5 ran on rig 1 with the draft as its
preset runs it (three drafted tokens a step, probabilistic acceptance, the shortlisted head), seed 42, every launch's
parameter block, allocation and upload recorded, and each step's drafts and acceptances written by the server itself
(censuses r21a, r22a, r22b, r22c). Every pass of those runs is cut and named by `census_draft.py`, and the draft
model's file goes onto card 8 at Miner Llama's offsets with the port's loader, read back equal on rig 1. The draft and verify
lists as templates and rules, the step on the cards in `gp10x_chat --draft` and the run against these censuses are
left ("What is left").

The host part of a step (the draft's sampler, the verifier's rejection and their seeds) was done before:
[spec_draws.md](spec_draws.md).

## What Miner Llama does in a step (its source, `common/speculative.cpp` draft-mtp, `tools/server/server-context.cpp`)

The draft model is one more Flash-Next layer (block 48 of a 49-block file: the hyper-connection mixers, full attention
with its own QSA indexer, the MoE) with its own token embeddings (Q8_0), its own output head (Q6_K, 248,320 rows) and
the `nextn` tensors that join a token's embedding to the target's hidden state (four streams of 2,560 values) for the
token before it. It runs in a second context on card 8, on its own stream, with its own caches.

A step, for one sequence whose last token `id_last` is at position p0:
1. **Drafting passes (3):** pass i is one token at position p0 + i through the draft layer: `id_last` with the target's
   hidden row of the token before it (kept on the host as `pending_h`), then each drafted token with the hidden row
   the previous drafting pass made. Card 8 keeps the head's ten best tokens; the host samples them
   (`gp10x_draft_sample`, seed S ^ 0x85ebca6b) and the drafted token's n-gram rows are asked for at once
   (`LLAMA_DRAFT_PREFETCH`). The head reads a shortlist of the vocabulary (`LLAMA_DRAFT_SHORTLIST=32768,8192,2`: the
   32,768 lowest ids, the special ones, and the context's tokens as they come, up to 8,192 more); after a target token
   outside the list the next two steps draft with the full head. The last drafting pass copies no hidden row to the host
   (`LLAMA_MTP_SKIP_LAST_ROW`).
2. **The verify pass:** the target over `id_last` and the three drafts, 4 tokens at p0 to p0 + 3, over the nine cards.
   Card 8 samples all four rows (`-bs`: one uniform number a row, keyed by its position) and keeps every row's
   candidates; the host's rejection walk accepts n_acc of the drafts and adds the card's token at the first rejected row
   (or after the last draft) ([spec_draws.md](spec_draws.md)). Every row's hidden state stays on card 8 for the draft
   (`dev_rows`).
3. **The catch-up:** the draft layer over the verify pass's 4 tokens at p0 to p0 + 3, each paired with the target's
   hidden row of the token before it (the first with `pending_h`), writing only the draft layer's caches
   (`LLAMA_MTP_KV_ONLY`). Then `pending_h` becomes the target's row at n_acc (the last accepted token's).
4. **The rollback:** the next step starts at p0 + n_acc + 1. The target's cache cells past it and the draft's are
   overwritten by the next passes (the server's `seq_rm`). The recurrent states cannot be overwritten that way: with the
   draft the context keeps `n_rs_seq` = 3 more copies of every Gated DeltaNet layer's recurrent and convolution state,
   and every target pass writes the state after each of its last 4 tokens into slots 3, 2, 1, 0 (`gated_delta_net_cuda`,
   `gdn_conv_f32` and, on card 0, the per-layer embedding's convolution through `k_set_rows`). A rollback of k tokens
   makes the next pass read slot k: its state-slot input (4 bytes on every card) is k, the number of tokens the
   previous step rejected (census r22a: 2 after a step that kept 1 of 3 drafts, 0 after one that kept all).

**The prompt with the draft:** the server feeds the prompt to the target in calls of `-b` tokens, and a call's last 4
tokens must stay in one micro-batch so that their states land in the four slots (`split_equal`'s `n_keep_tail` =
`n_rs_seq` + 1); it asserts micro-batches of more than 4 tokens (`-ub` 5 or more). The draft catches up on each call
(the hidden rows of the call's tokens, in micro-batches of `--spec-draft-n-ubatch`), while the target's next call starts
(`LLAMA_MTP_CATCHUP_OVERLAP`).

## The reference censuses (rig 1, 2026-12-04)

Miner Llama's server with the release preset (`release/flash-next-v5/settings.env` with the draft), the census build
`c38235f98`, CUDA graphs off and the launch logger (every parameter block, allocation and upload), seed 42, no context
checkpoints and no taper, and `LLAMA_SPEC_DUMP` with the target's top-k and the n-gram look-up off (so nothing more is
read from the cards): one JSON line a verify step with the position, the last token, the three drafts, the accepted
tokens and the draft's ten candidates and their probabilities at each drafted position.

**The prompt's cut.** No prompt longer than 8 tokens can be read in passes of 4 tokens or fewer with the draft on in
one call, but the keep-tail rule applies per call: with calls of 8 tokens (`-b 8`) and `-ub 5`, each call is cut 4 + 4
(a last call of 1 to 4 tokens is one pass, of 6 or 7 tokens 2 + 4 or 3 + 4; 5 tokens would be one 5-token pass), and
with `--spec-draft-n-ubatch 4` the draft reads each call in 4-token passes, the same shape as its catch-up after a
verify pass. So every pass of these runs is a shape the port already makes for the target (4 tokens, or the tail) or a
4-token draft pass. (The preset's own `-ub 256` with the taper reads prompts in passes of 64 tokens and more: other
kernels for the target, and the draft's catch-up in passes of hundreds of tokens with `mul_mat_q`; census r21a shows
the first step of that, see "5-token passes" below.)

| run | cut | prompt | generated | steps | drafted, accepted | ms a token (logger on, graphs off) |
|---|---|---|---|---|---|---|
| r21a | `-ub 5` | r15's message, 64 = 5·12 + 4 tokens: twelve 5-token passes and a 4-token pass | 52 (end of turn) | 17 | 51, 34 (0.667) | 48.71 |
| r22a | `-b 8 -ub 5 --spec-draft-n-ubatch 4` | the same 64 tokens, 8 calls of 4 + 4 | 60 (end of turn) | 20 | 60, 39 (0.650) | 40.38 |
| r22b | the same | r18a's coding request, 999 tokens: 124 calls of 4 + 4, then 3 + 4 | 320 (the limit), to position 1,318 | 104, then one 1-token pass | 312, 214 (0.686) | 43.04 |
| r22c | the same | r18b's message, 65 tokens: 8 calls of 4 + 4, then 1 | 49 (end of turn) | 13 | 39, 35 (0.897) | 34.40 |

Each run's message, prompt ids, reply ids and steps (position, last token, drafts, accepted tokens, the draft's ten
candidates and their probabilities at each drafted position): [tables/census_draft_r22.json](tables/census_draft_r22.json),
from the server's own step lines and `reply.json`. r22b's 320th token came from a pass without drafts, which writes no
step line; it is the reply text's 320th token (`tok_oracle`), whose first 319 are the drawn ones. The replies differ
from the runs without the draft (other draws: the verifier's and the draft's) and r21a's from r22a's from its fourth
step on (5-token prompt passes sum in another order).

## The passes (`p106/tools/launch_census/census_draft.py`)

On card 8 the draft's launches are on a stream of their own (the target's carries the hop's receive, the keep-alive's
only its kernel). A draft pass starts with the gather of its token rows (`k_get_rows`, grid n,5,1:
`LLAMA_MTP_EMBD_FIRST`). Census r22a, 106,494 launches:

| who | kind | tokens | passes | launches a pass (card: count) |
|---|---|---|---|---|
| target | warm-up | 2 | 1 | 0:359 1:337 2:319 3:341 4:276 5:321 6:293 7:321 8:182 |
| target | the prompt's first pass | 4 | 1 | 0:353 1:331 2:313 3:335 4:271 5:315 6:288 7:315 8:126 |
| target | a prompt pass | 4 | 14 | 0:342 1:323 2:303 3:327 4:263 5:305 6:282 7:305 8:124 |
| target | the prompt's last pass | 4 | 1 | the same, 8:171 (the output head and one row sampled) |
| target | verify | 4 | 20 | the same, 8:240 (the output head and four rows sampled) |
| draft | warm-up | 2 | 1 | 8:112 |
| draft | catch-up | 4 | 36 (16 over the prompt's calls, 20 after verify passes) | 8:43 |
| draft | drafting pass, shortlisted head | 1 | 48 | 8:116 |
| draft | drafting pass, full head | 1 | 12 | 8:112 |

- **The target's lists with the draft and without** (r22a's middle prompt pass against r18b's, kernel, grid, block,
  shared memory of every launch): cards 1 to 7 identical; card 0 stores the per-layer embedding's convolution state in
  four slots (`arange_f32`, `scale_f32`, `cpy_scalar_contiguous`, `k_set_rows` in place of one `cpy_scalar`); card 8
  runs the last layer for every row (without the draft only the output row is carried through it) and writes the
  rows' hidden states for the draft (`k_set_rows`), 124 launches against 101. **On cards 0 to 7 a verify pass's list is
  a middle prompt pass's**, byte for byte apart from the hop's number; card 8 adds the head and the four rows' sampling.
- **What moves inside a kind** (every pass of a kind on a card has one list signature; the parameter fields that
  differ between them): in prompt passes the four rotating input copies (the state ids, positions, cache rows, pool
  ranges, the n-gram rows' and embeddings' places) and the hop's slot and number, as without the draft; in verify
  passes only the hop's number and the router's padding bytes (a reply pass reuses its graph and its input copy); in
  the draft's passes only the router's padding. Positions, tokens, the state slot and the pool tables come in as
  uploads (card 8: the state slot, the pool tables' update, positions, cache rows, pool ranges, the rows to sample and
  their four uniform numbers, the hidden rows' places; the draft: its token, its pool tables' update, the hidden row,
  its positions, cache rows and pool ranges).
- **The drafting passes' signatures** differ only in the shortlisted head's grid (`mul_mat_vec_q_pascal` 1,37 /
  1,38 / 1,40 in r22a): the shortlist grows as the context's tokens join it, so the grid is a rule of its length.
- **Over r22b's context (positions 0 to 1,318)** a card's 4-token prompt pass takes 7 lists, its verify pass 3 and the
  drafting pass 9, and **every change of list falls where LA85's quantities step** (the pool rows R, the cache view V:
  29 at an R step, 29 at a V step, 18 at both, over every card and kind of r22a and r22b), but the drafting passes'
  head grid as the shortlist grows (2 changes in r22a, 4 in r22b, between steps). Inside a list nothing else moves in
  verify and draft passes; in prompt passes the rotating input copies and the hop's slot move as without the draft,
  and on card 8 the hidden rows' store alternates between the two halves of its buffer from one call to the next
  (`LLAMA_MTP_HROW_LAZY`: a call's catch-up reads one half while the next call writes the other). r22b's reply ends
  with one 1-token target pass: at the reply's limit the server drafts nothing whose token it would cut
  (`LLAMA_MTP_DRAFT_CAP`), so the 320th token comes from a pass without drafts.

**Memory with the draft** (r22a's device allocations at the prompt's first pass against r18b's, MiB): every card keeps
four slots of its recurrent states (card 0 63.8 against 15.9, cards 1 and 3 49.9 against 12.5) and a compute buffer
0.2 MiB larger; card 8 holds 16 buffers, 5,313.0 MiB against 2,324.5: the draft's weights (2,562.0, one allocation laid
out as `census_tensors.draft_layout`), its K/V cache (257.0), compute buffer (91.1), indexer cache (65.0) and smaller
ones, beside the target's.

## 5-token passes (census r21a, `-ub 5`), and LA77

With `-ub 5` and a prompt of 5k + 4 tokens the server reads k 5-token passes and one of 4. **A 5-token pass sends no
BF16 product to cuBLAS:** every card runs as many `mul_mat_vec_bf16_pascal` launches as in a 4-token pass and no
conversion. What changes is the quantized products' kernels, all Miner Llama's own and in the census: the IQ4_XS and
Q4_K products leave `mul_mat_vec_q_pascal_dmt` (2-4 tokens), Q5_K leaves `mul_mat_vec_q5_K_pascal_mt`, the multi-column
and some GLU products go to `mul_mat_kcol` (with `quantize_records`) and the generic `mul_mat_vec_q` (card 0: 25
`mul_mat_kcol` against 5, 2 `mul_mat_vec_q` against 0, no `_dmt` against 12); plus the router's cuBLAS order for 5-63
tokens, which LA75 has. So a 5-token pass needs new templates, not LA77; LA77's cuBLAS products start at larger passes.
The draft's catch-up over r21a's 64-token prompt is one pass of 43 launches with `mul_mat_q` (Q8_0) in place of the
vector products.

## The draft model on card 8 (`gp10x_load.asm`, `LD_DRAFT`)

`gp10x_load_model` with `LD_DRAFT` = k + 1 places an MTP draft file's every tensor on card k in one allocation laid out
as Miner Llama's draft buffer (`census_tensors.draft_layout`; census r22a: 2,554 pointers into it, every one at a
tensor's first byte, all 34 tensors read): the draft's
token embeddings first, then its output head, then block 48 in the layer's order with its six `nextn` tensors last, at
128-byte steps with ggml-cuda's padding after quantized rows that are not a multiple of 512 values (the IQ4_NL and Q8_0
tensors with 640-value rows). Its base goes to `g_ld_draft_base`; the target's bases (`g_ld_base`) are left as they
are, so the chat program can load both.

| check (`p106/tests/load/check_load.sh`, in `check_all.sh` as `loader`) | result |
|---|---|
| a draft-like file (the real draft's 34 names in its file order, smaller, 3.7 MB) on nine fake cards, `gp10x_load_test -d` | every tensor on card 8 at `draft_layout`'s offset, every byte read back, 5 paddings each zeroed by a copy of its size, the target's bases kept |
| negative controls: token embeddings after the head; the draft on card 7; the draft's base written over the target's | each refused |
| the target's model as before (197 tensors, 6 controls) | as before |
| on rig 1 (2026-12-04, `gp10x_load_test -d`): the real draft file (2,697,439,648 bytes, 34 tensors) | every tensor on card 8 at `draft_layout`'s offset (34 of 34), every byte read back equal (2,686,492,672), the target's bases kept; upload 38,478 ms while another job read the same disk |

## What is left

1. **The draft and verify lists as templates and rules** (LA85's `list_rules.py` for these runs): cut card 8's passes by
   stream (the draft's apart from the target's), give card 8 two weight regions (the draft's 2,562 MiB buffer is
   larger than the target's 1,907.9: the tool takes a card's largest allocation as its weights), number the regions
   from a draft run's allocations, and add the kinds: the target's warm-up, first, middle and last prompt passes and
   the verify pass with the draft's buffers, the draft's warm-up, catch-up (4 tokens and the prompt tail's 1 to 3) and
   drafting passes with each head (the shortlisted head's grid a rule of the list's length); check every pass of
   r22a/b/c made byte for byte.
2. **The step on the cards** (`gp10x_chat --draft`): both files loaded, the start state with the draft's buffers, the
   prompt cut as r22's (calls of 8, 4 + 4; the draft's catch-up after each call), then per step three drafting passes
   (the host's sampler between them), the verify pass, the rejection walk, the catch-up, `pending_h` from the accepted
   row, the next step's state-slot input = the rejected count and its first position p0 + n_acc + 1; the shortlist's
   growth and the full-head rule (two drafts after a target token outside it) on the host.
3. **On rig 1:** r22a/b/c's messages with `--draft`, each step's drafts, acceptances and the reply token for token as
   `tables/census_draft_r22.json`, and the time a token against r22's.
