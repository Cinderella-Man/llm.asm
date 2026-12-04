# Launch lists for any pass: templates and rules (LA85, LA95)

**Result (2026-12-04, LA95):** the port makes each card's launch list for any pass shape and first position up to
**position 16,382 for passes of 2 to 4 tokens and 16,638 for 1-token passes** (s + n ≤ 16,383 and ≤ 16,639) from 135
templates (fifteen kinds of list on nine cards) and 12,547 rules, in one module, `00-engine/kernels/sm61/gp10x_lists.asm`
with its generated include `p106/lists/gp10x_lists_tpl.inc.gz`. **Every pass of censuses r15, r18a, r18b, r18c, r19,
r20a, r20b, r20c and r20d, 10,016 passes and 90,144 card-passes, is made by the module as Miner Llama ran it:** every
launch's kernel, grid, block, shared memory and parameter block (each pointer as a buffer and an offset in it), every
copy, 2-D copy and fill on the card, the hop's receive and send launches, the places of the pass's inputs and the
copies of its results to the host (`p106/tests/lists/check_lists.sh`, in `check_all.sh` as `lists`). The bytes that
differ from run to run in Miner Llama's own blocks (28 padding slots in 27 kernels, stack bytes no member covers) are
compared as zeros, and no instruction of those kernels reads them (their machine code, checked). Past position 2,047
the engine picks other kernels where R and V cross its own bounds (the sparse attention, CUB's argsort, the radix
top-k), so a pass's kind is its shape and those choices ("Past position 2,047"). LA85's module (2026-12-04, 10:15-12:15)
reached position 2,047 with eight kinds; before it the port had only census r15's lists, of positions 0 to 88.

## What changes from pass to pass

The census of every pass shape ([census.md](census.md), "Every pass shape and a long context") found that a card's list
changes with the position only where two quantities step, and inside a list only in the input copies, the hop's number
and padding. With s the pass's first position and n its tokens, the rules use:

| Quantity | Value | Steps |
|---|---|---|
| R, the pool tables' rows | max(64, ⌈(⌊(s+n)/4⌋+1)/64⌉·64) | on the pass whose last token is at 256k−1 |
| V, the cache view | max(256, ⌈(s+n)/256⌉·256) | on the pass after |
| the power of two ≥ R; ⌈R/256⌉; min(R, 512) | | with R |
| the sparse kernel's splits min(⌊(4·min(R, 512)+3)/64⌋, ⌈20/n⌉) (`fasp_pick_splits`: 1 token min(R/16, 20)) | | with R, by n |
| the radix top-k's `blocks_per_row` min(⌈R/1,024⌉, 64) and `block_cols` ⌈R/(256·blocks_per_row)⌉·256 | | with R |
| k, the server's pass number (its two warm-up passes are 0 and 1) | | every pass |
| the input copy (0 to 3) | the next one on every graph the server builds | below |

Every moving field is (X · a >> b) + c for one quantity X, with whole numbers a, b, c that the generator finds and
checks against every pass of the kind ([tables/list_rules.tsv.gz](tables/list_rules.tsv.gz): card, kind, entry, field,
quantity, a, b, c). Card 0's, for example:

| Launch | Field | Rule (n tokens) |
|---|---|---|
| `lightning_indexer_kernel_vec` | grid x, `n_kv`, `nb1`, `nb2`/`nb3`, `nbm1`, `nbm2`/`nbm3` | R/64, R, 4R, 4nR, 2R, 2nR |
| `range_mask_kernel` | grid x, `n`, `nb1` | ⌈R/256⌉, R, 2R |
| `k_argsort_f32_i32` | block, shared memory, `ncols`, `ncols_pad` | P2(R), 4·P2(R), R, P2(R) |
| the top-k's 2-D copy | width, both pitches, bytes | 4R, 4R, 4nR |
| `top_k_mask_kernel` | `n_top`, `n_pick`, `sk1`, `ss1`; `sk2-3`, `ss2-3`; `n_kv`, `sm1-3`, `sd1`; `sd2-3` | R; nR; V; nV |
| `fill_kernel` (the half fill) | grid x, `k` | V/256, V |
| `flash_attn_tile` (3 and 4 tokens) | `ne11`, `nb31`, `nb32`/`nb33` | V, 2V, 2nV |
| `flash_attn_mask_to_sparse_indices` (1 and 2 tokens) | `ne30`, `s31`, `s33`, `n_kv_max`, the counts' pointer | V, V, nV, 4R+3, pool + 16nR + 12n |
| `flash_attn_ext_sparse_pascal` (1 and 2 tokens) | grid x (its splits), `a.m_nb1`, `a.m_nb3`, `a.n_kv_max`, `a.part` | min(R/16, 20), V, nV, 4R+3, pool + 16nR + 128 |
| `k_hop_mb_send`, `k_hop_mb_recv` | `a.seq0` | 8k + 1 |

So passes of 2 tokens (the warm-up's and a 2-token last prompt pass) attend with the sparse decode kernels like the
1-token passes, and passes of 3 and 4 tokens with `flash_attn_tile`: the preset's take rule
(`GGML_CUDA_FATTN_SPARSE_PASCAL` mode 1, `_MIN_RATIO` 0.45: a call of n tokens goes to the sparse kernel when V ≥ 0.45 ·
n · (4R+3)) holds for 1 token, for 2 tokens but at a 256-cell step (below), and never for 3 or 4 tokens while R ≤ 512.

**The input copies.** Miner Llama's server keeps four copies of a pass's inputs (the embedding and n-gram rows,
positions, cache rows, pool ranges, the pool tables' update, the recurrent states' ids, the sampler's draw) and of the
hop's slot, each input's four copies side by side in the compute buffer ([p106/lists/copies.tsv](../lists/copies.tsv):
card, buffer, first copy's offset, stride). It moves to the next copy on every graph it builds: for each warm-up and
prompt pass, and for a reply pass whose tokens, pool rows or cache view differ from the pass before; a reply pass with
the same list reuses the graph and its copy. So the reply keeps one copy (census r15: copy 1 for all 23 passes) until a
step: in r18a copy 3 at the reply's first pass, 0 at position 1,023, 1 at 1,024, 2 at 1,279 and 3 from 1,280. The rule
(warm-up passes take copies 3 and 0, the prompt's first pass 1) gives every pass of the four censuses its copy. Every
pointer into an input copy, every input's place and the hop's slot are moved by the copy's stride.

## The templates

Eight kinds a card, each a recorded pass with its rules:

| Kind | Pass | Taken from | Rules from |
|---|---|---|---|
| 0, 1 | the server's two warm-up passes (2 tokens at 0) | each census's passes 0 and 1 | M and D, checked at position 0 |
| 2 (F) | the prompt's first 4-token pass (the recurrent states filled: 11 more fills on card 0) | pass 2 | M and D |
| 3 (M) | a middle 4-token pass | 801 passes, positions 4 to 2,040 | fitted |
| 4 (L4) | the prompt's last 4-token pass (card 8 adds the output head and the sampler) | census r15 | M and D |
| 5 (L3), 6 (L2) | the prompt's last pass of 3 or 2 tokens | censuses r18a, r18c | M and D, each fitted to the recorded pass |
| 7 (D) | any 1-token pass: the reply's, or a 1-token last prompt pass | 464 passes, positions 62 to 1,317 | fitted |

The kinds recorded at one position take the rules of the matching launches (kernels lined up by name) of the 4-token
and 1-token kinds, with the factor for the tokens (1 or n/n') that gives the recorded pass: the 3-token pass's indexer
stride `nb2` is 12R, its top-k 2-D copy 12R bytes. M takes from D the rules of the fields that do not move in its own
range (the range mask's grid, 1 up to R = 256, 2 above).

Each template is in the reply test's record layout ([reply.md](reply.md), `layer_list.py`'s 64-byte entries, blobs and
pointers; the buffers numbered as census r15's snapshot numbers them, with r15's addresses for matching), then the hop
launches and the patch table. The 4-token templates hold the port's router (`router_sgemm_tn` in cuBLAS's order for 4
tokens, [router_order.md](router_order.md)) before each MoE top-k, where Miner Llama calls cuBLAS: 47 a kind, 141 in
all. **The templates of kinds F, M, L4 and D equal, entry for entry, the records `layer_list.py --cublas-router` makes
of census r15's snapshot windows 1 to 4**, the lists the reply test ran on the rig (`lists_vs_layer_list.py`, 0 entries
differ in 36 lists).

## Past position 2,047 (LA95)

Censuses r19 (LA88: a 4,211-token prompt) and r20a-d (LA89: prompts of 2,038, 2,611, 2,343 and 16,346 tokens, r20a
with a 2,096-token reply) recorded the lists past 512 pool rows ([census.md](census.md), "Past a cache view of 3,840
cells" and "The steps r19 did not reach"). Two things change there. **Fields that stop growing:** the indexer keeps
512 pools of 4 cells, so with RC = min(R, 512) the top-k's `n_top`, `sk1-3`, its 2-D copy (width, destination pitch,
bytes: 4RC, 4RC, 4nRC; the source pitch stays 4R), both sparse kernels' `n_kv_max` (4RC + 3) and the counts and
partials pointers (pool + 16nRC + 12n, pool + 16nRC + 128) are rules of RC, while `n_pick`, `ss1-3`, the indexer and
the range mask go on with R. **Kernels that change**, each where the engine's own rule puts it (Miner Llama's source,
`fasp_rule_takes` and `top_k_pick`, and every recorded pass agree):

- the attention: sparse (`flash_attn_mask_to_sparse_indices` + `flash_attn_ext_sparse_pascal`) unless 20V < 9n(4RC +
  3) (mode 1, ratio 0.45; exact in integers), else `flash_attn_tile` + `flash_attn_combine_results`. 1-token passes are
  always sparse; 2-token passes sparse except at a 256-cell step below position 2,048; 3-token from a view of 2,816;
  4-token from 3,840;
- the pools' top-k: the bitonic `k_argsort_f32_i32` + 2-D copy while R ≤ 512, or for 2 to 10 rows while R ≤ 1,024;
  past that the radix top-k for 2+ rows (`top_k_radix_init`, four rounds of `top_k_radix_histogram` and
  `top_k_radix_select`, `top_k_radix_gather`: grids n·`blocks_per_row`), and for 1 row CUB's argsort while R ≤ 4,096
  (`init_indices` grid ⌈R/256⌉, `init_offsets`, a 4R-byte copy, `DeviceRadixSortSingleTileKernel`: its pool
  pointers 4R, 8R, 12R past the top-k's buffer, `num_items` R), the radix top-k beyond (1-row: grids `blocks_per_row`).

So a kind is (shape, attention, top-k); fifteen are recorded, numbered after LA85's eight:

| Kind | Shape | Attention, top-k | Recorded (census: first positions) | Made for |
|---|---|---|---|---|
| 3 M | a middle 4-token pass | dense, bitonic | r15, r18a-c, r19, r20a-d: 3,824 passes, 4 to 3,580 | s + n ≤ 3,584 |
| 8 MS | the same | sparse, bitonic | r19, r20d: 254 passes, 3,584 to 4,088 | 3,585 to 4,095 |
| 9 MX | the same | sparse, radix | r19, r20d: 3,092 passes, 4,092 to 16,340 | 4,096 to 16,383 |
| 4 L4 | the prompt's last 4-token pass | dense, bitonic | r15: 60 | s + n ≤ 3,584 |
| 5 L3 | the prompt's last 3-token pass | dense, bitonic | r18a: 996; r20c: 2,340 | s + n ≤ 2,560 |
| 10 L3S | the same | sparse, bitonic | r20b: 2,608 | 2,561 to 4,095 |
| 11 L3X | the same | sparse, radix | r19: 4,208 | 4,096 to 16,383 |
| 6 L2 | the prompt's last 2-token pass | sparse, bitonic | r18c: 60; r20a: 2,036 | s + n ≤ 4,095 (not at a 256-cell step below 2,048) |
| 12 L2X | the same | sparse, radix | r20d: 16,344 | 4,096 to 16,383 |
| 7 D | any 1-token pass | sparse, bitonic | 473 passes, 62 to 2,046 | s + n ≤ 2,047 |
| 13 DC | the same | sparse, CUB's argsort | r19, r20a-d: 2,312 passes, 2,047 to 16,382 | 2,048 to 16,383 |
| 14 DX | the same | sparse, radix | r20d: 26 passes, 16,383 to 16,408 | 16,384 to 16,639 |

(0, 1 the warm-up passes, 2 F the prompt's first pass: at position 0 only, as before.) `gp10x_lists_pass` computes the
attention and the top-k from n, R and V as the engine does and looks the kind up in `lt_kindmap` (shape × 8 + 4 ·
sparse + top-k); a shape and variant no census recorded gives -1 (below).

**Where a kind's rules come from.** A kind recorded at three or more (R, V) pairs (M 28, MX 96, DC 19, D 7, MS 3: MS's
three are every pair it can have) fits each field that moves in its own passes, as LA85's M and D did. The others
(W0, W1, F, L4, L3S, L3X, L2X at one pair; L2, L3, DX at two) take, for each field, the rule of the same field in the
same kernel (the templates' kernel sequences lined up by name) of a *donor*, the first in a fixed order that gives
every recorded pass with the factor for the tokens (1 or n/n'): for the 4-token kernels M, MS or MX nearest in
variant, for the sparse kernels DC or D, for the radix kernels MX (`list_rules.py`, `DONORS`). Over the nine cards L2
takes 423 rules from M and 132 from DC; L3X and L2X 741 each from MX; DX 459 from DC and 288 from MX (its radix fields: grid
`blocks_per_row`, from MX's 4·`blocks_per_row` with the factor 1/4). Fitting prefers the simplest rule, and between R
and RC (which agree up to 512) takes RC, so a field seen only below 512 rows gets the capped rule unless a kind
recorded past 512 shows it growing; the input copies and the hop's number keep their own rules. The input copies'
tensors come only from the kinds recorded at three or more pairs: at two, a pointer that moves with R can fit a copy's
stride by chance (the first cut found one: L2's sparse pointers, 32R + 24, at copies 1 and 3, R 64 and 512).

**How far the rules are checked.** Every recorded pass, by the module (above). And on passes the rules were not made
from (`list_rules.py loo`): each kind recorded at two pairs made without one of them and checked on it: L2 from r18c's
pass alone gives r20a's (R 512, V 2,048) and the other way round, L3 from r18a's (R 256) gives r20c's (R 640, past the
cap), DX from one view the other: 270 of 270 card-passes as recorded. And the wide kinds outside the range they
were fitted on: DC fitted to R ≤ 1,088 gives r20d's passes at R 4,096 (333 of 333); MX fitted without R 3,136 to
4,096 gives them (4 blocks a row, from its 2 and 3: 9,135 of 9,135), and without R 2,112 to 3,072 (3 blocks, from 2
and 4: 9,216 of 9,216). (Fitted to R ≤ 2,048 alone MX cannot know the blocks' rule: they are 2 throughout.) Card 8's prompt-tail lists also hold
the sampler's radix top-k over the vocabulary: it does not move with the position, and no rule touches it (in L4, L3,
L3S and L2 the donor alignment pairs it with MX's pool top-k, whose rules give no recorded value there: kept as
constants, `report.txt`).

## The call

```
gp10x_lists_reset(edi = 0: after the server's two warm-up passes, the prompt's first pass next; 1: before them)
gp10x_lists_pass(edi = tokens n, esi = first position s, edx = flags) -> rax = kind 0..14, or -1
    flags: 1 a warm-up or prompt pass, 2 the prompt's first pass, 4 its last pass, 8 a warm-up pass
gp10x_lists_card(edi = card) -> rax = the card's record for that pass, patched in place; rdx = 0
gp10x_lists_state() -> rax = k of the next pass, the last pass's copy, n, R, V, kind, then the 11 quantities
```

`gp10x_lists_pass` is called once per pass, in order: it picks the kind, computes the quantities and advances the pass
number and the input copy. `gp10x_lists_card` applies the kind's patch table to the card's template (each entry a
target, a width, a quantity, a, b, c) and returns it: its entries, pointers and input places are already the pass's
own copy, so no shift table is needed. The record is the reply test's (160 bytes: entries, buffers, modules, kernels,
results, the hop's buffers, the input places), then +160 the hop's receive launch, +168 its send (Miner Llama's, which
the replay carries itself), +176 the patch table and +184 its count. The module is 219 instructions, none outside the
Kaby Lake Celeron's.

**For the chat program (LA87).** Its seam `pass_list(edi = tokens, esi = first position, edx = flags (1 the prompt's
last pass, 2 the reply's first), ecx = card)` maps onto the call so: a pass is a prompt pass when it has more than one
token or is the prompt's last, the first when it is a prompt pass at 0; on card 0 the seam starts the pass, on every
card it takes the card's record:

```
pass_list:                                      ; LA85: the list made for this pass (sketch)
    push    rcx
    test    ecx, ecx
    jnz     .card
    xor     r8d, r8d                            ; my flags: 1 prompt pass, 2 its first, 4 its last
    test    edx, 1
    jz      .notlast
    or      r8d, 5
.notlast:
    cmp     edi, 1
    je      .flags
    or      r8d, 1
.flags:
    test    r8d, 1
    jz      .go
    test    esi, esi
    jnz     .go
    or      r8d, 2
.go:
    mov     edx, r8d
    call    gp10x_lists_pass                    ; rax = kind or -1
    test    rax, rax
    js      .none
.card:
    mov     edi, [rsp]
    call    gp10x_lists_card                    ; rax = the card's record, patched; rdx = 0
    test    rax, rax
    jz      .none
    pop     rcx
    ret
.none:
    pop     rcx
    mov     rax, -1
    xor     edx, edx
    ret
```

It returns the record itself rather than an index into the program's `cards`: the caller copies its 160 bytes to
`cur_rec` with `CR_SHARE` (+152) set to the card's first record (the templates name no dump files; their buffers are the
first record's, by the same numbers, census r15's addresses at +24 of each buffer's entry for matching). The records'
modules and kernels are loaded at setup like the program's own records (all of them: `lt_recs`, kind × 9 + card,
`LT_NKIND` × `LT_NCARD` = 135 records since LA95).
Because each pass patches its kind's records in place, a plan made ahead calls `gp10x_lists_reset(0)` and walks the
passes with `gp10x_lists_pass` only (-1: no list), and the run calls `gp10x_lists_reset(0)` again and then, pass by
pass, the seam right before each card runs. The modules and kernels the templates need, for the build's
`gen_module.py --only`, are `p106/lists/modules.txt` and `p106/lists/kernels/`; the include is the gzip in
`p106/lists/`. A tail pass's inputs go to the record's input places (`CR_PIN`) in the census's upload order, the order
`prompt_inputs.py` names.

## Where the rules stop

`gp10x_lists_pass` returns -1 (and changes nothing) where no recorded list fits, rather than guess (LA95):
- **past the reach: s + n > 16,383 for passes of 2 to 4 tokens, s + n > 16,639 for 1-token passes.** From R = 4,160
  (s + n ≥ 16,384) the radix top-k of 2 or more rows takes 5 blocks a row, which no census recorded for 2+ rows
  (r20d's prompt ended at R 4,096; its 1-row top-k was recorded at 5 blocks). The 1-token lists were recorded to
  position 16,408 (R 4,160, V 16,640) and are made to the end of that view; from R 4,224 and V 16,896 they would rest
  on linear rules not seen there (the radix's next step is at R 5,184 by the source: est. they hold to s + n = 20,479;
  not taken without a census). QUEUES LA101 records past it;
- **the prompt's last 4-token pass with sparse attention** (a prompt of 4k tokens past 3,584: sparse and bitonic to
  4,092, sparse and radix beyond): no census ended a prompt there (L4 is recorded only in r15, at 60; card 8 adds the
  output head and the sampler to the middle pass's list, so it is not M's). QUEUES LA101 records it too;
- **a 2-token pass ending on a 256-cell step below position 2,048:** 20V < 18(4R + 3) there, so the dense tile kernel
  takes it (no recorded list); a prompt of 4k + 2 tokens never ends there;
- a pass of 2 or 3 tokens that is not the prompt's last, a 1-token prompt pass that is not the last, a first prompt
  pass that is not of 4 tokens or is also the last (a prompt of one pass), more than 4 tokens.

`check_lists.sh` checks 41 passes at these edges and at every kind's first and last position (position 2,046 a list
of kind D, 2,047 of DC; a 4-token pass at 3,580 M, 3,584 MS, 4,088 MS, 4,092 MX, 16,376 MX, 16,380 none; ...).

What was seen, by kind: 4-token passes at every position to 16,340 (r19 and r20d's prompts: dense to R 960 and V
3,584, sparse and bitonic at R 960 and 1,024, radix from R 1,088 to 4,096 through `blocks_per_row` 2, 3 and 4);
1-token passes bitonic to R 512 (r20a's reply from 2,038), with CUB's argsort at R 576 to 1,088 without a gap (r20a's
reply) and at 4,096 (r20d's), radix at R 4,160; the prompt tails at one or two positions each. Between R 1,152 and
4,032 the 1-token lists rest on CUB's rules fitted over the other two ranges (fitted to R ≤ 1,088 alone they give
r20d's passes at 4,096: `loo`), and the tails between their positions on donor rules (checked by leaving one out).
LA85 took the 1-token rules from R 384 to 512 on Miner Llama's source; r20a's reply at R 512 confirms them.

## How it is made and checked

- `p106/tools/launch_census/list_rules.py`: `analyse` (what moves in each kind), `gen` (templates, rules, the
  include, the expected hashes), `loo` (rules made without some recorded passes, checked on them), `pads` (the masked
  padding against the kernels' nvdisasm listings), `queries`, `stops` and `check` (the harness's output). It cuts each
  census's launch log into passes per card as `census_passes.py` does and each pass into `layer_list.py`'s list form,
  with the buffers from the allocation log (an allocation over an earlier one ends it: the model loader frees its
  pinned staging buffers without a logged free, and a card's buffer takes their addresses later); passes past the
  reach are left out. It streams each log (r20d's is 3.5 GB) and reads the runs in parallel worker processes (once the
  last allocation event is past, a launch's list item is memoized by its log fields). Standard library only; about
  9.5 min and 2.4 GB for the nine censuses on the build host (with `loo` running beside it).
- `p106/tests/lists/lists_harness.asm`: every pass through `gp10x_lists_pass` and `gp10x_lists_card`, and a hash of
  each card's list (each item serialized as `list_rules.py` serializes the recorded one, hashed by 8-byte words).
- `p106/tests/lists/check_lists.sh`: the harness against `p106/lists/expected.tsv.gz` (90,144 card-passes, 8 s with the
  build), the 41 edges, and a negative control (a new input copy every pass: 71,253 of 90,144 as recorded, refused).
  With `LISTS_WORK` (the censuses) the templates and hashes are made again and must equal the committed ones, and the
  templates are compared with `layer_list.py`'s records; with `LISTINGS` the padding is shown unread.

| Check | Result |
|---|---|
| the rules against every recorded pass (`list_rules.py gen`) | 90,144 of 90,144 card-passes |
| `gp10x_lists.asm` against every recorded pass | 90,144 of 90,144 (r15 369, r18a 5,139, r18b 738, r18c 684, r19 10,062, r20a 23,463, r20b 6,462, r20c 5,859, r20d 37,368) |
| the edges and stops | 41 of 41 |
| kinds at two positions, each made without one (`loo`) | 270 of 270 card-passes |
| wide kinds outside their fitted range (DC to 4,096; MX at 4 and at 3 blocks a row) | 18,684 of 18,684 card-passes |
| templates F, M, L4, D against `layer_list.py --cublas-router` on census r15 | 0 entries differ in 36 lists (141 routers) |
| the whole no-card suite, `check_all.sh` | 36 of 36 |
| the masked padding | 28 slots in 27 kernels, read by no instruction |
| the module on the Kaby Lake Celeron | 219 instructions, none outside its set |
| negative control: the copy moved every pass | refused |
