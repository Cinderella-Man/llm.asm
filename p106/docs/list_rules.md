# Launch lists for any pass: templates and rules (LA85)

**Result (2026-12-04):** the port makes each card's launch list for any pass shape and first position up to position
2,047 from 72 templates (eight kinds of list on nine cards) and 5,968 rules, in one module,
`00-engine/kernels/sm61/gp10x_lists.asm` with its generated include `p106/lists/gp10x_lists_tpl.inc.gz`. **Every pass of
censuses r15, r18a, r18b, r18c and r19 within the rules' reach, 1,283 passes and 11,547 card-passes, is made by the
module as Miner Llama ran it:** every launch's kernel, grid, block, shared memory and parameter block (each pointer as a
buffer and an offset in it), every copy, 2-D copy and fill on the card, the hop's receive and send launches, the places
of the pass's inputs and the copies of its results to the host (`p106/tests/lists/check_lists.sh`, in `check_all.sh` as
`lists`). The bytes that differ from run to run in Miner Llama's own blocks (28 padding slots in 27 kernels, stack bytes
no member covers) are compared as zeros, and no instruction of those kernels reads them (their machine code, checked).
Before, the port had only census r15's lists, of positions 0 to 88 in a 64-token prompt.

## What changes from pass to pass

The census of every pass shape ([census.md](census.md), "Every pass shape and a long context") found that a card's list
changes with the position only where two quantities step, and inside a list only in the input copies, the hop's number
and padding. With s the pass's first position and n its tokens, the rules use:

| Quantity | Value | Steps |
|---|---|---|
| R, the pool tables' rows | max(64, ⌈(⌊(s+n)/4⌋+1)/64⌉·64) | on the pass whose last token is at 256k−1 |
| V, the cache view | max(256, ⌈(s+n)/256⌉·256) | on the pass after |
| the power of two ≥ R; ⌈R/256⌉; min(R/16, 20) | | with R |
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

## The call

```
gp10x_lists_reset(edi = 0: after the server's two warm-up passes, the prompt's first pass next; 1: before them)
gp10x_lists_pass(edi = tokens n, esi = first position s, edx = flags) -> rax = kind 0..7, or -1
    flags: 1 a warm-up or prompt pass, 2 the prompt's first pass, 4 its last pass, 8 a warm-up pass
gp10x_lists_card(edi = card) -> rax = the card's record for that pass, patched in place; rdx = 0
gp10x_lists_state() -> rax = k of the next pass, the last pass's copy, n, R, V, kind, then the 8 quantities
```

`gp10x_lists_pass` is called once per pass, in order: it picks the kind, computes the quantities and advances the pass
number and the input copy. `gp10x_lists_card` applies the kind's patch table to the card's template (each entry a
target, a width, a quantity, a, b, c) and returns it: its entries, pointers and input places are already the pass's
own copy, so no shift table is needed. The record is the reply test's (160 bytes: entries, buffers, modules, kernels,
results, the hop's buffers, the input places), then +160 the hop's receive launch, +168 its send (Miner Llama's, which
the replay carries itself), +176 the patch table and +184 its count. The module is 172 instructions, none outside the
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
modules and kernels are loaded at setup like the program's own records (all of them: `lt_recs`, kind × 9 + card).
Because each pass patches its kind's records in place, a plan made ahead calls `gp10x_lists_reset(0)` and walks the
passes with `gp10x_lists_pass` only (-1: no list), and the run calls `gp10x_lists_reset(0)` again and then, pass by
pass, the seam right before each card runs. The modules and kernels the templates need, for the build's
`gen_module.py --only`, are `p106/lists/modules.txt` and `p106/lists/kernels/`; the include is the gzip in
`p106/lists/`. A tail pass's inputs go to the record's input places (`CR_PIN`) in the census's upload order, the order
`prompt_inputs.py` names.

## Where the rules stop

`gp10x_lists_pass` returns -1 (and changes nothing) where no recorded list fits, rather than guess:
- **past 512 pool rows (s + n ≥ 2,048):** the top-k keeps 2,048 positions (512 pools), so above 512 rows `n_pick` and
  the top-k's copy stop growing and `n_kv_max` stays 2,051 (census r19, [census.md](census.md)); a 1-token pass then
  sorts its 513 or more rows with CUB (`top_k_pick`: bitonic only up to 512 columns in one row), other kernels; from a
  cache view of 3,840 cells 4-token passes take the sparse kernel (V ≥ 1.8 · 2,051), and from 1,024 rows the radix
  top-k (census r19 recorded these for 4-token passes; 1-token passes between 576 and 1,024 rows are not recorded yet);
- **a 2-token pass ending on a 256-cell step:** V < 0.9 · (4R+3) there, so the dense tile kernel takes it; a prompt
  of 4k+2 tokens never ends there;
- a pass of 2 or 3 tokens that is not the prompt's last, a 1-token prompt pass that is not the last, a first prompt
  pass that is not of 4 tokens or is also the last (a prompt of one pass), more than 4 tokens.

`check_lists.sh` checks 16 passes at these edges (position 2,046 a list, 2,047 none, ...).

The rules were seen up to R = 512 and V = 2,048 for 4-token passes (census r19's prompt, positions 4 to 2,040: 513
passes on nine cards, not one new rule needed) and up to R = 384 and V = 1,536 for 1-token passes (r18a's reply); from
there to R = 512 the 1-token rules rest on Miner Llama's source: the same kernels (`top_k_pick` bitonic up to 512
columns, the argsort block P2(R) ≤ 512) and the same formulas (grids ⌈R/64⌉, ⌈R/256⌉, ⌈V/256⌉; the sparse kernel's
splits min(R/16, 20)). The tile kernel's grid was (1, 5, 6) at every recorded view; est. the same up to 2,048 cells (its
split search is capped by the cache's tiles and already gave 5 at 256 cells).

## How it is made and checked

- `p106/tools/launch_census/list_rules.py`: `analyse` (what moves in each kind), `gen` (templates, rules, the
  include, the expected hashes), `pads` (the masked padding against the kernels' nvdisasm listings), `queries`,
  `stops` and `check` (the harness's output). It cuts each census's launch log into passes per card as
  `census_passes.py` does and each pass into `layer_list.py`'s list form, with the buffers from the allocation log
  (an allocation over an earlier one ends it: the model loader frees its pinned staging buffers without a logged free,
  and a card's buffer takes their addresses later); passes past the reach are left out. Standard library only; about
  55 s for the five censuses.
- `p106/tests/lists/lists_harness.asm`: every pass through `gp10x_lists_pass` and `gp10x_lists_card`, and a hash of
  each card's list (each item serialized as `list_rules.py` serializes the recorded one, hashed by 8-byte words).
- `p106/tests/lists/check_lists.sh`: the harness against `p106/lists/expected.tsv.gz` (11,547 card-passes, 2 s), the
  16 edges, and a negative control (a new input copy every pass: 8,415 of 11,547 as recorded, refused). With
  `LISTS_WORK` (the censuses) the templates and hashes are made again and must equal the committed ones, and the
  templates are compared with `layer_list.py`'s records; with `LISTINGS` the padding is shown unread.

| Check | Result |
|---|---|
| the rules against every recorded pass within reach (`list_rules.py gen`) | 11,547 of 11,547 card-passes |
| `gp10x_lists.asm` against every recorded pass within reach | 11,547 of 11,547 (r15 369, r18a 5,139, r18b 738, r18c 684, r19 4,617) |
| the edges | 16 of 16 |
| templates F, M, L4, D against `layer_list.py --cublas-router` on census r15 | 0 entries differ in 36 lists |
| the masked padding | 28 slots in 27 kernels, read by no instruction |
| negative control: the copy moved every pass | refused |
