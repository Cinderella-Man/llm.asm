# Text in, text out: gp10x_chat (LA87, with LA80)

`gp10x_chat` answers a typed message on the nine cards. The message is rendered with Flash-Next's chat template and
tokenized exactly as Miner Llama's server does it. The prompt is fed to the cards as the server's `-ub 4` cuts it, 4
tokens a pass and the last pass the 1 to 4 tokens left, then the reply 1 token a pass, each pass fed the token card 8
drew in the pass before. Each drawn token's text is written out as it comes. Every pass's inputs are made by the
port's own code at run time, the prompt's included (LA80). The cards start from the port's own start state (LA86,
[start_state.md](start_state.md)), and each pass's launch list is made for its shape and position from the card's
template (LA85, [list_rules.md](list_rules.md)). **No file of Miner Llama's run is read when it runs, only the model's
shards.**

Built and checked at the desk, then run on rig 1 against Miner Llama's recorded replies (2026-12-04, "Results" below).

## Use

```
gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
```

A start state argument before the message (`<first GGUF shard> <start state> "<message>"`, the program's first form)
is still taken and not read: LA94's resume puts its state file there.

- **stdout:** the reply's text alone, each token's text written as the token is drawn, then a newline.
- **stderr:** the plan (prompt tokens, passes, seed), the load and start times, the reply's token ids, why the reply
  stopped and the times (the prompt's passes to the first token, then per reply token).
- **When the reply stops:** at an end-of-generation token (not written), at `--max-tokens`, or where the pass lists
  end (a pass reaching position 2,048: [list_rules.md](list_rules.md), "Where the rules stop"; row LA95). `--max-tokens` counts every drawn token, as the server's `max_tokens` does: census r15's 24th token is drawn
  by the 23rd reply pass and never fed.
- **`--seed`:** 42 unless given (census r15's request). The draws are `std::mt19937(seed)`'s, one per sampling pass
  ([sampler_draws.md](sampler_draws.md)). 4294967295 is refused, since Miner Llama draws a random seed for it.
- **The third shard** is named from the first (`-00001-of-` becomes `-00003-of-`).
- **Exit code:** 0 when the reply ended, 2 when a step failed. Failures (no list for the prompt, a shard read, a card
  step) are stated on stderr.

Desk modes, which need only the first shard's header (a vocabulary-only copy will do) and touch no card:

| Mode | What it writes |
|---|---|
| `--render "<message>"` | the prompt, byte for byte as the server renders it |
| `--tokens "<message>"` | its token ids |
| `--decode <id>...` | the ids' text, as the server streams it |
| `--pieces` | every token's text and end-of-generation flag (u32 n, then per token u8, u32 length, the bytes) |
| `--inputs <folder> "<message>" [--seed N] [--reply <id>...]` | every pass's inputs, made by the run's own code (needs the shards) |

`p106/chat/chat_desk` is the text side alone (the first four modes). `--` ends the options, for a message that
starts with `--`.

**A chat** (LA97, "The chat loop" below): the model loaded once, then messages typed one after another, multi-turn,
each reply streamed:

```
gp10x_chat --chat <first GGUF shard> [--seed N] [--max-tokens N]
```

For the chat after the switch, `--hold` and `--resume` split a run in two (see "The hold and the resume" below; a
resumed run takes `--chat` in place of the message: "The chat loop"):

```
gp10x_chat --hold <state file> <first GGUF shard> <start state>
gp10x_chat --resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
```

## The text side (`00-engine/kernels/sm61/gp10x_chat_text.asm`)

**The prompt.** The server's request for one user message has no system message, no tools, thinking on and no
reasoning effort. Flash-Next's template then gives:

```
<|im_start|>system\n{the template's xhigh reasoning instructions}<|im_end|>\n<|im_start|>user\n{message, trimmed}<|im_end|>\n<|im_start|>assistant\n<think>\n
```

- **The template:** read from the GGUF (`tokenizer.chat_template`) and checked to be Flash-Next's: 8,952 bytes,
  FNV-1a 64 `8b6b0871c5db260b`. The release file and the maker's Swift GSQ-RCO Q2_0 carry the same one. The reasoning
  instructions are taken from it at a fixed place, so the model's text stays out of this repository.
- **The trim:** the template's `trim`, which in the fork's Jinja engine strips C `isspace` bytes at both ends (space,
  tab, LF, VT, FF, CR). Unicode spaces stay.
- **Refused:** a message that is not well-formed UTF-8 (the server's JSON parser refuses the request), and one that is
  only a tool response (the template raises "No user query found in messages."). A message cannot hold a NUL byte (it
  is a command-line argument), and at most 131,072 bytes are taken.

**The tokens.** The whole prompt goes through upstream's `encode_raw` with Flash-Next's own vocabulary (LA44,
[pretokenizer.md](pretokenizer.md)): special tokens are cut out everywhere, the message included, as the server
tokenizes a rendered prompt. No BOS.

**Back to text.** As llama.cpp's `token_to_piece` with special tokens off, as the server calls it for a token it
streams:
- a normal token: its text through the byte map (a code point outside the map as `[UNK_BYTE_0x…]`, never reached by
  Flash-Next's vocabulary);
- a user-defined token (`<think>`, `</think>`, `<tool_call>` …): its text as it is;
- a control, unknown, unused or byte token: nothing.

**End of generation.** As llama.cpp's vocabulary load finds it: the FIM pad, repo and file-separator tokens (from the
metadata, else by their texts), the tokens whose texts are on llama.cpp's end-of-turn list, and the eos, eot and eom
ids of the metadata. For Flash-Next that is five ids: `<|endoftext|>` 248044, `<|im_end|>` 248046, `<|fim_pad|>`
248063, `<|repo_name|>` 248064 and `<|file_sep|>` 248065. The text the server streams carries the reasoning as it
comes (the prompt opens the think block), `</think>` included; splitting reasoning from content is the server's job
(LA42), not this program's.

### Checks (`p106/tests/chat/check_chat_text.sh`, in `check_all.sh` as `chat_text`)

| Test | Reference | Result |
|---|---|---|
| census r15's message | the server's `/apply-template` (`prompt_template.json`), its ids (`prompt_tokens.json`), the reply's text (`reply.json`) | the prompt (355 bytes), its 64 ids and the reply's 24 ids decoded: all the same |
| census r18a/b/c (LA84, `docs/tables/census_r18_replies.json`): a 999-token prompt with code, prompts of 65 and 62 tokens | the server's prompts, ids, its replies' reasoning and content, where it stopped | the prompts byte for byte and id for id; the replies (320, 64, 59 tokens) decoded to the server's reasoning and content; r18c's end of turn (248046) where the server stopped |
| 544 messages: 18 hand-written, 226 user and tool texts of the recorded agent-check sessions, 300 generated | `render_prompt` (the fork's chat layer, Flash-Next's template, [prompt_oracle.md](prompt_oracle.md)) and `tok_oracle` (the v5 build's libllama) | 542 rendered byte for byte and tokenized id for id (153,953 tokens); 2 refused by both (tool responses alone) |
| every token of the vocabulary | `piece_oracle.cpp`: libllama's `llama_token_to_piece(special = false)` and `llama_vocab_is_eog` | 248,320 of 248,320 pieces byte for byte; the same 5 end-of-generation ids; 270 tokens with no text |
| 334 recorded agent-check replies (raw text with `</think>` and tool calls) | tokenized by libllama | all 334 decoded back to their text (144,156 tokens) |
| control: VT, FF and CR not trimmed | | caught |
| control: control tokens decoded as their text | | caught |
| control: the FIM pad token not end of generation | | caught |

The hand-written messages cover white space at the ends, inner newlines, CRLF, code, several scripts and emoji with
joiners, special tokens and near misses inside the message, control characters, Jinja-looking text, Unicode spaces
that the trim must keep, an empty message, a 20 KB text, and tool responses.

## The prompt's inputs at run time (LA80)

Before every pass the program makes that pass's inputs from its tokens. For the prompt's pass p, those are the 4
tokens at 4p; for a reply pass, the last token drawn at the next position. The pieces:
- **the embeddings:** each token's row of `token_embd` (Q3_K) read from shard 1, dequantized (`gp10x_q3k_rows`);
- **the n-gram rows:** each token's 16 rows (`gp10x_ple_rows`, from the token and its two predecessors; the
  prompt's first tokens have missing ones) of `per_layer_token_embd` (IQ4_NL) read from shard 3, dequantized;
- **positions, cache rows, pool ranges and the pool tables' update:** `gp10x_pass_small`, its host copy of the
  tables carried from pass to pass;
- **the sampler's draw:** the next of `std::mt19937(seed)`, in the passes that sample (the prompt's last, every reply
  pass).

Each pass's inputs go where its list uploads them (the template's input places, moved to the pass's input copy by the
rules), each of its kind. `chat_inputs.py` found the kinds of census r15's lists from `prompt_inputs.py`'s files, in
every pass that runs the list; `lists_kinds.py` gives every template its kinds (below, "The seams"). On census r15
every input has exactly one kind:

| List | Inputs | Kinds |
|---|---|---|
| first, middle, last pass | card 0: 9; cards 1 to 7: 7; card 8: 7, 7, 9 | embeddings and n-gram rows (card 0), positions, cache rows twice, pool ranges, the pool tables' update, the state slot's two zero words (constant) |
| last pass, card 8 | + 2 | the sampler's integer 3 (constant for a 4-token pass) and the sampler's draw |

### Checks (`p106/tests/chat/check_chat_inputs.sh`, in `check_all.sh` as `chat_inputs`)

The whole program is built (`rig/build_chat.sh`) and run in its `--inputs` mode, with Miner Llama's reply ids standing
in for the draws: each pass's inputs go where its list (the template patched for the pass) uploads them. The shards are
sparse stand-ins (`fake_shards.py`). They hold the real first bytes and, at the real offsets, the rows `fetch_rows.py`
read from the real shards on the rig for census r15's tokens. For r15 a row fetched for any other id reads as zeros and
would fail the compare; for the other censuses the rows are compared by size (`chat_tails.py`).

| Test | Reference | Result |
|---|---|---|
| the prompt: 16 passes, nine cards, every input, made from the program's own tokens | `prompt_inputs.py`'s files, made fresh from the census's uploads | 1,042 of 1,042 card-inputs (1,796,872 bytes) byte for byte |
| the reply: 23 passes, nine cards | Miner Llama's uploads of each reply pass (`reply_check.py`) | 207 of 207 card-passes byte for byte |
| control: seed 43 | | caught: only the last pass's draw on card 8 differs |
| with the censuses (`LISTS_WORK`): `lists_kinds.inc` made again | `lists_kinds.py` on the censuses and r15's kinds | the same |
| census r18a's message: 999 tokens in 250 passes, the last of 3 tokens at 996; 319 reply passes | Miner Llama's uploads, every pass and card (`chat_tails.py`) | 36,361 card-inputs byte for byte, 1,264 row inputs of the right size |
| census r18b's: 65 tokens, the last pass 1 token at 64; 63 reply passes | the same | 5,160 byte for byte, 168 rows |
| census r18c's: 62 tokens, the last pass 2 tokens at 60; 58 reply passes | the same | 4,772 byte for byte, 156 rows |
| census r20a's: 2,038 tokens in 510 passes, the last of 2 tokens at 2,036; the 9 reply passes within the lists' reach | the same | 32,463 byte for byte, 1,292 rows |

The rest is the rig's (the real shards are only on the rigs, the kernels run only on the cards): "Results" below.

## The seams, filled (`p106/chat/gp10x_chat_seams.inc`)

The program was written with two seams, each one call, for the rows that would replace census r15's state and lists;
both are now the port's own:

| Seam | Was (the code commit `d0763bd`) | Now |
|---|---|---|
| `start_state` (each buffer of a card before the prompt), `start_tables` (the host's copy of the pool tables before it) | census r15's window-1 "before" dumps read from a state folder; the census's warm-up passes replayed | LA86's `gp10x_fresh.asm`: every buffer zeroed by the copy engine, the card's pool tables buffer (`start_state.inc`'s `fr_tabs`, matched by its census address) given the 64 rows the server's warm-up leaves; the host's copy the same warm-up through `gp10x_fresh_tables` |
| `pass_list` (the list for a pass's shape and position, on a card) | census r15's recorded lists: 4-token passes at 0 to 60, 1-token passes to 86, LA76's moves | LA85's `gp10x_lists.asm`: the pass taken on card 0 (`gp10x_lists_pass`: kind, R, V, the server's pass number and input copy), each card's template patched for it (`gp10x_lists_card`); no shift table |
| `rec_fetch` (new: a record into `cur_rec`) | `cards` (45 records of census r15) | the template (`lt_recs`), its input kinds (`lk_kinds`), its buffers the card's first record's |

**The records** are the 54 templates the chat runs, six kinds on nine cards (record = (kind − 2) · 9 + card): the
prompt's first, a middle and its last 4-token pass, its last pass of 3 and of 2 tokens, any 1-token pass (the reply's,
or a 1-token last prompt pass). Each is loaded at setup like the reply test's records (modules, kernels, launch slots
and command buffers in card memory); records 0 to 8 own the card's buffers, which every template of a card numbers
alike (census r15's). Each pass patches its kind's templates in place, so `pass_list` starts a new walk at the
prompt's first pass (`gp10x_lists_reset(0)`): the plan walks the prompt once before any card is touched, the run walks
it again; the same pass asked for twice (the reply's check ahead of the pass, then the pass) is taken once.

**The prompt's passes** are the server's: 4 tokens each from position 0, the last pass the 1 to 4 tokens left, so a
prompt of 4k + 3 tokens ends with the 3-token list, 4k + 2 with the 2-token list, 4k + 1 with a 1-token pass. The
prompt and the reply run up to position 2,047, where LA85's kinds end (more than 512 pool rows: other kernels). LA95's
module goes further (kinds 8 to 14, and kinds 2 to 7 past 2,047 for some shapes), but those kinds are not among the
program's records and the input kinds were checked to 2,047, so `pass_list` answers "no list" for any pass reaching
position 2,048, and the program stops before any card is touched (a prompt of more than 2,047 tokens) or where the reply
reaches position 2,047, saying why. Taking them in means their templates as records and their input kinds
(`lists_kinds.py` on LA95's include).

**Every template's input kinds** (`p106/lists/lists_kinds.inc`, `p106/tools/launch_census/lists_kinds.py`): each input
of a pass goes to one of the server's input slots (`p106/lists/copies.tsv`), the same slot in every kind of pass, so
the slots take census r15's checked kinds (the embeddings, the n-gram rows, positions, cache rows twice, pool ranges,
the pool tables' update, the sampler's draw, constants). The constants depend on the pass's shape and come from the
censuses: the state slot's two zero words on every card, and card 8's sampler integer, which is the pass's last row
(3 for a 4-token pass, 2 and 1 for the 3- and 2-token passes, 0 for a 1-token pass). Every other input of every pass of
censuses r15, r18a, r18b, r18c and r19 within the lists' reach (1,283 passes, nine cards) is what the port's input
code makes for it:

| Kind | Inputs checked against the port's (`pass_bookkeeping.py`, the draws from seed 42) |
|---|---|
| positions, pool ranges, the pool tables' update | 11,457 each, byte for byte |
| cache rows (two uploads a pass) | 22,914, byte for byte |
| the sampler's draw | 467 (every sampling pass), byte for byte |
| the embeddings, the n-gram rows | 1,273 each, by size (10,240 bytes a token; their bytes need the shards) |
| constants | 23,381: one value per kind, card and slot; F, M, L4 and D's census r15's checked ones |

## Built (the build image)

`rig/build_chat.sh` (CUBINS Miner Llama's cubins and the port's router cubin, KTABLE, RUN census r15's launches and
allocations for `start_state.py inc`, PINC census r15's `prompt_inputs.inc` for the shards' row places and the
warm-up): the templates' 45 cubins as one module each (147 kernels: `p106/lists/modules.txt`, `p106/lists/kernels/`),
`gp10x_lists.asm` with the template include, `gp10x_fresh.asm`, the input code, the text side, LA79's resume code in
the reply test's order. Before it links, it checks that every card's pool tables buffer is one of its templates'
buffers and that every template has as many input kinds as inputs. 10,855 instructions, none outside the Celeron's
(check_isa, Kaby Lake); 8,214,968 bytes, md5 `9874707d092919a58c2f3b61fdd5d138` (built on the desk from the tree of this
change before its rebase; a build's md5 changes with its temporary folder's name, kept in the symbol table). Of the
first build (census r15's lists and dumps, `d0763bd`): the card code is the reply test's as LA79 left it
([resume.md](resume.md)); LA94 put its hold and resume on this program's command line.

## Results on rig 1 (2026-12-04 12:48–14:01)

**Every reply token for token Miner Llama's.** The program with both seams filled (the build above, md5
`9874707d092919a58c2f3b61fdd5d138`; for r20a's second run the build with the split fix, below), copied to rig 1 and run once per
census message with nothing else on the cards:
`gp10x_chat <first shard> "<message>" --seed 42 --max-tokens <the census request's max_tokens>`, each run loading the
model itself. Miner Llama's settings are the censuses' (Flash-Next as the v5 preset runs it, `-ub 4`, no draft,
`--ubatch-taper off`, `--ctx-checkpoints 0`, seed 42); its replies are the censuses' reply ids
([tables/census_r18_replies.json](tables/census_r18_replies.json), [tables/census_r20_replies.json](tables/census_r20_replies.json),
census r15's `reply.json`). No file of Miner Llama's run was on the program's command line or read by it.

| Census message | Prompt (passes) | The prompt's last pass | The reply: the port against Miner Llama | Stopped |
|---|---|---|---|---|
| r15 (the 24-token reply) | 64 tokens (16) | 4 tokens at 60 | **24 of 24 the same** | at the token limit (24), as the server |
| r18c (a short request) | 62 (16) | 2 tokens at 60 | **59 of 59 the same** | at the end of turn (248046), where the server stopped |
| r18b (a short request) | 65 (17) | 1 token at 64 | **64 of 64 the same** | at the token limit (64) |
| r18a (code to review) | 999 (250) | 3 tokens at 996 | **320 of 320 the same** | at the token limit (320) |
| r20a (a long request) | 2,038 (510) | 2 tokens at 2,036 | **10 of 10 the same** (with the split fix; the first run parted at token 6, below) | where the lists end: no list for the pass at position 2,047 (Miner Llama went on to 2,096 tokens) |

So every list kind ran on the cards: the prompt's first, middle and last 4-token pass, its 3-, 2- and 1-token last
pass, and 1-token reply passes from position 62 to 2,046, with the pool tables' rows from 64 to 512 and the cache view
from 256 to 2,048 (the lists' whole reach), from the port's own start state. The texts on stdout are the server's
(reasoning, `</think>` and content as it streamed them). r15: "The user wants a short Python function that adds two
numbers. This is simple. I'll provide a concise function and a". r18c, whole:

````
The user wants a short Python function that adds two numbers. This is straightforward. I need to provide a simple,
clean function. Let me write it concisely with a brief explanation.
</think>

```python
def add(a, b):
    return a + b
```
````

(the first line wrapped here). r18b's and r18a's texts are their tables' `reasoning_content` and `content` to the token
limit.

**r20a's first run parted at its sixth token, and the cause was a list.** With the first build the reply was Miner
Llama's for 5 tokens (`1596 1144 4087 1156 25`), then the port drew 16561 where Miner Llama drew 10033, and it stopped
where the lists end. At the desk LA85's module against census r20a's recorded lists (hashed as `list_rules.py` hashes
them, through the module's harness): 4,680 of its 4,689 card-passes within reach as recorded, every reply pass at R 512 among them; the 9 that
differed were the prompt's 2-token last pass at position 2,036, on all nine cards, in one field: the sparse attention
kernel's splits (grid x), 20 where Miner Llama ran 10. LA85 had carried the 1-token rule min(R/16, 20) over to the
2-token pass; Miner Llama's `fasp_pick_splits` gives min(⌈20/n⌉, R/16) on these cards, and the two differ only from R
192, which no earlier census's 2-token pass reached (r18c's was at R 64). Another split count merges the partial sums
in another order, so (an inference) the prompt's last two positions went into every later layer's cache a few bits
off, and five tokens later a draw fell on the other side of a boundary. With quantity 5 of `gp10x_lists.asm` as
min(R/16, ⌈20/n⌉) the module made all 4,689 of census r20a's card-passes, and that build's r20a reply was Miner
Llama's to the end of the lists (the second r20a run above). LA95, pushed meanwhile, made the same correction (its
quantity 5, min(n_kv_max/64, ⌈20/n⌉)) and checks census r20a among its nine, so the pushed tree has LA95's module and
generator. The other runs are unchanged by it (their 2-token pass is r18c's at R 64, where both rules give 4). The candidates and logits at the parting token
were not taken (Miner Llama's run recorded neither; the cause was found from the lists first).

**The builds that ran:** the first (`9874707d…`) for r15, r18c, r18b, r18a and r20a's first run; for r20a's second
run the tree on LA94's hold and resume with the split fix (10,972 instructions, none outside the Celeron's,
8,215,720 bytes, md5 `c8b01fd39aa22e9002c9d148b33ac7f9`). The pushed tree (on LA95's module and templates, the chat
capped at position 2,047 in `pass_list`) builds to 11,023 instructions, none outside the Celeron's, and passed `lists`,
`chat_inputs` (with the censuses) and `chat_resume` at the desk; it was not run on the rig again.

**Times** (a diagnostic, not the agent check; one run each). The port's from its stderr: the model from the process's
start, the prompt from its first pass to the token its last pass drew, the reply per later token. Miner Llama's from
the census server logs (`loading model` to `model loaded`, then the server's `prompt eval time` and `eval time`); **the
censuses ran with the launch logger on** (every launch, copy and upload logged, the uploads written to files), which
slows Miner Llama, so its numbers here are not its speed either.

| Census | The port: model (ms) | prompt to the first token (ms; ms a prompt token) | reply (ms a token) | Miner Llama (launch logger on): model (s) | prompt eval (ms a token) | eval (ms a token) |
|---|---:|---:|---:|---:|---:|---:|
| r15 | 268,635 | 6,132 (95.8) | 326 | (census r15 dumped every buffer in five windows: 7,948.76 and 16,191.58 ms a token, no comparison) | | |
| r18c | 268,559 | 5,884 (94.9) | 338 | 324.3 | 24.45 | 86.70 |
| r18b | 268,651 | 6,230 (95.8) | 336 | 314.8 | 24.85 | 82.21 |
| r18a | 268,964 | 94,260 (94.4) | 326 | 292.6 | 16.67 | 71.08 |
| r20a (with the fix) | 268,669 | 193,501 (94.9) | 322 | 290.8 | 18.99 | 84.37 (its whole 2,096-token reply) |

The port's setup after the model (54 templates' modules, launch slots and command buffers, every buffer zeroed, the
tables written) took 3.5–3.6 s. Its replay is the reply test's card code as LA79 left it: each launch waits for the one
before it (a wait for idle in the push buffer), each copy and fill is its own copy-engine job the CPU waits for, and the
hop goes from card to card through host memory; making it fast is not this row's work.

**Since LA99 ([speed.md](speed.md)):** 52.74 and 52.61 ms a token on rig 2 for r15's message (from 313), prompt 1,361
and 1,349 ms, against Miner Llama's 62.11 ms a token in a first request with graphs (52.01 later): launch slots built in
host memory and written where they changed, the push buffer after every launch, 2-D copies on the copy engine, a
keep-alive block on each card between its parts of a pass (the boost clock), the token rows read ahead, every list's
slots written before the first pass, a card's inputs and hop in as one copy batch. `CHAT_DEFS=-DTIMELINE` builds the
timeline, `-DEXPERIMENTS` the experiments (`LA99X`).

## The hold and the resume (LA94)

[resume.md](resume.md) (LA79) split the reply test in two: a holder that loads the model and the start state under
NVIDIA's driver and holds the cards, and a second process of the same binary that carries on from the cards alone,
after a kexec into a system with no driver. The chat program now does the same, with one difference that matters: the
message is given to the second process, so it can be typed after the switch.

- **`--hold <state file> <first GGUF shard> <start state>`** takes no message. It runs the setup as a normal run does
  (the model on the nine cards, every record's modules and buffers, each buffer's start state through the
  `start_state` seam), writes the state file at `.setup_done` with `gp10x_hold_save` (its report on stdout:
  "hold: state written to ..."), and holds the cards until it is stopped. The text side never runs in the holder.
- **`--resume <state file> <first GGUF shard> "<message>" [--seed N] [--max-tokens N]`**:
  1. `gp10x_resume` makes the holder's state again: `.data`/`.bss` from the file, every mapping from the cards
     ([resume.md](resume.md)). Its report goes to stderr (stdout stays the reply's text alone). The holder's mapping of
     the first shard is taken from this run's path.
  2. The text side then runs on this run's own arguments, as a normal run does with the state file in place of the
     start state: the vocabulary, the message rendered and tokenized, the options, the third shard's name, the plan.
  3. Then on from `.setup_done`: the input code's setup (the shards opened, the host's copy of the pool tables, the
     sampler seeded with this run's seed), the prompt's passes and the reply, every copy by the CPU (`dma_any`).
- **Why the text side can run after the restore:** `gp10x_resume` overwrites the whole state range, the text side's
  tables included. In the holder they were never touched, so after the restore they are zero, as in a new process,
  and `chat_cli` fills them as it does in one. The host's copy of the pool tables is the same: `chat_setup` runs after
  `.setup_done`, so it is still zero in the holder's state. Everything a normal run sets from its arguments is set
  again from this run's (the paths, the plan, the seed and token limit when given, the start time), and the hold flag
  is cleared.
- **A message refused after the resume** (not UTF-8, a prompt of more than 2,047 tokens: past the lists' reach) stops
  before any card is touched, with the reason; the holder, or the cards after the switch, are as they were, so the
  resume can simply be run again with another message. A second message after one has run is not tested: the cards
  keep the first one's buffers (the start state is filled only by the holder).
- `--resume <state file> <first shard> --inputs <folder> "<message>" [--seed N] [--reply <id>...]` writes every pass's
  inputs after a resume, touching no card: the desk check below.
- The code is the block at the end of `gen_chat.py` (LA94): `_start` takes `--hold` and `--resume` before the text
  side, the hold at `.setup_done` is LA79's, and the seams are unchanged.

### Checks (`p106/tests/chat/check_chat_resume.sh`, in `check_all.sh` as `chat_resume`)

No card: the program built for census r15 as `chat_inputs` builds it, and a state file written as `gp10x_hold_save`
writes one (`resume_state.py`) for a holder that set up no card and mapped nothing, so the resume makes no mapping. Its
image is the binary's own `.data` and a zeroed `.bss`, with stale values planted where a real holder leaves its own:
`--hold`'s state file (a path, so a resume that kept the flag would write it and hold), the paths, the plan and the
start time.

| Test | Result |
|---|---|
| the state range (`g_state_lo` .. `g_state_hi`) | 18,701,552 bytes; all 175 `.data`/`.bss` symbols of the program inside it (the text side's, the input code's, the driver layer's), only `gp10x_resume`'s own 34 after it, none before |
| `--inputs` after the resume, r15's message and Miner Llama's reply ids | the resume's report on stderr, nothing on stdout, exit 0; the prompt's 1,042 card-inputs byte for byte `prompt_inputs.py`'s (the census's), the reply's 207 card-passes Miner Llama's uploads |
| the run after the resume, r15's message, `--max-tokens 24 --seed 42` | the plan "prompt 64 tokens, 16 passes, the last of 4 tokens; seed 42; at most 24 reply tokens" (LA94: "16 passes of 4") on stderr, nothing on stdout, no hold (the planted state file not written), on to the input code's step (it stops there: the shard folder has no third shard) |
| options before the message (`--seed 7`) | seed 7, no token limit |
| a message refused after the resume (LA94: 53 tokens, not a multiple of 4; since LA87's wiring: 2,100 words, a prompt past the lists' reach) | stopped by the plan, before the input code |
| `--hold` with a shard and a start state | no message taken, on to the setup (it stops at step 1 here: no driver), no state written |
| wrong argument counts (5 kinds) | the usage, nothing written |
| control: a state of another build (its hash) | refused at the resume's step 2 |
| control: a file that is not a state | refused at step 1 |

`check_all.sh` with it: 35 of 35 pass.

### The dry run under the driver (rig 1, 2026-12-04 12:15–12:22)

As LA79's dry run: the holder and the resumed process on the same nine cards, both under NVIDIA's driver, no switch.
The binary is `rig/build_chat.sh` with census r15's lists, LA76's include and `--cublas-router` (44 cubins, 110
kernels, 10,571 instructions, none outside the Celeron's; 7,013,808 bytes, md5 `abbc9ae9d47066517bd58abaf423fdf1`).
Start state: census r15's window-1 dumps (the `start_state` seam as it stood before LA87's wiring).

- **The holder** (`--hold`, no message): the model on the nine cards in 268,481 ms, then the start state; the state
  file written 370.4 s after the start: 19,897,066 bytes (18,701,584 of `.data`/`.bss`, 2,933 mappings: 3 files, 36
  of system memory, 2,866 of card memory, 18 USERD pages, 10 left to the new process), 0 open files.
- **The resume** (`--resume <state> <first shard> "Write a short Python function that adds two numbers. Thanks."
  --seed 42 --max-tokens 24`): each card's channels found (compute 8, copy 9, USERD at BAR1 +0xfdf1000 on all
  nine), **2,866 of 2,866 card-memory mappings made again with their fingerprints as the holder's**, every channel idle
  at the holder's put counters; the message rendered, tokenized and planned on this run's command line (64 tokens, 16
  passes of 4), 1,118 ms from the process's start.
- **The reply: 24 of 24 tokens Miner Llama's** (`760 1156 6587 … 321 264`): "The user wants a short Python function
  that adds two numbers. This is simple. I'll provide a concise function and a" on stdout, nothing else there;
  stopped at the token limit, exit 0. 33.6 s from the resumed process's start to its end; the prompt's 16 passes to
  the first token 17,137 ms, the reply's 23 passes 15,258 ms (663 ms a token): one run, every copy and hop by the
  CPU, cards at the clocks the driver left; not a speed measurement.
- The holder was stopped afterwards; no GPU process left.

So the message can now be chosen after the restart. The switch run on rig 2 (the owner at the console for the disk's
passphrase) is the same as LA79's ([resume.md](resume.md), "After the switch") with this program: `--hold` before the
kexec, `--resume` with the typed message after it.

## The chat loop (LA97)

`gp10x_chat --chat` loads the model once (or resumes the held cards once, LA94), then takes messages typed in the
terminal one after another, each reply streamed as it is drawn:

```
gp10x_chat --chat <first GGUF shard> [--seed N] [--max-tokens N]
gp10x_chat --resume <state file> <first GGUF shard> --chat [--seed N] [--max-tokens N]
```

(A start state argument after the shard is still taken and not read, as in the single message's form.)

- **Typing:** each line is a message (Enter sends it; a message cannot hold a newline). `/reset` starts a new conversation, `/quit`, `/exit` or Ctrl-D
  end the chat, an empty line is ignored. **Ctrl-C** ends the reply after the pass that is running and comes back to
  the prompt (at the prompt it drops the line). A message that cannot run (not UTF-8, a conversation past the lists'
  reach) is refused before any card is touched and is not kept.
- **Out:** the reply on stdout as it is drawn: on a terminal the reasoning dimmed, then a blank line and the answer;
  piped, the text exactly as the server streams it (`</think>` included). On stderr: each turn's plan (the prompt's
  tokens, how many the cards keep, how many are fed in how many passes, the seed), then the reply's ids, why it stopped
  and the times.
- **Seeds:** `--seed N` seeds every turn's sampler with N (as a request with that seed); without it each turn draws a
  fresh seed (as Miner Llama does for a request without one) and says which, so a turn can be repeated.
  `--max-tokens` holds for each reply.

### What a turn does, and why it is Miner Llama's

**The prompt is the whole conversation, rendered as the server renders the request a chat client sends**
(`00-engine/kernels/sm61/gp10x_chat_conv.asm`). The client sends every earlier reply back with its reasoning, as the
agent check does (`reasoning_content`, `content`). Flash-Next's template keeps that reasoning in every later prompt:
its `preserve_thinking`, unset, counts as true. So a turn's prompt is

```
<|im_start|>system\n{xhigh reasoning instructions}<|im_end|>\n
<|im_start|>user\n{trim(message)}<|im_end|>\n
<|im_start|>assistant\n<think>\n{trim(reasoning)}\n</think>\n\n{trim(content)}<|im_end|>\n      (each earlier turn)
...
<|im_start|>assistant\n<think>\n
```

A reply's reasoning and content are the server's split of its text (`render_prompt --parse`): the reasoning is the
text before its first `</think>` or its first `<tool_call>`, whichever comes first (all of it when it has neither, as
when the reply stops at the token limit while thinking); the content is the text after the `</think>`, or from the
`<tool_call>` on. The parser trims some white space and the template trims the rest (C `isspace`), so the port trims
both ends of each.

**Which tokens the cards keep is the server's decision** (`tools/server/server-context.cpp`, with the v5 preset's
`LLAMA_SERVER_TEXT_REUSE=1`, `-np 1`, `--cache-ram 0` and the reference's `--ctx-checkpoints 0`):
1. **Text reuse:** after the first id where the cached ids and the new prompt's differ, the longest stretch over which
   both spell the same bytes (pieces with special tokens on), cut where a token ends in both, takes the cached ids. A
   model sampling at temperature 1 sometimes writes a word in other ids than the tokenizer would; this keeps them.
2. **The ids shared from the start** (`n_past`).
3. **The hybrid memory's rule:** Flash-Next's recurrent states hold only their last position, so the server keeps the
   cache only when the prompt extends all of it (the recurrent state's position is below the first token to
   evaluate). Otherwise, with no checkpoint to go back to, it processes the whole prompt again from position 0.
4. At least one token is evaluated (unreachable after 3).

After a reply the cards hold the prompt and every drawn token but the last (the server never feeds the token that
stopped the reply). In a chat whose replies are sent back unchanged the prompt extends that exactly: the reply's text,
then `<|im_end|>` (the end-of-turn token the model drew), the next message and the generation prompt. So turns after the
first feed only the new tokens, from the position after the cache.

**When the prompt does not extend the cache** (`/reset`, a reply cut by Ctrl-C mid-word, a reply whose white space the
trim changes), the server's `seq_rm` empties the sequence without clearing anything: the cards' buffers keep the old
turn's values and its host copy of the pool tables stays as it was. The port does the same: no start state is made
again; the next prompt runs from position 0 with the prompt's first-pass list (its fills zero the recurrent states),
the cards as they are, and `gp10x_pass_small`'s host copy carried on, so its table updates are the server's (rows that
differ from what the cards hold).

**The passes continue the server's walk:** the server's pass number and its rotating input copy carry over from turn
to turn. The lists' walk (`gp10x_lists`) is started once after the warm-up and saved and restored around each turn's
plan (`pass_walk_begin`, `pass_walk_end` in the seams), never reset at position 0.

### Checks (`p106/tests/chat/check_chat_loop.sh`, in `check_all.sh` as `chat_loop`)

No card: `p106/chat/conv_desk` runs the conversation module with the text side.

| Test | Reference | Result |
|---|---|---|
| every token's text with special tokens on (what the server's text reuse compares) | `piece_oracle --special` (libllama's `token_to_piece(special = true)`) | 248,320 of 248,320 byte for byte |
| 300 chats of 1 to 4 messages with replies between them: hand-written messages and replies (white space at the ends, Unicode spaces, `</think>` twice, `<tool_call>` before `</think>`, nested `<think>`, no `</think>`, an empty reply), recorded agent-check user texts and replies, census r18's replies, generated ones | the prompt oracle on the request a client sends (each reply as the server returned it, `render_prompt --parse`, sent back with its reasoning), `tok_oracle` | 299 rendered byte for byte and tokenized id for id (161,157 tokens); 1 refused by both (only tool responses) |
| the cache decision on 615 cases: each chat's turns as the server would run them (the cards' ids: its prompt and its drawn ids but the last; the drawn ids Miner Llama's tokenization of the reply's text, for half of the replies 15 % of them split in two ids that spell the same text), hand-made edges, random ids | the server's code transcribed (`server_reuse_cached_ids`, `get_common_prefix`, `get_reuse` with a hybrid memory and no checkpoint) | 615 of 615 (205 keep the cache, 410 the whole prompt again, 197 take cached ids by text) |
| line reading | LF, CRLF, an empty line, a line over 131,072 bytes, one longer than a read, the last with no newline, the end | as written |
| the chat with no card: typed lines (messages, `/reset`, empty and blank lines, `/quit` with a line after it) and the replies' ids from a file | the same chat simulated with the oracles and the transcribed decision | each turn's ids and kept count the same (kept 0, 74, 0 after `/reset`, 72) |
| the recorded chat on rig 1 (below; `p106/docs/tables/chat_rig1_3turn.json`) | the server's own prompts (`__verbose.prompt`), the tokens it kept and fed (`cache_n`, `prompt_n`) | 3 prompts byte for byte; kept 0, 120, 191 and fed 62, 19, 26 as the server |
| Ctrl-C while the chat waits for a line (SIGINT to `conv_desk --lines-int`) | | the wait ends, the next line is read |
| the reply on a terminal (`conv_desk --show`, the style forced on) | the text split at its first `</think>` | the reasoning dimmed, a partial `</thi` held back, then a blank line and the answer with its leading white space skipped |
| controls: control tokens without their text; the reasoning not trimmed; no text reuse; the cache kept on any shared prefix | | each caught |

`check_all.sh` with it: 37 of 37 pass (this code over LA87's commit, the build image; LA91's and LA93's checks, which
touch no chat file, landed after).

### The three-turn chat on rig 1

**The reference** (`results/2026-12-04_chat_loop/ref3.sh` in the private repo): Miner Llama's server as the censuses
run it (the v5 preset without the draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, CUDA graphs off) but without
the launch logger, three requests to `/v1/chat/completions`, each the whole conversation with the earlier replies sent
back with their reasoning, seed 42, `max_tokens` 200, `return_tokens` and `verbose` (the drawn ids, the raw text, the
server's prompt): "Write a short Python function that adds two numbers.", "Now make it add three numbers.", "What
does it return for 1, 2 and 3?". Replies of 59, 53 and 67 tokens, each ending at `<|im_end|>`; `cache_n` 0, 120, 191
and `prompt_n` 62, 19, 26: from the second turn on the server kept every token on its cards and fed only the new ones.

**The port** (`gp10x_chat --chat <first shard> --seed 42 --max-tokens 200`, the three messages and `/quit` piped on
stdin): the model on the nine cards in 268,713 ms, then

| Turn | Prompt | Kept on the cards | Fed | Reply | Miner Llama's |
|---|---|---|---|---|---|
| 1 | 62 tokens | 0 | 62 in 16 passes | 59 tokens, end of turn | 59 of 59 the same |
| 2 | 139 | 120 | 19 in 5 passes | 53 tokens, end of turn | 53 of 53 the same |
| 3 | 217 | 191 | 26 in 7 passes | 67 tokens, end of turn | 67 of 67 the same |

**Every reply token for token Miner Llama's server's**, its text on stdout the server's reasoning and content; exit 0.
First token 5,894, 2,028 and 2,422 ms after the turn's plan, then 322, 316 and 317 ms a token (one run, every copy by
the CPU; not a speed measurement).

**A prompt that does not extend the cache** (`ref5.sh` and `run5.sh`: the same three messages, then a new conversation,
`/reset` in the port, with the first message again and "Now make it subtract instead."): the server kept 0 tokens
for turn 4 and processed its 62 again from position 0, then kept 120 and fed 18 for turn 5; the port kept and fed the
same, its cards as the third turn left them (no start state made again), and **all five replies were Miner Llama's**
(59, 53, 67, 59 and 41 tokens; turn 4's the same as turn 1's on both).

**After a resume** (`research/tools/dry_chat.sh` in the private repo, under the driver, no switch): a holder held the
cards (`--hold`, the state file 39,032,176 bytes of `.data`/`.bss`, 3,642 card-memory mappings), a second process
resumed with `--resume <state> <shard> --chat` and the three messages: the same three replies, Miner Llama's.

**The builds.** The runs above used the build of this code on LA87's commit before it was pushed (md5
`c8407e07ad5844169f0205d1130c6c34`, 12,422 instructions); the generated program and the chat's code are byte for byte
the committed ones. The committed tree (with LA95's lists module and LA87's final seams; `rig/build_chat.sh`, 12,475
instructions, none outside the Celeron's, md5 `f7a95c6349682056b51d2a95d497bb63`) ran the five-turn chat again on rig 1
(2026-12-04 15:06–15:12): the same counts kept and fed, **the same five replies, Miner Llama's**.

**Ctrl-C** (`run_int.sh`): SIGINT 4 s into turn 2 stopped it after 8 tokens ("stopped by Ctrl-C"); turn 3 went on with
the cut reply in the conversation (as a client sends back what it got: 146 tokens kept, 139 + 8 − 1, then 30 fed) and
exit 0 after `/quit`. No reference for a cut turn (the server would see a closed connection).

## Files

| File | What |
|---|---|
| `00-engine/kernels/sm61/gp10x_chat_text.asm` | the text side: the command line, the vocabulary and template, render, tokenize, decode, end of generation (upstream's `host_tokenizer.asm` included unchanged) |
| `p106/tools/launch_census/gen_chat.py` | generates `p106/chat/gp10x_chat.asm` from `gp10x_reply_test.asm` |
| `p106/chat/gp10x_chat_seams.inc` | the seams: the port's start state (LA86), each pass's list from its template (LA85), a record from its template |
| `p106/tools/launch_census/lists_kinds.py`, `p106/lists/lists_kinds.inc` | every template's input kinds, checked on every census pass within reach |
| `p106/chat/chat_desk.asm` | the text side alone, for the checks |
| `p106/tools/launch_census/chat_inputs.py` | census r15's lists' input kinds (`chat_inputs.inc`), which `lists_kinds.py` takes |
| `00-engine/kernels/sm61/gp10x_chat_conv.asm` | the chat's conversation (LA97): the messages and replies, the multi-turn render, the server's split of a reply, its cache decision (text reuse, the hybrid memory's rule), the line reading and Ctrl-C, the streamed display |
| `p106/chat/gp10x_chat_loop.inc` | the chat's loop in the program (LA97): `--chat`, a turn's plan, seed and passes from the first position not kept, the reply's end |
| `p106/chat/conv_desk.asm` | the conversation alone, for the checks (LA97) |
| `p106/rig/build_chat.sh` | the build |
| `p106/tests/chat/` | `check_chat_text.sh`, `chat_text_test.py`, `piece_oracle.cpp`; `check_chat_inputs.sh`, `fake_shards.py`, `chat_tails.py`; `check_chat_resume.sh`, `resume_state.py` (LA94); `check_chat_loop.sh`, `chat_loop_test.py` (LA97) |
