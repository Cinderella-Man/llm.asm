# Text in, text out: gp10x_chat (LA87, with LA80)

`gp10x_chat` answers a typed message on the nine cards. The message is rendered with Flash-Next's chat template and
tokenized exactly as Miner Llama's server does it. The prompt is fed to the cards 4 tokens a pass, then the reply 1
token a pass, each pass fed the token card 8 drew in the pass before. Each drawn token's text is written out as it
comes. Every pass's inputs are made by the port's own code at run time, the prompt's included (LA80). Until now the
prompt's inputs were files written at the desk, as [reply.md](reply.md) describes.

Built and checked at the desk (2026-12-04); the rig run is a later row.

## Use

```
gp10x_chat <first GGUF shard> <start state> "<message>" [--seed N] [--max-tokens N]
```

- **stdout:** the reply's text alone, each token's text written as the token is drawn, then a newline.
- **stderr:** the plan (prompt tokens, passes, seed), the load and start times, the reply's token ids, why the reply
  stopped and the times (the prompt's passes to the first token, then per reply token).
- **When the reply stops:** at an end-of-generation token (not written), at `--max-tokens`, or where the pass lists
  end. `--max-tokens` counts every drawn token, as the server's `max_tokens` does: census r15's 24th token is drawn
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

For the chat after the switch, `--hold` and `--resume` split a run in two (see "The hold and the resume" below):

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

Each list's inputs go where that list's census pass uploaded them, each of its kind. `chat_inputs.py` finds the kinds
of the prompt's three lists from `prompt_inputs.py`'s files, in every pass that runs the list (the reply's two lists
already had theirs). On census r15 every input has exactly one kind:

| List | Inputs | Kinds |
|---|---|---|
| first, middle, last pass | card 0: 9; cards 1 to 7: 7; card 8: 7, 7, 9 | embeddings and n-gram rows (card 0), positions, cache rows twice, pool ranges, the pool tables' update, the state slot's two zero words (constant) |
| last pass, card 8 | + 2 | the sampler's integer 3 (constant for a 4-token pass) and the sampler's draw |

### Checks (`p106/tests/chat/check_chat_inputs.sh`, in `check_all.sh` as `chat_inputs`)

The whole program is built for census r15 (`rig/build_chat.sh`) and run in its `--inputs` mode on r15's message, with
Miner Llama's reply ids standing in for the draws. The shards are sparse stand-ins (`fake_shards.py`). They hold the
real first bytes and, at the real offsets, the rows `fetch_rows.py` read from the real shards on the rig. A row
fetched for any other id reads as zeros and would fail the compare.

| Test | Reference | Result |
|---|---|---|
| the prompt: 16 passes, nine cards, every input, made from the program's own tokens | `prompt_inputs.py`'s files, made fresh from the census's uploads | 1,042 of 1,042 card-inputs (1,796,872 bytes) byte for byte |
| the reply: 23 passes, nine cards | Miner Llama's uploads of each reply pass (`reply_check.py`) | 207 of 207 card-passes byte for byte |
| control: seed 43 | | caught: only the last pass's draw on card 8 differs |

**Left for the rig run** (the real shards are only on the rigs):
- the tokenizer and the template from the real first shard (the same header bytes as the copies used here);
- the rows read from the real shard files at the real offsets: `--inputs` on the rig for r15's message, compared with
  the desk's files (md5 list in the private repo);
- the whole answer: r15's message must give r15's 24 tokens.

## The seams (`p106/chat/gp10x_chat_seams.inc`)

Two calls, each with today's behaviour, for the rows that replace them:

| Seam | Today | Replaced by |
|---|---|---|
| `start_state` (each buffer of a card before the prompt) and `start_tables` (the host's copy of the pool tables before the prompt) | census r15's window-1 "before" dumps, read from the state folder; the census's server warm-up passes replayed | LA86: the port's own start, no file of Miner Llama's run |
| `pass_list` (the list for a pass's shape and position, on a card, and its address moves) | census r15's recorded lists: 4-token passes at positions 0 to 60 (first, middle and last pass's lists; LA76's moves where the census ran the list at that pass), 1-token passes up to position 86 (the reply's first pass's list, then the later passes') | LA85: lists made at run time for any shape and position |

**What this allows today.** The prompt must be a multiple of 4 tokens and at most 64. The system part and the
markers are 51 tokens, so the message must tokenize to 1, 5, 9 or 13 tokens. The reply can then run up to position 87
(88 minus the prompt's tokens). A prompt outside that stops before any card is touched, with the reason. For r15's own
prompt the moves make every buffer follow Miner Llama's, as in the reply test. For a shorter prompt the last pass's list
reads the input copy and hop slot it was recorded with, which is correct but may not be the copy Miner Llama would use.

## Built (the build image)

`rig/build_chat.sh` with census r15's lists and LA76's include, the router in cuBLAS's order (`--cublas-router`):
44 cubins, 110 kernels, 10,454 instructions, none outside the Celeron's (check_isa, Kaby Lake); 7,012,616 bytes, md5
`f5ed083c91930f2e9719b28b5cc587e2` (stripped `c8e4323d100f2bbd073c04ebff2afdd2`; a build's md5 changes with its temporary folder's name, kept in the symbol table).
No list reads a file of the census: the build refuses otherwise, and so does the program. The card code is the reply
test's as LA79 left it ([resume.md](resume.md)): launch slots and command buffers in card memory, copies through
`dma_any`, `gp10x_resume.asm` linked in the reply test's order. LA79's hold and resume were not on this program's
command line yet (they are since LA94, below). `check_all.sh`: all 33 checks pass, the two new ones included.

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
- **A message refused after the resume** (not UTF-8, a prompt that is not 4k tokens or over 64 tokens today) stops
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
| the run after the resume, r15's message, `--max-tokens 24 --seed 42` | the plan "prompt 64 tokens, 16 passes of 4; seed 42; at most 24 reply tokens" on stderr, nothing on stdout, no hold (the planted state file not written), on to the input code's step (it stops there: the shard folder has no third shard) |
| options before the message (`--seed 7`) | seed 7, no token limit |
| a message refused after the resume (53 tokens) | stopped by the plan, before the input code |
| `--hold` with a shard and a start state | no message taken, on to the setup (it stops at step 1 here: no driver), no state written |
| wrong argument counts (5 kinds) | the usage, nothing written |
| control: a state of another build (its hash) | refused at the resume's step 2 |
| control: a file that is not a state | refused at step 1 |

`check_all.sh` with it: 35 of 35 pass.

### The dry run under the driver (rig 1, 2026-12-04 12:15–12:22)

As LA79's dry run: the holder and the resumed process on the same nine cards, both under NVIDIA's driver, no switch.
The binary is `rig/build_chat.sh` with census r15's lists, LA76's include and `--cublas-router` (44 cubins, 110
kernels, 10,571 instructions, none outside the Celeron's; 7,013,808 bytes, md5 `abbc9ae9d47066517bd58abaf423fdf1`).
Start state: census r15's window-1 dumps (the `start_state` seam as it stands today).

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

## Files

| File | What |
|---|---|
| `00-engine/kernels/sm61/gp10x_chat_text.asm` | the text side: the command line, the vocabulary and template, render, tokenize, decode, end of generation (upstream's `host_tokenizer.asm` included unchanged) |
| `p106/tools/launch_census/gen_chat.py` | generates `p106/chat/gp10x_chat.asm` from `gp10x_reply_test.asm` |
| `p106/chat/gp10x_chat_seams.inc` | the two seams |
| `p106/chat/chat_desk.asm` | the text side alone, for the checks |
| `p106/tools/launch_census/chat_inputs.py` | every list's input kinds (`chat_inputs.inc`) |
| `p106/rig/build_chat.sh` | the build |
| `p106/tests/chat/` | `check_chat_text.sh`, `chat_text_test.py`, `piece_oracle.cpp`; `check_chat_inputs.sh`, `fake_shards.py`; `check_chat_resume.sh`, `resume_state.py` (LA94) |
