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
`dma_any`, `gp10x_resume.asm` linked in the reply test's order. LA79's hold and resume are not on this program's
command line yet. `check_all.sh`: all 33 checks pass, the two new ones included.

## Files

| File | What |
|---|---|
| `00-engine/kernels/sm61/gp10x_chat_text.asm` | the text side: the command line, the vocabulary and template, render, tokenize, decode, end of generation (upstream's `host_tokenizer.asm` included unchanged) |
| `p106/tools/launch_census/gen_chat.py` | generates `p106/chat/gp10x_chat.asm` from `gp10x_reply_test.asm` |
| `p106/chat/gp10x_chat_seams.inc` | the two seams |
| `p106/chat/chat_desk.asm` | the text side alone, for the checks |
| `p106/tools/launch_census/chat_inputs.py` | every list's input kinds (`chat_inputs.inc`) |
| `p106/rig/build_chat.sh` | the build |
| `p106/tests/chat/` | `check_chat_text.sh`, `chat_text_test.py`, `piece_oracle.cpp`; `check_chat_inputs.sh`, `fake_shards.py` |
