# The tokenizer, as Miner Llama tokenizes: the text split and the BPE merges

**Result (2026-12-03):** with the character classes taken from Miner Llama's own Unicode tables
(`00-engine/kernels/sm61/qwen35_unicode/unicode.inc`, generated), upstream's Qwen3.5 tokenizer splits text into
exactly the pieces Miner Llama's `unicode_regex_split` gives for Flash-Next's pre-tokenizer: every one of the 1,112,064
code points in five probing contexts, 50,000 generated texts and 8,758 texts and lines from two agent-check sessions.
With upstream's own table (Unicode 16.0.0) 4,433 code points split differently.

## Why it matters

A byte-level BPE tokenizer first cuts the text into pieces with a regular expression, then merges bytes within each
piece. Two tokenizers with the same vocabulary and merges but different cuts give different tokens, so the prompt the
cards read differs from Miner Llama's and nothing after it can match. Flash-Next's GGUF declares the `qwen35`
pre-tokenizer: llama.cpp's expression (`src/llama-vocab.cpp`) is Qwen2's with combining marks inside letter runs,
`(?:'[sS]|'[tT]|…)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
which the fork runs through a hand-written splitter (`unicode_regex_split_custom_qwen35`, `src/unicode.cpp`).
Upstream's engine (`00-engine/kernels/sm86/qwen35-moe/host_tokenizer.asm`, `encode_text`) implements the same
expression as a small state machine over six character classes (letter, mark, number, white space, CR/LF, other).

## What differed, and the fix

The state machine agrees with llama.cpp's splitter everywhere; the classes did not. Upstream's table follows Unicode
16.0.0; the fork's `unicode-data.cpp` is older, and the characters Unicode added since (U+0897 ARABIC PEPET,
U+1C89/U+1C8A CYRILLIC TJE, U+A7CB–U+A7DC, the Garay, Gurung Khema, Kirat Rai, Sunuwar, Todhri and other scripts
of Unicode 16) are unassigned to it, so they count as "other": 4,302 letters, 80 numbers and 51 marks in all. A
prompt with one of them would be cut differently.

`p106/tools/gen_unicode_classes.py` builds the table in upstream's format from the fork's own tables (compiled from
`src/unicode.cpp` and `src/unicode-data.cpp`), and the port's builds put `00-engine/kernels/sm61/qwen35_unicode/`
before upstream's directory on NASM's include path, so `host_tokenizer.asm` itself stays as upstream wrote it. When
the fork moves to newer llama.cpp tables, rerunning the generator follows it (the check compares the committed file
with a fresh one).

## Tests (`p106/tests/pretok/check_pretok.sh`, in the build image, with `LLAMA_SRC` = the fork's sources)

The harness includes `host_tokenizer.asm` unchanged and replaces its BPE step with a stub that records each piece;
the oracle calls the fork's `unicode_regex_split` with the `qwen35` expression verbatim.

| Test | Result |
|---|---|
| the committed class table against one freshly generated from the fork's tables | equal |
| every code point (U+0000–U+10FFFF but the surrogates) in five contexts: `a?a`, `1?1`, ` ? `, `?\n`, `.?.` (5,560,320 texts) | all split the same |
| 50,000 generated texts (7.1 MB, 1.66 million pieces): ASCII, contractions, Latin and accents, combining marks, Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai, CJK, kana, Hangul, Unicode spaces, emoji with joiners and variation selectors, other scripts' digits, rare planes, controls, code fragments | all split the same |
| 465 distinct texts from two agent-check sessions (system prompts, tool definitions, file contents, tool results, replies), whole and line by line (8,758 texts) | all split the same |
| upstream's Unicode 16 table, for the record | 4,433 code points split differently |
| control: the oracle with Qwen2's expression (no marks in letter runs) | 15,042 of 20,000 texts differ: the corpus tells the two rules apart |

## The BPE merges (`p106/tests/bpe/check_bpe.sh`)

**Result (2026-12-03):** upstream's merge engine (`shared/tokenizer.asm`, `tok_encode_bpe`) gives llama.cpp's
expected ids for all 47 strings of llama.cpp's own Qwen2 tokenizer test, and the same ids as a transcription of
llama.cpp's merge loop for 20,465 more texts.

Flash-Next's vocabulary is in its first shard, not here; but the fork tokenizes `qwen35` and `qwen2` vocabularies with
the same algorithm (byte-level BPE, plain merges: `ignore_merges` off for both), so llama.cpp's Qwen2 test vocabulary
(`models/ggml-vocab-qwen2.gguf`, 151,936 tokens and 151,387 merges, with the test strings and the ids llama.cpp's test
requires in `.inp`/`.out`) exercises the engine Flash-Next will use. Upstream's engine starts from one token per byte
and merges the leftmost pair of lowest rank until none is left; llama.cpp keeps a queue of pairs ordered by rank, then
by position, which merges in the same order.

`make_vocab.py` writes a vocabulary-only GGUF from the test vocabulary (tokens, merges, token types, plus `<think>` and
`</think>` at the end, which upstream's `tokenizer_init` looks up); the harness loads it through `tokenizer_init` with a
minimal `gg_meta` and sends each piece through `tok_encode_bpe`.

| Test | Result |
|---|---|
| llama.cpp's 47 Qwen2 test strings, cut by the fork's own Qwen2 split, through upstream's engine | all 47 give the expected ids (389 ids) |
| the same strings cut by the `qwen35` split instead, for the record | the same ids (no test string tells the two splits apart) |
| 20,000 generated texts and the 465 agent-check texts, cut by the fork's `qwen35` split, against a direct Python transcription of `llm_tokenizer_bpe_session::tokenize` (one symbol a byte, a rank-then-position queue, stale pairs skipped, byte tokens for symbols outside the vocabulary) | 20,465 the same (759,972 pieces, 1,697,309 ids) |
| control: equal ranks merged rightmost first | refused (6 of 47 differ) |
| control: the first mergeable pair instead of the lowest rank | refused (23 of 47 differ) |

The transcription is not Miner Llama's compiled code; the 47 strings are the exact reference, and the wider set guards
inputs they do not reach (long words, rare scripts, emoji sequences, code).

## Special tokens in a rendered prompt

Miner Llama's server renders the chat template into one string and tokenizes it with special tokens parsed: llama.cpp
first cuts out every control, user-defined and unknown token's text wherever it occurs (longest texts first;
`tokenizer_st_partition`; Qwen's tokens carry no strip attributes), then splits and merges what is left. So a literal
`<|im_end|>` inside a message also becomes the control token. (The fork's template engine does track which parts of
the rendered prompt came from user input, `common_chat_prompt_part::is_input`, but at `2d839da1d` the chat-completion
path joins them, `out_session.prompt().str()` in `tools/server/server-common.cpp`, and tokenizes the string with
`parse_special` on, `tokenize_input_prompts(..., true, true)`.) Upstream has two paths: `encode_raw` cuts out any
`<…>` span (up to 256 bytes) that is a control or user-defined token (and `<think>`/`</think>` always), then encodes the
rest; its chat path encodes message text without that step. **The port must tokenize the whole rendered prompt with
`encode_raw`**, as Miner Llama does, not message by message (a note for the server, row LA42).

| Test (in `check_bpe.sh`; `special_test.py`) | Result |
|---|---|
| 20,000 prompt-like texts (generated text, Qwen3.5's 26 added tokens, near misses such as `<|im_end`, `<<think>>`, `< think>`, `<div>`, a 300-byte span without `>`, tool-call blocks) on the test vocabulary with Qwen3.5's added tokens: `encode_raw` against a transcription of llama.cpp's tokenize (partition, the fork's `qwen35` split, the merge loop) | all the same (56,388 special tokens cut out) |
| for the record: the older test file's typing, its 290 `[PAD<n>]` fillers user-defined | 1,772 of 2,000 differ: `encode_raw` only finds `<…>` tokens; the fork's converter now types such fillers UNUSED, which llama.cpp skips too |

## With Flash-Next's own vocabulary (2026-12-03, `p106/tests/bpe/check_flashnext_tok.sh`)

Flash-Next's vocabulary, read from the first shard of its GGUF (`p106/tools/gguf_header.py` copies a shard's metadata
into a vocabulary-only GGUF without its tensors): 248,320 tokens, 247,587 merges, pre-split `qwen35`, 33 special
tokens (27 control, 6 user-defined: `<tool_call>` 248058, `</tool_call>` 248059, `<tool_response>`, `</tool_response>`,
`<think>` 248068, `</think>` 248069), 243 unused fillers, BOS 248044 `<|endoftext|>`, EOS 248046 `<|im_end|>`. The
maker's Swift GSQ-RCO Q2_0 and the release file (Swift Qwen3.8-Flash-Next Pascal Q2 GGUF) carry the same tokenizer,
array for array.

**Result:** the 334 recorded agent-check requests, rendered with Flash-Next's own chat template, tokenize to
1,956,697 tokens, **token for token** what Miner Llama's own `libllama` (the v5 build, `tok_oracle.cpp`) gives. And
for every one of the 334 requests the token count equals what the real server recorded for that request
(`cache_n + prompt_n` in the two runs' proxy logs): the rendering and the tokenizer agree with the rig end to end.
Control: the Qwen2 test vocabulary with Qwen3.5's added tokens gives different ids on all 334.

## Tokens back to text

The server turns each generated token back into bytes before it streams them and looks for `<think>` and `<tool_call>`
in them. llama.cpp's `token_to_piece` (byte-level BPE): a normal token's text through the byte map
(`llama_decode_text`), a user-defined token's text as it is, a control or unknown token's text only when special text is
asked for (else nothing), an unused entry nothing. Upstream's `decode_token_piece` byte-decodes every token's text.

| Test (`check_bpe.sh`, `decode_test.py`: every token of the test vocabulary with Qwen3.5's added tokens) | Result |
|---|---|
| 151,643 normal tokens | all the same bytes |
| 12 user-defined tokens (`<tool_call>`, `<think>` …: ASCII, so the byte map leaves them as they are) | all the same |
| 14 control tokens | upstream gives their text, llama.cpp nothing unless asked (the server does not ask: an end-of-turn token ends the reply and is not streamed) |
| 290 unused entries | upstream gives their text, llama.cpp nothing |

So the port's server must treat control tokens and unused entries as llama.cpp does: nothing in the reply text (the
end-of-generation check works on the token id, not on its text).

Two things to confirm in Flash-Next's own vocabulary (row LA44): that every control and user-defined token is of the
form `<…>` (else `encode_raw` misses it), and that `<think>` and `</think>` are special tokens there (`encode_raw`
always cuts them out; llama.cpp would not if they were normal tokens). Then the whole tokenizer, token for token, on an
agent-check session's prompts.
