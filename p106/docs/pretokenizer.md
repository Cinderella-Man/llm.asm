# The tokenizer's text split, as Miner Llama splits it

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

Still to check against Miner Llama: the BPE merges and the special tokens with Flash-Next's own vocabulary (the
first shard's metadata, on the rig), and invalid UTF-8 (never in a JSON prompt).
