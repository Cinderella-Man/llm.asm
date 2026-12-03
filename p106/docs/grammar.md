# The tool-call grammar: what Miner Llama v5 builds and how it applies it (LA27's reference)

**What (2026-12-03):** for a request with tools, Miner Llama's server (fork `2d839da1d`, the v5 build) gets a GBNF
grammar from its chat layer and hands it to the sampler, which checks every generated token against it. The port has
to do the same to give the same replies. This note pins down what the grammar is for the agent check's requests, how
the v5 sampler applies it, how often it bites, and what the port needs. The reference is the fork's own chat layer:
`p106/tools/chat_oracle/render_prompt --grammar` ([prompt_oracle.md](prompt_oracle.md)) prints, per request, what
the chat layer hands the sampler.

## The grammar for the agent check's tools

All 334 requests of two recorded agent-check sessions give one and the same grammar: 3,949 bytes, 55 rules
([flash_next_agent_tools.gbnf](../tests/grammar/flash_next_agent_tools.gbnf)). It is the grammar the v5 server
itself logged on a rig, byte for byte (registry row C1080 of the public `llms-on-crypto-mining-rigs` repo,
`docs/data/2026-11-26_c1080_grammar_start/grammar_land3.gbnf`).

- **It is not lazy and has no triggers**, and the server feeds it the generation prompt's tokens first
  (`<|im_start|>assistant\n<think>\n`: a tool-call grammar is "prefilled", `common_grammar_needs_prefill`). Its
  laziness is inside it: `root ::= trigger`, `trigger ::= | <[248058]> tool-calls-rest | !<[248058]> trigger`: any
  token but `<tool_call>` (id 248058) keeps scanning, `<tool_call>` starts a call, and the grammar may end anywhere
  in between.
- **It is token-aware:** `<[248058]>` is a token, `!<[248058]>` any token but it, `<[248058-248059]>` a range of
  tokens. The chat layer writes these when the vocabulary has `<tool_call>` and `</tool_call>` as single special
  tokens (it reads the vocabulary's control and user-defined tokens, `common_peg_tokens`); without them it spells
  the tags as text (65 rules of character automata). So the oracle takes the special tokens: `--specials
  p106/tools/chat_oracle/qwen35_specials.tsv`, Flash-Next's 33 control and user-defined tokens read from its GGUF
  (first inferred from Qwen3's order; the real list, read 08:07, confirmed the two tool-call ids, typed the
  fill-in-the-middle tokens control and added 7 audio and speech tokens; the grammar is the same with either, and
  with the stock or Flash-Next's own template).
- **A call:** `<tool_call>`, a newline, one of `<function=read>`, `bash`, `edit`, `write` with their
  `<parameter=…>` blocks (required ones first, in the schema's order; numbers as JSON numbers; `edit`'s `edits` as
  a JSON array of `{"oldText": …, "newText": …}`; strings up to `\n</parameter>`, the `until-32` automaton, which also
  lets the two tool-call tokens through), `</function>`, `</tool_call>`; more calls may follow.
- **It depends only on the tools' names and parameter schemas:** a request with the same schemas, other descriptions
  and a one-line conversation gives the same grammar ([agent_tools_request.json](../tests/grammar/agent_tools_request.json),
  public).

## How the v5 sampler applies it (`common/sampling.cpp` at `2d839da1d`)

- No reasoning-budget sampler is made (the budget is unlimited, the grammar is not lazy, no reasoning control), so
  the grammar applies to every generated token, the reasoning included.
- The card's sampler draws the token; the host checks that one token against the grammar
  (`common_sampler_grammar_accepts`: the grammar's apply on a one-entry candidate list). If the grammar refuses it,
  the host masks the full row by the grammar and samples again, after taking the random draw the refused token used
  (`common_sampler_commit_draw`), so the resample gets a draw of its own. An accepted token advances the grammar's
  stacks (`llama_sampler_accept`). Drafted tokens go through the same check in the verify pass
  (`common_sampler_sample_and_accept_n`).

## How often it bites

- **Before the first `<tool_call>` it holds back no text** (C1080 in `llms-on-crypto-mining-rigs`): at every step it leaves out the same 407
  of the vocabulary's 248,320 tokens (163 bytes that cannot start a UTF-8 character, NUL, 243 ids with no text), and
  right after the first bytes of a split character only the bytes that finish it. Greedy replies with and without it
  are the same.
- **In the agent check:** Flash-Next's run of 2026-11-30 (`docs/data/2026-11-30_r247_flash_ratio045_agent` in `llms-on-crypto-mining-rigs`, rig 1; counted from its server's per-reply timings) checked 146,305 tokens and refused 3
  (three replies, one each); the 2026-11-30 run on the b12723 candidate (`docs/data/2026-11-30_c1118_flash_agent_b12723`) checked 25,674 and refused none. So the full-row resample is about one token
  in 50,000; the one-token check runs on every token.

## What the port needs

1. **The grammar text from the request** (the port's request layer, LA42): exactly what the chat layer builds; the
   oracle is the reference, `tests/grammar/check_grammar_oracle.sh` holds it to the server's.
2. **A GBNF engine with llama.cpp's semantics:** the parser (rules, alternatives, literals, character classes and
   ranges, `{m,n}` repetition, token references `<[id]>`, `!<[id]>`, ranges and lists) into llama-grammar's element
   arrays (`LLAMA_GRETYPE_*`, 12 kinds), and the matcher: the stacks, advance by code point with partial UTF-8 across
   tokens, token elements matched by id, end-of-generation tokens allowed only when a stack is empty.
3. **The sampler's use of it:** the prefill, the one-token check after the card's draw, the full-row mask and host
   resample on a refusal (every token's text, 248,320 of them), the draw taken for the refused token.

## The port's parser (2026-12-03)

`00-engine/kernels/sm61/gp10x_gbnf.asm`, `gbnf_parse`: a line-by-line port of the fork's `llama_grammar_parser`
(`src/llama-grammar.cpp` at `2d839da1d`) into tables the caller gives (elements, rules, symbols, names, two work
areas). Same rule ids (names in order of first appearance, then the synthesized `<rule>_<id>` rules for groups and
repetitions), same elements, the same rewrite of `*`, `+`, `?`, `{m,n}`, the same limits (2,000 repetitions, 256
nested groups) and the same texts refused; on a refusal it says where. Not ported: tokens written as text
(`<think>`), which need the vocabulary and which the fork also refuses without one. 883 instructions, none the
Celeron lacks.

**Test:** `tests/gbnf/check_gbnf.sh` (in the suite, input `LLAMA_TREE` with `src/llama-grammar.cpp`): the port
against the fork's parser compiled as it is (`gbnf_oracle.cpp`) on the agent check's grammar (token-aware and as
text), llama.cpp's eight sample grammars, 4,000 random grammars from every construct of the format and 2,000 random
edits of the given files: 6,010 texts, 1,723 accepted by both with all 81,055 rules equal element for element, 4,287
refused by both. Three planted mistakes (a class's second character typed CHAR, `x*`'s rule referring to the wrong
rule, a group's repetition count taken from 0 symbols) are each caught. **PASS** (06:33). **What did not work at
first:** the first run refused the agent check's grammar: new synthesized names were all recorded at offset 0 of the
name table (a register the symbol lookup reuses), so names collided; the lookup's registers are now kept apart.

## The start-up (2026-12-03)

`gbnf_init` (same file) does what the fork's `llama_grammar_init_impl` does before its first stacks: requires a rule
named `root`, then **left-factors** the rules as the fork does (`llama_grammar_left_factor`, which upstream llama.cpp
does not have: a rule of four or more alternates sharing a first part, directly or through single-alternate rules
they name, becomes that part followed by a new rule of the rests; never ending the part inside a character class;
new rules do not follow references; repeated until nothing changes), then refuses a rule that can reach itself
before any character (`llama_grammar_detect_left_recursion`, with its 256-level limit).

**Test:** `check_gbnf.sh` again, now also after the start-up: the oracle includes the fork's `llama-grammar.cpp`
whole and runs `llama_grammar_init_impl`'s own steps up to its first stacks. 6,010 texts: 1,127 accepted by both with
all 46,807 rules equal (181 of them left-factored), 4,883 refused by both (454 of those parse but are refused at
start-up). Two more planted mistakes are caught: left factoring that follows references in its own new rules, and
left recursion through a rule that may be empty going unseen. **PASS** (06:44). **What did not work at first:** the
fork's full `llama_grammar_init_impl` runs out of memory on 2 of the 6,010 random grammars (`std::bad_alloc` under a
1.5 GiB cap; it also builds the first stacks), so the oracle stops where the port stops, and the driver now caps
memory and leaves out, with a count, any text the fork's own code cannot finish; the first two-level generator was
missing, so the "references in new rules" mistake passed until grammars with two levels of shared first parts were
added.

## The first stacks (2026-12-03)

`gbnf_stacks` (same file) builds the grammar's stacks before the first character as `llama_grammar_init_impl` does:
for each alternate of `root` a stack holding its first element (none if the alternate is empty), expanded by a port of
`llama_grammar_advance_stack` (a rule reference replaced by each of the rule's alternates, the element after the
reference kept below; stacks already expanded skipped; each final stack, ending at a character or token element or
empty, kept once). A stack is a list of (rule, offset) pairs rather than the fork's element pointers, which name the
same elements; the set of stacks, not their order, decides what the grammar accepts, so they are compared as a set.

**Test:** `check_gbnf.sh --stacks` mode: 6,010 texts, 1,081 accepted with every rule and all 2,307 first stacks the
same as the fork's (its own `llama_grammar_advance_stack` on its own rules), 4,929 refused by both; a planted mistake
(a stack losing the element after a reference) is caught. **PASS** (06:47).

## Taking text (2026-12-03)

`gbnf_accept_str` (same file) is the character half of the matcher, as the fork's `llama_grammar_accept_str`: the text
decoded as `llama_grammar_decode_utf8` does it (a character split across pieces is continued from the saved state; an
invalid byte anywhere means no character of that piece is taken and the state becomes "invalid"; continuation bytes
inside a new character are not checked, as in the fork), then each character taken by every stack
(`llama_grammar_accept` / `llama_grammar_match_char`: ranges, alternatives, negated classes, `.`; a stack topped by a
token element is dropped), each result advanced as above; no stack left is a refusal.

**Test:** `check_gbnf.sh --accept`: each test is a grammar and a text cut into up to four pieces at random bytes (so
cuts fall inside multi-byte characters), made of the grammar's own literals, other characters, multi-byte characters
cut short and invalid bytes; the fork's `llama_grammar_accept_str` takes the pieces in turn on its own rules and
stacks. 5,010 tests: 815 with the text taken and all 7,769 resulting stacks and the split-character state equal,
4,194 refused by both; one test is left out because the fork's own code does not finish it within 2 GiB and 20 s.
Two planted mistakes are caught (a range's low end left out; a split character finished one byte early), eight in
all. **PASS** (07:01). **What did not work at first:** with one piece per test the split-character path was never
used, so the second mistake passed until texts were cut into pieces.

## Taking tokens (2026-12-03)

`gbnf_accept_token` (same file) is the token half, as the fork's `llama_grammar_accept_token`: a token whose text
breaks a split character is refused; a stack topped by a token element takes the token if its id matches (an id, a
range, a list; `!<[...]>` the reverse); any other stack takes the token's characters one by one, on its own, unless
the token is **opaque**, one the grammar names anywhere (`llama_grammar_opaque_tokens`: every id a token element
names, sorted and merged into ranges, computed with the first stacks); the results, each once, are the new stacks.
So `<tool_call>` (248058) can never be spelled out by text pieces in the agent check's grammar, only taken as itself.

**Test:** `check_gbnf.sh --tokens`: each test is a grammar and a token sequence (`<id> <text in hex>` lines): for
random grammars, tokens they name (their range ends and just past them) and others carrying the grammar's literals;
for the agent check's grammar, mostly real replies with tool calls cut into random text tokens, `<tool_call>` and
`</tool_call>` as their own tokens, sometimes inside an argument (where the grammar allows them), as text, out of
place, or cut short. The fork's `llama_grammar_accept_token` takes them in turn with its opaque ranges. 5,010 tests:
645 taken with all 1,887 stacks and the split state equal, 4,365 refused by both. Two planted mistakes caught (opaque
tokens taken as text; a token range's high end left out), ten in all. 2,008 instructions, none the Celeron lacks.
**PASS** (07:26). **What did not work at first:** random token sequences never reached inside a tool call, so both
planted mistakes passed until the directed tool-call sequences and range ends were added.

## A split character against a class (2026-12-03)

`gbnf_match_partial` (same file) answers what the mask asks at the end of a token that stops inside a character: can
some way of finishing it match this class (`llama_grammar_match_partial_char`: an invalid state or an overlong 2-byte
start never matches; the code points it could become, low to high, against each character and range; `.` anything).
**Test:** `check_gbnf.sh --partial`: every class start of 613 grammars (265,672) against 20 split states (invalid,
overlong, the starts and middles of real 2-, 3- and 4-byte characters), each answer the same as the fork's own static
function; a planted mistake (the overlong start let through) caught, eleven in all. **PASS** (07:31).

**A larger run (07:45), seed 101, 12,000 random and edited grammars per mode:** parsing, start-up, first stacks,
taking text, taking tokens and split characters all agree (up to 14,010 tests a mode; 1,004,289 class starts in the
last). Left out and counted: up to 4 tests a mode that the fork's own code does not finish within 2 GiB and 20 s, and
1 (`item{2000}` taken as tokens) where the port's fixed stack pool fills: a new stack copies its whole parent, so
stacks thousands deep cost memory quadratically. The fork's vectors do the same within its memory; the port's engine
needs shared stacks (each stack a link to its parent) before long repetitions are safe (QUEUES LA36).

## The full-row mask (2026-12-03)

`gbnf_mask` (same file) is `llama_grammar_apply_impl` over the whole vocabulary: an end-of-generation token
(Flash-Next has five: `<|endoftext|>`, `<|im_end|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`) is refused unless
some stack is empty; a token with no text or whose text starts with a NUL byte (244 in Flash-Next's vocabulary) is
refused; every other token's text is decoded from the grammar's split-character state, and the port of
`llama_grammar_reject_candidates` decides: a level per code point, each stack narrowing the refusals of the one before
(a token stack takes a token by id, or after characters only if they used it all; an opaque token is never taken as
text; a token ending inside a character passes if finishing it could match). The one-token check after the card's
draw is the same function on one candidate. A token's text is what the grammar sees: Miner Llama's
`llama_token_to_piece` with special tokens spelled out.

**Test:** `tests/gbnf/check_mask.sh` against Miner Llama's grammar sampler itself (`mask_oracle.cpp`: the v5 build's
`libllama`, `llama_sampler_init_grammar`, `llama_sampler_apply` over the whole row, `llama_sampler_accept`, as the
server drives it) with Flash-Next's own vocabulary: at every step the number of refused tokens and a hash of which.
Cases: the agent check's grammar on recorded replies (the generation prompt, reasoning, content, tool calls in the
Qwen3-Coder layout, `<|im_end|>`), every text tokenized by Miner Llama's tokenizer, and random grammars on texts of
their own literals. 620 cases, 4,180 full-row masks over all 248,320 tokens the same step by step, 89 cases ending at a
token both refuse; four planted mistakes caught (end of generation allowed without an empty stack, a token stack taking
a token after characters took part of it, a split character not checked against the class, opaque tokens taken as
text). At the start of a reply the mask refuses 407 tokens, the number counted on the rig's server (registry row C1080 of `llms-on-crypto-mining-rigs`); 2,583
instructions, none the Celeron lacks. **PASS** (08:31).

Also on the quant machine (08:12): 212 cases (12 replies, 200 random grammars), 2,017 masks the same; and with a new
seed (08:54): 310 cases, 1,736 masks the same. **A larger run was stopped** (60 replies of up to 400 tokens, 2,000
random grammars, 08:25–08:53): Miner Llama's own sampler spent 28 minutes on one chunk of random grammars without
finishing (the stack blow-up the soak also met), and the driver ran the fork's side of every chunk before the port's,
so it compared nothing. The driver now gives each chunk 300 s and each case 60 s, and leaves out, counted, a case the
fork's sampler does not finish.

Left for LA27: the sampler's use (the generation prompt fed first, the one-token check after the card's draw, the
full-row mask and host resample with its own draw), and shared stacks (LA36).

**Test (the reference):** `tests/grammar/check_grammar_oracle.sh` (in `check_all.sh`, inputs `LLAMA_TREE` and `CHAT_TEMPLATE`): the
oracle's grammar for the public request equals the v5 server's byte for byte, not lazy, no triggers, preserved tokens
`<tool_call>` `</tool_call>` `<think>` `</think>`; controls: without the special tokens, and with `<tool_call>` one id
off, it differs. **PASS** (2026-12-03 06:11).
