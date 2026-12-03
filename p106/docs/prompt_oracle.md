# Miner Llama's prompt for a request: the reference renderer (for LA42)

**What (2026-12-03):** `p106/tools/chat_oracle/render_prompt` renders an OpenAI chat-completions request into the
exact prompt text Miner Llama's server builds: the fork's own chat layer (`common/chat.cpp`, its Jinja engine
`common/jinja/`, the chat-format code in `common/parsers/`) compiled as it is, with the inputs the server sets for the
v5 preset (`--jinja --reasoning-format deepseek`) transcribed from `oaicompat_chat_params_parse`
(`tools/server/server-common.cpp`). It is the reference the port's own prompt renderer will be checked against, byte
for byte, once it exists.

Build (`p106/tools/chat_oracle/build.sh`, in the build image, no cmake): `LLAMA_TREE=<the fork's sources> build.sh
<out>`. Use: `render_prompt <template file> <request.json>...` writes each prompt as a 4-byte length and its bytes;
`render_prompt --parse <template file> <request.json> <reply.txt>` splits a generated reply as the server does, with
that request's parser (the format and PEG parser the template gives), and prints the OpenAI message (`content`,
`reasoning_content`, `tool_calls`) as JSON. `render_prompt --grammar [--specials <tsv>] <template file>
<request.json>...` prints what the chat layer hands the sampler (the tool-call grammar, laziness, triggers, preserved
tokens): [grammar.md](grammar.md). No model is loaded and nothing is tokenized; the template comes from a file.

**Flash-Next's own template (2026-12-03):** read from the release file's first shard (8,952 bytes). All 334 recorded
requests render with it; their system prompt begins with the reasoning-effort line ("Reasoning effort is set to
xhigh. …"), none equals the stock template's, and 277 of 333 consecutive prompts extend the earlier one up to its
generation prompt, as with the stock one. Tokenized, every prompt has exactly the token count the real server recorded
for that request ([pretokenizer.md](pretokenizer.md), "With Flash-Next's own vocabulary"). The template file is the
model's, so it stays out of this repository; `CHAT_TEMPLATE` points the checks at it.

**Which template:** Flash-Next's template is its GGUF's `tokenizer.chat_template`, not llama.cpp's stock Qwen3.5 one:
the rig's server logs show a system prompt that begins with a reasoning-effort line and past replies with an empty
think block. So the file must come from the first Swift shard (row LA44's step on the rig).

**Smoke test (2026-12-03), with the fork's stock `models/templates/Qwen3.5-4B.jinja` standing in:** all 334
requests of two recorded agent-check sessions render; in 277 of 333 consecutive pairs the later prompt starts with the
earlier one up to its generation prompt (the others start a new session, or the template drops older turns' reasoning,
which the preset's text-reuse switch exists for).

**The reply side, smoke test (2026-12-03):** for each of the 334 recorded replies (the server's split: reasoning,
content, tool calls with their arguments), the raw text rebuilt in the Qwen3-Coder layout (`reasoning</think>`,
content, `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`) parses back, with the stock
template's parser, to the recorded content, reasoning and tool calls in all 334 (whitespace at the ends aside). That
pins the reply format the port's parser must read; the rebuilt raw text is mine, so the exact whitespace the model
emits is for the rig's raw outputs to confirm.

**What the agent check sends (the port's server must take exactly this):** every request of the two recorded
sessions has `model`, `messages`, `tools`, `stream: true` with `stream_options: {"include_usage": true}`,
`max_tokens: 32768` and the preset's own sampling (`temperature 1`, `top_p 0.95`, `top_k 20`, `min_p 0`), and no
`seed`, so Miner Llama draws a random seed per request: a token-for-token comparison with the port needs a seed added
to the requests on both sides. Messages: one system, user turns, assistant turns sent back with their
`reasoning_content` and `tool_calls` (which the template renders into later prompts), and tool results with
`tool_call_id`.

**What the agent check reads back** (`bench/agent_check/common.py`, `StreamStats`, in the public repo): from each
streamed chunk, `choices[].delta.reasoning_content`, `.content` and `.tool_calls` (by `index`, the function's name and
arguments arriving in pieces), `finish_reason`, `usage`, and llama.cpp's own `timings` object (`prompt_n`, `prompt_ms`,
`cache_n`, `predicted_n`, `predicted_ms`), which its tables are built from (prompt tokens, re-read tokens, time to
first token, generation speed). The port's server must send `timings` with those fields, or the agent check's tables
lose their columns.

**Upstream's server against that (2026-12-03, `p106/tests/server/probe_upstream_server.py`, run with its mock
engine, which echoes the rendered prompt):**

| Request part | Upstream's server |
|---|---|
| the preset's sampling fields, streaming with usage, a system message, past `reasoning_content`, `tools`, past `tool_calls` | accepted |
| `max_tokens` 32,768 (the agent check's) | refused: its limit is 2,048 |
| a tool result (role `tool`, `tool_call_id`) | refused |
| a body of 64 KiB or more | refused (413); the agent check's requests reach 85 KB (median 16.5 KB, 7 of 334 over 64 KiB), and long sessions at 131,072 tokens of context grow far past that |
| the tool definitions, past tool calls, past reasoning | accepted but not in the prompt |
| the generation prompt | ends `<think>\n\n</think>\n\n` (a non-thinking reply); Miner Llama's leaves the think block open for the model |

So the port's server is upstream's HTTP and streaming machinery with a new request layer: the tool role and fields,
larger limits, and Flash-Next's own template rendered as the oracle renders it. All 334 recorded requests are refused
by upstream's server as it stands (327 with 400, 7 with 413).

**What it does not cover yet:** the server's handling of a request's `reasoning_effort`, media content and response
formats (none in the agent check), and streaming (partial parses while the reply grows).
