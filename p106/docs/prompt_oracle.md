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
`reasoning_content`, `tool_calls`) as JSON. No model is loaded and nothing is tokenized; the template comes from a
file.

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

**What it does not cover yet:** the server's handling of a request's `reasoning_effort`, media content and response
formats (none in the agent check), and streaming (partial parses while the reply grows).
