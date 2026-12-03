# Miner Llama's prompt for a request: the reference renderer (for LA42)

**What (2026-12-03):** `p106/tools/chat_oracle/render_prompt` renders an OpenAI chat-completions request into the
exact prompt text Miner Llama's server builds: the fork's own chat layer (`common/chat.cpp`, its Jinja engine
`common/jinja/`, the chat-format code in `common/parsers/`) compiled as it is, with the inputs the server sets for the
v5 preset (`--jinja --reasoning-format deepseek`) transcribed from `oaicompat_chat_params_parse`
(`tools/server/server-common.cpp`). It is the reference the port's own prompt renderer will be checked against, byte
for byte, once it exists.

Build (`p106/tools/chat_oracle/build.sh`, in the build image, no cmake): `LLAMA_TREE=<the fork's sources> build.sh
<out>`. Use: `render_prompt <template file> <request.json>...` writes each prompt as a 4-byte length and its bytes.
No model is loaded and nothing is tokenized; the template comes from a file.

**Which template:** Flash-Next's template is its GGUF's `tokenizer.chat_template`, not llama.cpp's stock Qwen3.5 one:
the rig's server logs show a system prompt that begins with a reasoning-effort line and past replies with an empty
think block. So the file must come from the first Swift shard (row LA44's step on the rig).

**Smoke test (2026-12-03), with the fork's stock `models/templates/Qwen3.5-4B.jinja` standing in:** all 334
requests of two recorded agent-check sessions render; in 277 of 333 consecutive pairs the later prompt starts with the
earlier one up to its generation prompt (the others start a new session, or the template drops older turns' reasoning,
which the preset's text-reuse switch exists for).

**What it does not cover yet:** the server's handling of a request's `reasoning_effort`, media content and response
formats (none in the agent check), and the reply side (the reasoning split and tool-call parsing), which the same
chat layer provides (`common_chat_parse`) for a later check.
