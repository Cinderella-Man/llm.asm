#!/usr/bin/env bash
# LA27's reference: the tool-call grammar Miner Llama v5's server builds for the agent check's four tools. The fork's
# own chat layer (render_prompt --grammar, with Flash-Next's special tokens) must give, for a request with the agent
# check's tool schemas, byte for byte the grammar the v5 server logged on a rig (C1080 in `llms-on-crypto-mining-rigs`,
# flash_next_agent_tools.gbnf); not lazy, no triggers. Controls: without the special tokens, and with <tool_call> one
# id off, it must differ.
#   LLAMA_TREE=<the fork's sources> CHAT_TEMPLATE=<a Qwen3.5 chat template> p106/tests/grammar/check_grammar_oracle.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
d=p106/tests/grammar
p106/tools/chat_oracle/build.sh "$tmp/render_prompt" > "$tmp/build.log" 2>&1 || { echo "FAIL  the oracle's build"; tail "$tmp/build.log"; exit 1; }
grammar() { # <out> [specials]
    local out=$1; shift
    "$tmp/render_prompt" --grammar "$@" "$CHAT_TEMPLATE" "$d/agent_tools_request.json" > "$tmp/$out.json" || return 1
    python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1])); open(sys.argv[2], "w").write(r["grammar"]); print(r["grammar_lazy"], len(r["grammar_triggers"]), ",".join(r["preserved_tokens"]))' \
        "$tmp/$out.json" "$tmp/$out.gbnf"
}
info=$(grammar tok --specials p106/tools/chat_oracle/qwen35_specials.tsv) || { echo "FAIL  the oracle did not run"; exit 1; }
if cmp -s "$tmp/tok.gbnf" "$d/flash_next_agent_tools.gbnf"; then
    echo "ok    the grammar equals the v5 server's, byte for byte ($(wc -c < "$tmp/tok.gbnf") bytes, md5 $(md5sum < "$tmp/tok.gbnf" | cut -c1-8))"
else
    echo "FAIL  the grammar differs from the v5 server's:"; diff "$tmp/tok.gbnf" "$d/flash_next_agent_tools.gbnf" | head; fail=1
fi
[ "$info" = "False 0 <tool_call>,</tool_call>,<think>,</think>" ] \
    && echo "ok    not lazy, no triggers, preserved tokens <tool_call> </tool_call> <think> </think>" \
    || { echo "FAIL  lazy / triggers / preserved: $info"; fail=1; }
grammar text > /dev/null
cmp -s "$tmp/text.gbnf" "$d/flash_next_agent_tools.gbnf" \
    && { echo "FAIL  the control without special tokens gave the same grammar"; fail=1; } \
    || echo "control (no special tokens): differs, as it must ($(grep -c '' "$tmp/text.gbnf") rules spelling <tool_call> as text)"
sed 's/^248058\t/248057\t/' p106/tools/chat_oracle/qwen35_specials.tsv > "$tmp/off.tsv"
grammar off --specials "$tmp/off.tsv" > /dev/null
cmp -s "$tmp/off.gbnf" "$d/flash_next_agent_tools.gbnf" \
    && { echo "FAIL  the control with <tool_call> one id off gave the same grammar"; fail=1; } \
    || echo "control (<tool_call> as 248057): differs, as it must"
rm -rf "$tmp"
[ $fail = 0 ] && echo "grammar_oracle: PASS" || { echo "grammar_oracle: FAIL"; exit 1; }
