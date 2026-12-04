#!/usr/bin/env bash
# gp10x_chat's text side at the desk (LA87; gp10x_chat_text.asm through chat_desk): the message rendered with
# Flash-Next's chat template byte for byte as Miner Llama's server renders it, tokenized id for id as its tokenizer, and
# every token decoded as its stream sends it (llama_token_to_piece, special off) with the same end-of-generation ids.
#   - census r15: the port's prompt, ids and reply text against the server's own (prompt_template.json from
#     /apply-template, prompt_tokens.json, the reply's 24 ids decoded against reply.json's text);
#   - census r18a/b/c (LA84's table in the repository): the same for three more requests (a 999-token prompt with code;
#     one that ends at the end of turn), the replies split at </think> as the server's reasoning and content;
#   - messages (chat_text_test.py): a hand-written set, the recorded agent-check bodies' user and tool texts, generated
#     ones: render_prompt (the fork's chat layer) and tok_oracle (the v5 build's libllama) against the port;
#   - the whole vocabulary: every token's piece and end-of-generation flag against piece_oracle (libllama);
#   - recorded agent-check replies decoded back to their text;
#   - controls: three deliberate mistakes in gp10x_chat_text.asm must each be caught.
# In the build image:
#   FLASHNEXT_VOCAB=<vocabulary-only gguf, Flash-Next's first shard's header> CHAT_TEMPLATE=<Flash-Next's template>
#   CHAT_ORACLE=<render_prompt> MASK_ORACLE_DIR=<tok_oracle and the v5 build's CPU libllama/libggml*.so.1>
#   LLAMA_TREE=<the fork's sources: include/llama.h, ggml/include> [CHAT_R15=<census r15's prompt_template.json,
#   prompt_tokens.json, reply.json, reply_ml.json>] [AGENT_BODIES=<recorded agent-check bodies .gz, comma-separated>]
#   p106/tests/chat/check_chat_text.sh [generated messages: 300]
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
d=p106/tests/chat
V="$FLASHNEXT_VOCAB"
export LD_LIBRARY_PATH="$MASK_ORACLE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
inc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
build() {   # build <text module source> <out binary>
    nasm -f elf64 -Werror $inc -o "$tmp/t.o" "$1" && nasm -f elf64 -Werror $inc -o "$tmp/tok.o" shared/tokenizer.asm \
        && nasm -f elf64 -Werror -o "$tmp/d.o" p106/chat/chat_desk.asm && ld -static -nostdlib -o "$2" "$tmp/d.o" "$tmp/t.o" "$tmp/tok.o"
}
build 00-engine/kernels/sm61/gp10x_chat_text.asm "$tmp/chat_desk" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/chat_desk" | head -n 1
g++ -O2 -std=c++17 -w -I "$LLAMA_TREE/include" -I "$LLAMA_TREE/ggml/include" -o "$tmp/piece_oracle" $d/piece_oracle.cpp \
    -L "$MASK_ORACLE_DIR" -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 || exit 1
"$tmp/piece_oracle" "$V" > "$tmp/p_ml.bin" || exit 1
pieces() {  # pieces <chat_desk> -> "<tokens> <the same> <end of generation> <empty>"; exit 1 when any differs
    "$1" "$V" --pieces > "$tmp/p_port.bin" || return 1
    python3 -I - "$tmp/p_port.bin" "$tmp/p_ml.bin" <<'PY'
import struct, sys
def rd(p):
    b = open(p, "rb").read(); n = struct.unpack_from("<I", b)[0]; o = 4; out = []
    for _ in range(n):
        e = b[o]; k = struct.unpack_from("<I", b, o + 1)[0]; out.append((e, b[o + 5:o + 5 + k])); o += 5 + k
    return out
a, r = rd(sys.argv[1]), rd(sys.argv[2])
same = sum(x == y for x, y in zip(a, r)) if len(a) == len(r) else -1
print(len(r), same, sum(e for e, _ in r), sum(1 for _, t in r if not t))
sys.exit(0 if same == len(r) else 1)
PY
}

# census r15: the server's own prompt, ids and reply text
if [ -n "${CHAT_R15:-}" ]; then
    msg="Write a short Python function that adds two numbers. Thanks."
    "$tmp/chat_desk" "$V" --render "$msg" > "$tmp/r15_prompt.txt"
    "$tmp/chat_desk" "$V" --tokens "$msg" > "$tmp/r15_ids.txt"
    ids=$(python3 -I -c 'import json,sys; print(" ".join(str(t["id"] if isinstance(t, dict) else t) for t in json.load(open(sys.argv[1]))["tokens"]))' "$CHAT_R15/reply_ml.json")
    # shellcheck disable=SC2086
    "$tmp/chat_desk" "$V" --decode $ids > "$tmp/r15_reply.txt"
    python3 -I - "$CHAT_R15" "$tmp" <<'PY' || fail=1
import json, os, sys
r, t = sys.argv[1:3]
want_p = json.load(open(os.path.join(r, "prompt_template.json")))["prompt"].encode()
want_i = [x["id"] if isinstance(x, dict) else x for x in json.load(open(os.path.join(r, "prompt_tokens.json")))["tokens"]]
m = json.load(open(os.path.join(r, "reply.json")))["choices"][0]["message"]
want_r = ((m.get("reasoning_content") or "") + (m.get("content") or "")).encode()
got_p = open(os.path.join(t, "r15_prompt.txt"), "rb").read()
got_i = [int(x) for x in open(os.path.join(t, "r15_ids.txt")).read().split()]
got_r = open(os.path.join(t, "r15_reply.txt"), "rb").read()
ok = got_p == want_p and got_i == want_i and got_r == want_r
print(f"{'ok  ' if ok else 'FAIL'}  census r15: the prompt ({len(got_p)} bytes) {'=' if got_p == want_p else '!='} the server's "
      f"/apply-template, its {len(got_i)} ids {'=' if got_i == want_i else '!='} the server's, the reply's 24 ids decoded "
      f"{'=' if got_r == want_r else '!='} its text")
sys.exit(0 if ok else 1)
PY
fi

# census r18a/b/c (LA84, p106/docs/tables/census_r18_replies.json): three more prompts and replies of the server
r18=p106/docs/tables/census_r18_replies.json
if [ -f "$r18" ]; then
    "$tmp/chat_desk" "$V" --pieces > "$tmp/p_r18.bin"
    python3 -I - "$r18" "$tmp/chat_desk" "$V" "$tmp/p_r18.bin" <<'PY' || fail=1
import json, struct, subprocess, sys
r18, desk, V, pieces = sys.argv[1:5]
b = open(pieces, "rb").read()
o, eog = 4, []
for _ in range(struct.unpack_from("<I", b)[0]):
    eog.append(b[o])
    o += 5 + struct.unpack_from("<I", b, o + 1)[0]
bad, info = [], []
for name, r in sorted(json.load(open(r18))["runs"].items()):
    m = r["message"].encode()
    p = subprocess.run([desk, V, "--render", "--", m], capture_output=True).stdout
    t = [int(x) for x in subprocess.run([desk, V, "--tokens", "--", m], capture_output=True).stdout.split()]
    ids = r["reply_tokens"]
    ends = [i for i, x in enumerate(ids) if eog[x]]
    d = subprocess.run([desk, V, "--decode"] + [str(x) for x in (ids[:ends[0]] if ends else ids)],
                       capture_output=True).stdout.decode()
    reason, _, content = d.partition("</think>")
    checks = {"prompt": p == r["prompt"].encode(), "ids": t == r["prompt_tokens"],
              "stop": (r["finish_reason"] == "stop") == bool(ends) and (not ends or ends[0] == len(ids) - 1),
              "text": reason.strip() == (r.get("reasoning_content") or "").strip()
              and content.strip() == (r.get("content") or "").strip()}
    bad += [f"{name} {k}" for k, v in checks.items() if not v]
    info.append(f"{name} {len(t)}/{len(ids)}{' (end of turn ' + str(ids[ends[0]]) + ')' if ends else ''}")
print(f"{'ok  ' if not bad else 'FAIL'}  census r18a/b/c (LA84): the prompts byte for byte and id for id the server's, the "
      f"replies decoded to its reasoning and content, the end of turn where it stopped ({', '.join(info)})"
      + (f"; differ: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
PY
fi

# messages against the prompt oracle and Miner Llama's tokenizer; recorded replies decoded
python3 -I $d/chat_text_test.py "$tmp/chat_desk" "$V" "$CHAT_TEMPLATE" "$CHAT_ORACLE" "$MASK_ORACLE_DIR/tok_oracle" \
    ${AGENT_BODIES:+--bodies "$AGENT_BODIES"} --fuzz "${1:-300}" || fail=1

# the whole vocabulary
if set -- $(pieces "$tmp/chat_desk"); then
    echo "ok    the whole vocabulary: $2 of $1 tokens decoded byte for byte as libllama's token_to_piece, $3 end-of-generation ids the same, $4 with no text"
else
    echo "FAIL  the whole vocabulary: $2 of $1 tokens the same"; fail=1
fi

# controls
control() { # <name> <perl substitution> <check: pieces | messages>
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_chat_text.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_chat_text.asm && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    build "$tmp/mut.asm" "$tmp/mut_desk" || { echo "FAIL  control '$1' does not build"; fail=1; return; }
    if [ "$3" = pieces ]; then
        pieces "$tmp/mut_desk" > /dev/null && { echo "FAIL  control '$1' was accepted"; fail=1; return; }
    else
        python3 -I $d/chat_text_test.py "$tmp/mut_desk" "$V" "$CHAT_TEMPLATE" "$CHAT_ORACLE" "$MASK_ORACLE_DIR/tok_oracle" \
            --fuzz 0 > /dev/null && { echo "FAIL  control '$1' was accepted"; fail=1; return; }
    fi
    echo "control ($1): caught"
}
control "vertical tab, form feed and CR not trimmed" 's/    cmp     al, 13\n    ja      \.no/    cmp     al, 10\n    ja      .no/' messages
control "control tokens decoded as their text" 's/    cmp     eax, 4\n    je      \.user\n/    cmp     eax, 4\n    je      .user\n    cmp     eax, 3\n    je      .user\n/' pieces
control "the FIM pad token not end of generation" 's/    lea     rdi, \[k_fim_pad\]\n    lea     rbx, \[fim_pad_t\]\n    call    ct_fim\n//' pieces
rm -rf "$tmp"
[ $fail = 0 ] && echo "chat_text: PASS" || { echo "chat_text: FAIL"; exit 1; }
