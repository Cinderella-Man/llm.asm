#!/usr/bin/env bash
# The port's tokenizer with Flash-Next's own vocabulary, token for token against Miner Llama's: the agent check's
# recorded requests rendered with Flash-Next's own chat template (render_prompt), tokenized by the port (bpe_harness
# raw: special tokens split out, the qwen35 split, the merges) and compared with the ids Miner Llama's libllama gives
# for the same prompts (tok_oracle.cpp, run where the v5 build's libllama is). Control: the Qwen2 test vocabulary with
# Qwen3.5's added tokens must not give the same ids. In the build image:
#   FLASHNEXT_VOCAB=<vocabulary-only gguf from gguf_header.py> FLASHNEXT_PROMPTS=<records> FLASHNEXT_IDS=<tok_oracle's ids> \
#   [LLAMA_SRC=... GGUFPY=... for the control] p106/tests/bpe/check_flashnext_tok.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
inc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
nasm -f elf64 -Werror $inc -o "$tmp/h.o" p106/tests/bpe/bpe_harness.asm || exit 1
nasm -f elf64 -Werror $inc -o "$tmp/t.o" shared/tokenizer.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/h.o" "$tmp/t.o" || exit 1
compare() { # <ids file> -> "<same> <total prompts> <tokens>"
    python3 -I - "$1" "$FLASHNEXT_IDS" <<'PY'
import struct, sys
def rd(p):
    b = open(p, "rb").read(); out = []; i = 0
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]; out.append(b[i + 4: i + 4 + 4 * n]); i += 4 + 4 * n
    return out
a, r = rd(sys.argv[1]), rd(sys.argv[2])
print(sum(x == y for x, y in zip(a, r)) if len(a) == len(r) else -1, len(r), sum(len(x) // 4 for x in r))
PY
}
"$tmp/harness" "$FLASHNEXT_VOCAB" raw < "$FLASHNEXT_PROMPTS" > "$tmp/ids.bin" || { echo "FAIL  the harness"; exit 1; }
set -- $(compare "$tmp/ids.bin")
if [ "$1" = "$2" ]; then
    echo "ok    $2 rendered agent-check prompts, $3 tokens: token for token Miner Llama's ids"
else
    echo "FAIL  $1 of $2 prompts token for token the same"; fail=1
fi
if [ -n "${LLAMA_SRC:-}" ] && [ -n "${GGUFPY:-}" ]; then
    python3 -I p106/tests/bpe/make_vocab.py "$LLAMA_SRC/models/ggml-vocab-qwen2.gguf" "$tmp/v35.gguf" --qwen35-added > /dev/null
    "$tmp/harness" "$tmp/v35.gguf" raw < "$FLASHNEXT_PROMPTS" > "$tmp/c.bin"
    set -- $(compare "$tmp/c.bin")
    [ "$1" = "$2" ] && { echo "FAIL  the control (another vocabulary) gave the same ids"; fail=1; } \
        || echo "control (the Qwen2 test vocabulary): $1 of $2 prompts the same, as it must not be all"
fi
rm -rf "$tmp"
[ $fail = 0 ] && echo "flashnext_tok: PASS" || { echo "flashnext_tok: FAIL"; exit 1; }
