#!/usr/bin/env bash
# The Qwen3.5 pre-split of upstream's tokenizer against Miner Llama's (the fork's src/unicode.cpp), in the build image:
#   LLAMA_SRC=<a tree with the fork's src/unicode.cpp, unicode.h, unicode-data.cpp, unicode-data.h> check_pretok.sh [texts...]
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
# the port's character classes come from Miner Llama's own tables (00-engine/kernels/sm61/qwen35_unicode/unicode.inc,
# found before upstream's Unicode 16 table): regenerate and compare with the committed file, then build with it
python3 -I p106/tools/gen_unicode_classes.py "$tmp/unicode.inc" > /dev/null || exit 1
cmp -s "$tmp/unicode.inc" 00-engine/kernels/sm61/qwen35_unicode/unicode.inc \
    && echo "the committed class table equals the one generated from the fork's unicode-data.cpp" \
    || { echo "FAIL  00-engine/kernels/sm61/qwen35_unicode/unicode.inc is not what the fork's tables give"; exit 1; }
nasm -f elf64 -Werror -I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/ \
    -o "$tmp/h.o" p106/tests/pretok/pretok_harness.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/h.o" || exit 1
# upstream's own table, for the record (it splits Unicode 16's new characters differently)
nasm -f elf64 -Werror -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/ -o "$tmp/hu.o" p106/tests/pretok/pretok_harness.asm || exit 1
ld -static -nostdlib -o "$tmp/harness_upstream" "$tmp/hu.o" || exit 1
g++ -O2 -std=c++17 -w -I "$LLAMA_SRC/src" -o "$tmp/oracle" p106/tests/pretok/pretok_oracle.cpp \
    "$LLAMA_SRC/src/unicode.cpp" "$LLAMA_SRC/src/unicode-data.cpp" || exit 1
python3 -I p106/tests/pretok/pretok_test.py "$tmp/harness" "$tmp/oracle" 50000 20261203 "$@"; rc=$?
python3 -I p106/tests/pretok/pretok_test.py --every-code-point "$tmp/harness" "$tmp/oracle" || rc=1
echo "upstream's Unicode 16 table, for the record: $(python3 -I p106/tests/pretok/pretok_test.py --every-code-point "$tmp/harness_upstream" "$tmp/oracle" | head -n 1 | sed 's/^every code point: //')"
# control: Miner Llama's split with Qwen2's expression must disagree with the port somewhere in the corpus
if PRETOK_QWEN2=1 python3 -I p106/tests/pretok/pretok_test.py "$tmp/harness" "$tmp/oracle" 20000 7 > "$tmp/c.txt"; then
    echo "FAIL  control: Qwen2's expression split the corpus the same way"; rc=1
else
    echo "control (Qwen2's expression in the oracle): $(head -n 1 "$tmp/c.txt" | sed 's/.*: //')"
fi
rm -rf "$tmp"
[ $rc = 0 ] && echo "pretok: PASS" || { echo "pretok: FAIL"; exit 1; }
