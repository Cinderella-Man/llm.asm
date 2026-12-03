#!/usr/bin/env bash
# Upstream's BPE merge engine on llama.cpp's Qwen2 test vocabulary against the ids llama.cpp's own test expects, in the
# build image: LLAMA_SRC=<the fork's sources: src/unicode*, models/ggml-vocab-qwen2.gguf{,.inp,.out}> GGUFPY=... check_bpe.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
python3 -I p106/tests/bpe/make_vocab.py "$LLAMA_SRC/models/ggml-vocab-qwen2.gguf" "$tmp/vocab.gguf" || exit 1
inc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
nasm -f elf64 -Werror $inc -o "$tmp/h.o" p106/tests/bpe/bpe_harness.asm || exit 1
nasm -f elf64 -Werror $inc -o "$tmp/t.o" shared/tokenizer.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/h.o" "$tmp/t.o" || exit 1
g++ -O2 -std=c++17 -w -I "$LLAMA_SRC/src" -o "$tmp/oracle" p106/tests/pretok/pretok_oracle.cpp \
    "$LLAMA_SRC/src/unicode.cpp" "$LLAMA_SRC/src/unicode-data.cpp" || exit 1
m="$LLAMA_SRC/models/ggml-vocab-qwen2.gguf"
python3 -I p106/tests/bpe/bpe_test.py "$tmp/harness" "$tmp/vocab.gguf" "$tmp/oracle" "$m.inp" "$m.out" || fail=1
# wider: a transcription of llama.cpp's merge loop on generated texts (and any text files given)
python3 -I p106/tests/bpe/bpe_ref.py "$tmp/harness" "$tmp/vocab.gguf" "$tmp/oracle" 20000 "$@" || fail=1
# a rendered prompt's special tokens: Qwen3.5's added tokens in the vocabulary, encode_raw against llama.cpp's partition
python3 -I p106/tests/bpe/make_vocab.py "$LLAMA_SRC/models/ggml-vocab-qwen2.gguf" "$tmp/vocab35.gguf" --qwen35-added > /dev/null || exit 1
python3 -I p106/tests/bpe/special_test.py "$tmp/harness" "$tmp/vocab35.gguf" "$tmp/oracle" 20000 || fail=1
# for the record: with the older file's typing (its [PAD<n>] fillers user-defined, not "<...>"), encode_raw misses them
python3 -I p106/tests/bpe/make_vocab.py "$LLAMA_SRC/models/ggml-vocab-qwen2.gguf" "$tmp/vocabpad.gguf" --qwen35-added --keep-pad-types > /dev/null
echo "for the record, the [PAD] fillers user-defined: $(python3 -I p106/tests/bpe/special_test.py "$tmp/harness" "$tmp/vocabpad.gguf" "$tmp/oracle" 2000 | tail -n 1)"
# every token back to text (the decode path), on the vocabulary with Qwen3.5's added tokens
python3 -I p106/tests/bpe/decode_test.py "$tmp/harness" "$tmp/vocab35.gguf" || fail=1
# controls: the merge engine changed two ways must be refused
control() { # <name> <perl substitution on shared/tokenizer.asm>
    perl -0pe "$2" shared/tokenizer.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" shared/tokenizer.asm && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    nasm -f elf64 -Werror $inc -o "$tmp/m.o" "$tmp/mut.asm" && ld -static -nostdlib -o "$tmp/mh" "$tmp/h.o" "$tmp/m.o"
    if python3 -I p106/tests/bpe/bpe_test.py "$tmp/mh" "$tmp/vocab.gguf" "$tmp/oracle" "$m.inp" "$m.out" > "$tmp/c.txt"; then
        echo "FAIL  control '$1' was accepted"; fail=1
    else
        echo "control ($1): refused: $(head -n 1 "$tmp/c.txt" | sed 's/.*: //')"
    fi
}
control "equal ranks merged rightmost first" 's/    cmp     r8d, ebp                    ; rank < best_rank\?\n    jae     \.scan_next/    cmp     r8d, ebp                    ; rank < best_rank?\n    ja      .scan_next/'
control "the first mergeable pair instead of the lowest rank" 's/    cmp     r8d, ebp                    ; rank < best_rank\?\n    jae     \.scan_next/    cmp     r9, 0\n    jge     .scan_next/'
rm -rf "$tmp"
[ $fail = 0 ] && echo "bpe: PASS" || { echo "bpe: FAIL"; exit 1; }
