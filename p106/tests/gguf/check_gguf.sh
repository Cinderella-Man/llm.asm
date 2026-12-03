#!/usr/bin/env bash
# The GGUF reader (00-engine/kernels/sm61/gguf_p106.asm) against Miner Llama's gguf-py on models it writes.
# In the build image: GGUFPY=<Miner Llama's gguf-py folder> p106/tests/gguf/check_gguf.sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
GGUFPY=${GGUFPY:?set GGUFPY to Miner Llama gguf-py folder}
tmp=$(mktemp -d)
python3 -I p106/tools/gen_ggml_types.py "$GGUFPY" "$tmp/ggml_types.inc"
cmp -s "$tmp/ggml_types.inc" 00-engine/kernels/sm61/ggml_types.inc && echo "ggml_types.inc: current" \
    || { echo "ggml_types.inc: OUT OF DATE (rerun p106/tools/gen_ggml_types.py)"; exit 1; }
nasm -f elf64 -Werror -I 00-engine/kernels/sm61/ -o "$tmp/gguf.o" 00-engine/kernels/sm61/gguf_p106.asm
nasm -f elf64 -Werror -o "$tmp/list.o" p106/tests/gguf/gguf_list.asm
ld -static -nostdlib -o "$tmp/gguf_list" "$tmp/list.o" "$tmp/gguf.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/gguf.o" | head -n 1
python3 -I p106/tests/gguf/gguf_test.py "$GGUFPY" "$tmp/gguf_list" "$tmp/models"
rm -rf "$tmp"
