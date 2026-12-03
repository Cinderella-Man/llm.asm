#!/usr/bin/env bash
# The n-gram table's rows per token (00-engine/kernels/sm61/gp10x_ple.asm) against Miner Llama's token_rows.
# In the build image.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -o "$tmp/ple.o" 00-engine/kernels/sm61/gp10x_ple.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/ple/ple_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/ple.o"
g++ -O1 -std=c++17 -o "$tmp/oracle" p106/tests/ple/ple_oracle.cpp
python3 -I scripts/check_isa.py --profile kbl "$tmp/ple.o" | head -n 1
python3 -I p106/tests/ple/ple_test.py "$tmp/harness" "$tmp/oracle"
# negative control: an EOS or a missing predecessor no longer cuts the context
perl -0pe 's/\.cut:\n    mov     ebx, 1\n/.cut:\n/' 00-engine/kernels/sm61/gp10x_ple.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_ple.asm && { echo "negative control: the mutation changed nothing"; exit 1; }
nasm -f elf64 -Werror -o "$tmp/ple.o" "$tmp/mut.asm"
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/ple.o"
if python3 -I p106/tests/ple/ple_test.py "$tmp/harness" "$tmp/oracle" > "$tmp/neg.txt"; then
    echo "negative control (no cut at EOS or a missing token): ACCEPTED - the test cannot tell"; exit 1
fi
echo "negative control (no cut at EOS or a missing token): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
