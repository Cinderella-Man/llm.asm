#!/usr/bin/env bash
# The layer split (00-engine/kernels/sm61/gp10x_split.asm) against llama.cpp's split code and Miner Llama's rig logs.
# In the build image.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -o "$tmp/split.o" 00-engine/kernels/sm61/gp10x_split.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/split/split_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/split.o"
g++ -O0 -std=c++17 -o "$tmp/oracle" p106/tests/split/split_oracle.cpp
python3 -I scripts/check_isa.py --profile kbl "$tmp/split.o" | head -n 1
python3 -I p106/tests/split/split_test.py "$tmp/harness" "$tmp/oracle"
# negative control: the first point >= x (lower_bound) instead of > x; the test must fail
perl -0pe 's/(ucomiss xmm1, \[rsp \+ rax \* 4\][^\n]*\n    )jb      \.ub_end/${1}jbe     .ub_end/' \
    00-engine/kernels/sm61/gp10x_split.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_split.asm && { echo "negative control: the mutation changed nothing"; exit 1; }
nasm -f elf64 -Werror -o "$tmp/split.o" "$tmp/mut.asm"
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/split.o"
if python3 -I p106/tests/split/split_test.py "$tmp/harness" "$tmp/oracle" > "$tmp/neg.txt"; then
    echo "negative control (lower_bound for upper_bound): ACCEPTED - the test cannot tell"; exit 1
fi
echo "negative control (lower_bound for upper_bound): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
