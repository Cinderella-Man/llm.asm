#!/usr/bin/env bash
# The sampler's random draws (00-engine/kernels/sm61/gp10x_rng.asm) against libstdc++ and Miner Llama's code.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -o "$tmp/rng.o" 00-engine/kernels/sm61/gp10x_rng.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/rng/rng_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/rng.o"
g++ -O2 -std=c++17 -o "$tmp/oracle" p106/tests/rng/rng_oracle.cpp
python3 -I scripts/check_isa.py --profile kbl "$tmp/rng.o" | head -n 1
python3 -I p106/tests/rng/rng_test.py "$tmp/harness" "$tmp/oracle"
# negative control: the low output dropped (the larger of the two terms kept instead of their sum)
perl -0pe 's/    addsd   xmm0, xmm1                  ; g1/    maxsd   xmm0, xmm1                  ; g1/' 00-engine/kernels/sm61/gp10x_rng.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_rng.asm && { echo "negative control: nothing changed"; exit 1; }
nasm -f elf64 -Werror -o "$tmp/rng.o" "$tmp/mut.asm"
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/rng.o"
if python3 -I p106/tests/rng/rng_test.py "$tmp/harness" "$tmp/oracle" > "$tmp/neg.txt"; then
    echo "negative control (the low output dropped): ACCEPTED - the test cannot tell"; exit 1
fi
echo "negative control (the low output dropped): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
