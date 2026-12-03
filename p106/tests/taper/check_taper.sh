#!/usr/bin/env bash
# The micro-batch taper (00-engine/kernels/sm61/gp10x_taper.asm) against Miner Llama's plan function. In the build image.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -o "$tmp/taper.o" 00-engine/kernels/sm61/gp10x_taper.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/taper/taper_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/taper.o"
g++ -O1 -std=c++17 -o "$tmp/oracle" p106/tests/taper/taper_oracle.cpp
python3 -I scripts/check_isa.py --profile kbl "$tmp/taper.o" | head -n 1
python3 -I p106/tests/taper/taper_test.py "$tmp/harness" "$tmp/oracle"
# negative control: the floor step's halving rounds the other way (t/2 first)
perl -0pe 's/    sub     eax, ecx                    ; t - t \/ 2\n    mov     \[rbx \+ rdx \* 4\], eax\n    mov     \[rbx \+ rdx \* 4 \+ 4\], ecx/    sub     eax, ecx                    ; t - t \/ 2\n    mov     [rbx + rdx * 4], ecx\n    mov     [rbx + rdx * 4 + 4], eax/' \
    00-engine/kernels/sm61/gp10x_taper.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_taper.asm && { echo "negative control: nothing changed"; exit 1; }
nasm -f elf64 -Werror -o "$tmp/taper.o" "$tmp/mut.asm"
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/taper.o"
if python3 -I p106/tests/taper/taper_test.py "$tmp/harness" "$tmp/oracle" > "$tmp/neg.txt"; then
    echo "negative control (halves swapped): ACCEPTED - the test cannot tell"; exit 1
fi
echo "negative control (halves swapped): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
