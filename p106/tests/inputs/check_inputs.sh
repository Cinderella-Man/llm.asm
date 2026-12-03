#!/usr/bin/env bash
# A pass's host inputs (00-engine/kernels/sm61/gp10x_inputs.asm: token and n-gram rows dequantized, positions, cache
# rows, pool ranges, the k-pool update) against the desk reference, which is Miner Llama's uploads byte for byte.
#   [ROWS=<fetch_rows.py output> NEMB=<its token rows>] check_inputs.sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -I shared/ -o "$tmp/inputs.o" 00-engine/kernels/sm61/gp10x_inputs.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/inputs/inputs_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/inputs.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/inputs.o" | head -n 1
python3 -I p106/tests/inputs/inputs_test.py "$tmp/harness" ${ROWS:+"$ROWS" "$NEMB"}
# negative control: the padded pool rows' cell taken from the second position instead of the first
perl -0pe 's/    mov     eax, r12d                           ; a padded row/    lea     eax, [r12 + 1]                      ; a padded row/' \
    00-engine/kernels/sm61/gp10x_inputs.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_inputs.asm && { echo "negative control: nothing changed"; exit 1; }
nasm -f elf64 -Werror -I shared/ -o "$tmp/inputs.o" "$tmp/mut.asm"
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/inputs.o"
if python3 -I p106/tests/inputs/inputs_test.py "$tmp/harness" > "$tmp/neg.txt"; then
    echo "negative control (the padded rows' cell one off): ACCEPTED - the test cannot tell"; exit 1
fi
echo "negative control (the padded rows' cell one off): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
