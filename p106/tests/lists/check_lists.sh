#!/usr/bin/env bash
# Launch lists for any pass (LA85, LA95; p106/docs/list_rules.md): gp10x_lists.asm's list for every pass and card of
# censuses r15, r18a, r18b, r18c, r19, r20a, r20b, r20c and r20d against the recorded list (list_rules.py's hash of
# each, p106/lists/expected.tsv.gz: kernel, grid, block, shared memory, every parameter byte with each pointer as region
# and offset, the copies and fills, the hop launches, the input places, the results to the host); the kinds the module
# gives at the rules' edges and its stops.
#   [LISTS_WORK=<folder with r15w1 r18a r18b r18c r19 r20a r20b r20c r20d, kernel_named.tsv, kernel_structs.tsv and
#    cubins/>] [LISTINGS=<nvdisasm listings of Miner Llama's cubins>] check_lists.sh
# With LISTS_WORK the templates, rules and hashes are first made again from the censuses and must equal the committed
# ones, and the 4-token and 1-token templates must equal layer_list.py's records of census r15's windows (the lists
# gp10x_reply_test ran); with LISTINGS each masked padding slot is shown read by no instruction of its kernel.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
d=p106/lists
lr=p106/tools/launch_census/list_rules.py
if [ -n "${LISTS_WORK:-}" ]; then
    python3 -I $lr gen "$LISTS_WORK" "$LISTS_WORK/kernel_named.tsv" "$LISTS_WORK/kernel_structs.tsv" "$tmp/gen" \
        --cubins "$LISTS_WORK/cubins" --tensors p106/docs/tables/flash_next_v5_tensors.tsv > "$tmp/gen.log"
    head -n 1 "$tmp/gen.log"
    zcat $d/gp10x_lists_tpl.inc.gz | cmp - "$tmp/gen/gp10x_lists_tpl.inc"
    zcat $d/expected.tsv.gz | cmp - "$tmp/gen/expected.tsv"
    echo "the committed templates and hashes are the ones the censuses make"
    python3 -I p106/tests/lists/lists_vs_layer_list.py "$LISTS_WORK" "$tmp/ll" | tail -n 1
fi
if [ -n "${LISTINGS:-}" ]; then
    python3 -I $lr pads "$LISTINGS" $d/masks.tsv | tail -n 1
fi
zcat $d/gp10x_lists_tpl.inc.gz > "$tmp/gp10x_lists_tpl.inc"
zcat $d/expected.tsv.gz > "$tmp/expected.tsv"
build() {   # build <gp10x_lists source>
    nasm -f elf64 -Werror -I "$tmp/" -o "$tmp/lists.o" "$1"
    ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/lists.o" "$tmp/stub.o"
}
nasm -f elf64 -Werror -o "$tmp/stub.o" $d/modules_stub.asm
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/lists/lists_harness.asm
build 00-engine/kernels/sm61/gp10x_lists.asm
python3 -I scripts/check_isa.py --profile kbl "$tmp/lists.o" | head -n 1
python3 -I $lr queries "$tmp/expected.tsv" "$tmp/q.bin"
"$tmp/harness" < "$tmp/q.bin" > "$tmp/out.bin"
python3 -I $lr check "$tmp/expected.tsv" "$tmp/out.bin"
python3 -I $lr stops queries "$tmp/qs.bin"
"$tmp/harness" < "$tmp/qs.bin" > "$tmp/outs.bin"
python3 -I $lr stops check "$tmp/outs.bin"
# negative control: the input copy moved on every pass (the server's graph never reused)
perl -0pe 's/    test    r10d, 1\n    jnz     \.build\n/    test    r10d, 1\n    jmp     .build\n/' \
    00-engine/kernels/sm61/gp10x_lists.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_lists.asm && { echo "negative control: nothing changed"; exit 1; }
build "$tmp/mut.asm"
"$tmp/harness" < "$tmp/q.bin" > "$tmp/out.bin"
if python3 -I $lr check "$tmp/expected.tsv" "$tmp/out.bin" > "$tmp/neg.txt"; then
    echo "negative control (a new input copy every pass): ACCEPTED - the check cannot tell"; exit 1
fi
echo "negative control (a new input copy every pass): refused: $(tail -n 1 "$tmp/neg.txt")"
rm -rf "$tmp"
