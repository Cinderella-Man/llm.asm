#!/usr/bin/env bash
# The pass replay (QUEUES LA55, toward M3): gp10x_pass_test built for one snapshot census of all nine cards (launch_log.c
# with SNAP_DEVS=0,...,8 through run_census.sh, one run): layer_list.py makes each card's list with its own symbol
# prefix (c0 ... c8), each cubin the lists need becomes one module of the union of their kernels, and the test links
# them with the model loader. In the build image:
#   CUBINS=<carved sm_61 cubins> KTABLE=<kernel_named.tsv> RUN=<the census run: launches.tsv, allocs.tsv, snap/index.tsv>
#   [LIST_ARGS=<more layer_list.py options>] p106/rig/build_pass.sh <out dir>
# On the rig: ./gp10x_pass_test <first GGUF shard> <snapshot folder>
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
CUBINS=${CUBINS:?} KTABLE=${KTABLE:?} RUN=${RUN:?}
mkdir -p "$out"
tmp=$(mktemp -d)
mkdir -p "$tmp/inc" "$tmp/union"
for k in 0 1 2 3 4 5 6 7 8; do
    # shellcheck disable=SC2086
    python3 -I p106/tools/launch_census/layer_list.py "$RUN/launches.tsv" "$RUN/allocs.tsv" "$KTABLE" "$RUN/snap" \
        --cubins "$CUBINS" --out "$tmp/list$k" --card "$k" --prefix "c$k" ${LIST_ARGS:-}
    cp "$tmp/list$k/layer_list.inc" "$tmp/inc/c$k.inc"
    while read -r c sym; do
        [ -n "$c" ] || continue
        cat "$tmp/list$k/kernels_$c.txt" >> "$tmp/union/kernels_$c.txt"
        echo "$c" >> "$tmp/union/modules.txt"
    done < "$tmp/list$k/modules_sym.txt"
done
sort -u -o "$tmp/union/modules.txt" "$tmp/union/modules.txt"
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I $tmp/inc/"
objs=""
while read -r c; do
    sort -u -o "$tmp/union/kernels_$c.txt" "$tmp/union/kernels_$c.txt"
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" "llmod_${c#llama-server.}" \
        "$tmp/$c.mod.asm" --only "$tmp/union/kernels_$c.txt" > /dev/null
    nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
    objs="$objs $tmp/$c.mod.o"
done < "$tmp/union/modules.txt"
echo "modules: $(wc -l < "$tmp/union/modules.txt") cubins, $(cat "$tmp"/union/kernels_*.txt | wc -l) kernels"
for f in nvrm_gp10x gp10x_launch gp10x_module gp10x_split gguf_p106 gp10x_load; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $inc -o "$tmp/pass.o" p106/tests/load/gp10x_pass_test.asm
# shellcheck disable=SC2086
ld -static -nostdlib -o "$out/gp10x_pass_test" "$tmp/pass.o" $objs "$tmp/gp10x_module.o" "$tmp/nvrm_gp10x.o" \
    "$tmp/gp10x_launch.o" "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o"
python3 -I scripts/check_isa.py --profile kbl "$out/gp10x_pass_test"
md5sum "$out/gp10x_pass_test"
rm -rf "$tmp"
