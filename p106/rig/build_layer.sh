#!/usr/bin/env bash
# The layer replay (QUEUES LA55): gp10x_layer_test built for one snapshot census (launch_log.c with SNAP_DIR, through
# run_census.sh): layer_list.py turns the run's window into the launch list, each cubin the list needs becomes a
# module of just its kernels (gen_module.py --only), and the test links them with the model loader. In the build image:
#   CUBINS=<carved sm_61 cubins> KTABLE=<kernel_named.tsv> RUN=<the census run: launches.tsv, allocs.tsv, snap/index.tsv>
#   [LIST_ARGS=<more layer_list.py options, e.g. --copy2d ...>] p106/rig/build_layer.sh <out dir>
# On the rig (the run's snapshot folder there): ./gp10x_layer_test <first GGUF shard> <snapshot folder>
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
CUBINS=${CUBINS:?} KTABLE=${KTABLE:?} RUN=${RUN:?}
mkdir -p "$out"
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I $tmp/list/"
# shellcheck disable=SC2086
python3 -I p106/tools/launch_census/layer_list.py "$RUN/launches.tsv" "$RUN/allocs.tsv" "$KTABLE" "$RUN/snap" \
    --cubins "$CUBINS" --out "$tmp/list" ${LIST_ARGS:-}
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
m=0
objs=""
while read -r c; do
    [ -n "$c" ] || continue
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" "llmod_${c#llama-server.}" "$tmp/$c.mod.asm" \
        --only "$tmp/list/kernels_$c.txt"
    nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
    objs="$objs $tmp/$c.mod.o"
    m=$((m + 1))
done < "$tmp/list/modules.txt"
for f in nvrm_gp10x gp10x_launch gp10x_module gp10x_split gguf_p106 gp10x_load; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $inc -o "$tmp/layer.o" p106/tests/load/gp10x_layer_test.asm
# shellcheck disable=SC2086
ld -static -nostdlib -o "$out/gp10x_layer_test" "$tmp/layer.o" $objs "$tmp/gp10x_module.o" "$tmp/nvrm_gp10x.o" \
    "$tmp/gp10x_launch.o" "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o"
cp "$tmp/list/layer_list.inc" "$tmp/list/modules.txt" "$out/"
python3 -I scripts/check_isa.py --profile kbl "$out/gp10x_layer_test"
md5sum "$out/gp10x_layer_test"
rm -rf "$tmp"
