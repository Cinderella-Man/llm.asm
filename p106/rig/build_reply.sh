#!/usr/bin/env bash
# The reply (QUEUES LA58): gp10x_reply_test built for one census run with a five-window snapshot of all nine cards
# (launch_log.c: windows 1, 2 and 3 the prompt's first, second and last 4-token pass, 4 and 5 the reply's first and
# third 1-token pass; run_census.sh with -ub 4, no draft, no context checkpoints): layer_list.py makes each card's
# five lists (prefixes c<k>, m<k>, l<k>, r<k>, s<k>); each cubin the lists need becomes one module of the union of their
# kernels; prompt_inputs.inc (prompt_inputs.py --reply) says where each pass's inputs go and, for the reply, of what
# kind each is; the reply's input code (gp10x_inputs.asm, gp10x_ple.asm, gp10x_rng.asm) is linked in. In the build
# image:
#   CUBINS=<carved sm_61 cubins> KTABLE=<kernel_named.tsv> RUN=<the census run: launches.tsv, allocs.tsv, snap/index.tsv>
#   PINC=<prompt_inputs.inc> [LIST_ARGS=<more layer_list.py options>] p106/rig/build_reply.sh <out dir>
# The router as Miner Llama computes it (docs/router_order.md): LIST_ARGS="--tensors
# p106/docs/tables/flash_next_v5_tensors.tsv --cublas-router" and CUBINS a folder with Miner Llama's cubins and the
# port's llmasm_router.sm_61.cubin (tools/cublas_probe/build.sh).
# On the rig (mkdir <the run>/reply_in first): ./gp10x_reply_test <first GGUF shard> <the run's snap folder> <third
# GGUF shard>
# The hold and the resume (LA79, docs/resume.md): gp10x_resume.asm linked last, after gp10x_state_hi.o, with
# gp10x_state_lo.o first, so the state a hold saves (.data/.bss) runs from g_state_lo to g_state_hi; add
# --hold <state file> to hold the cards at the setup's end, and run the same binary as
# ./gp10x_reply_test --resume <state file> <first GGUF shard> <the run's snap folder> <third GGUF shard>.
# FRESH=1 (QUEUES LA86, docs/start_state.md): gp10x_reply_fresh instead, the same test from the port's own start state
# (gp10x_fresh.asm: every buffer zeroed, the pool tables as the server's warm-up leaves them; start_state.py inc writes
# which buffer holds them), no dump read for the state; run it as gp10x_reply_test (the compares still read the dumps).
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
CUBINS=${CUBINS:?} KTABLE=${KTABLE:?} RUN=${RUN:?} PINC=${PINC:?} FRESH=${FRESH:-}
mkdir -p "$out"
tmp=$(mktemp -d)
mkdir -p "$tmp/inc" "$tmp/union"
cp "$PINC" "$tmp/inc/prompt_inputs.inc"
fresh_o="" name=gp10x_reply_test test=gp10x_reply_test
if [ -n "$FRESH" ]; then
    python3 -I p106/tools/launch_census/start_state.py inc "$RUN" "$KTABLE" "$PINC" "$tmp/inc/start_state.inc"
    fresh_o="$tmp/gp10x_fresh.o" name=gp10x_reply_fresh test=gp10x_reply_fresh_test
fi
list() {    # list <card> <prefix> <window>
    # shellcheck disable=SC2086
    python3 -I p106/tools/launch_census/layer_list.py "$RUN/launches.tsv" "$RUN/allocs.tsv" "$KTABLE" "$RUN/snap" \
        --cubins "$CUBINS" --out "$tmp/list_$2" --card "$1" --prefix "$2" --window "$3" ${LIST_ARGS:-}
    cp "$tmp/list_$2/layer_list.inc" "$tmp/inc/$2.inc"
    while read -r c sym; do
        [ -n "$c" ] || continue
        cat "$tmp/list_$2/kernels_$c.txt" >> "$tmp/union/kernels_$c.txt"
        echo "$c" >> "$tmp/union/modules.txt"
    done < "$tmp/list_$2/modules_sym.txt"
}
for k in 0 1 2 3 4 5 6 7 8; do
    list "$k" "c$k" 1
    list "$k" "m$k" 2
    list "$k" "l$k" 3
    list "$k" "r$k" 4
    list "$k" "s$k" 5
done
sort -u -o "$tmp/union/modules.txt" "$tmp/union/modules.txt"
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I shared/ -I $tmp/inc/"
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
for f in nvrm_gp10x gp10x_launch gp10x_module gp10x_split gguf_p106 gp10x_load gp10x_inputs gp10x_ple gp10x_rng \
        gp10x_resume gp10x_state_lo gp10x_state_hi ${FRESH:+gp10x_fresh}; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
python3 -I p106/tools/launch_census/gen_prompt_test.py > /dev/null
python3 -I p106/tools/launch_census/gen_reply_test.py ${FRESH:+--fresh} > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/reply.o" "p106/tests/load/$test.asm"
# shellcheck disable=SC2086
ld -static -nostdlib -o "$out/$name" "$tmp/gp10x_state_lo.o" "$tmp/reply.o" $objs "$tmp/gp10x_module.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o" \
    "$tmp/gp10x_inputs.o" "$tmp/gp10x_ple.o" "$tmp/gp10x_rng.o" $fresh_o "$tmp/gp10x_state_hi.o" "$tmp/gp10x_resume.o"
python3 -I scripts/check_isa.py --profile kbl "$out/$name"
md5sum "$out/$name"
rm -rf "$tmp"
