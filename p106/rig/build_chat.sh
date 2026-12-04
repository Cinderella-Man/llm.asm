#!/usr/bin/env bash
# The chat program (QUEUES LA87): gp10x_chat built for one census run with the reply's five-window snapshot (as
# rig/build_reply.sh: windows 1, 2 and 3 the prompt's first, second and last 4-token pass, 4 and 5 the reply's first and
# third 1-token pass; run_census.sh with -ub 4, no draft, no context checkpoints): layer_list.py makes each card's
# five lists; each cubin they need becomes one module of the union of their kernels; prompt_inputs.inc
# (prompt_inputs.py --reply) gives where each list's inputs go and the reply's input kinds, chat_inputs.inc
# (chat_inputs.py) every list's input kinds; the input code (gp10x_inputs.asm, gp10x_ple.asm, gp10x_rng.asm) and the
# text side (gp10x_chat_text.asm with upstream's tokenizer) are linked in, and LA79's gp10x_resume.asm (dma_any) in
# the reply test's order (gp10x_state_lo.o first, gp10x_state_hi.o and gp10x_resume.o last). In the build image:
#   CUBINS=<carved sm_61 cubins> KTABLE=<kernel_named.tsv> RUN=<the census run: launches.tsv, allocs.tsv, snap/index.tsv>
#   PINC=<prompt_inputs.inc> CINC=<chat_inputs.inc> [LIST_ARGS=<more layer_list.py options>] p106/rig/build_chat.sh <out>
# The router as Miner Llama computes it (docs/router_order.md), which the program needs (it refuses a list that
# reads a census file): LIST_ARGS="--tensors p106/docs/tables/flash_next_v5_tensors.tsv --cublas-router" and CUBINS a
# folder with Miner Llama's cubins and the port's llmasm_router.sm_61.cubin (tools/cublas_probe/build.sh).
# On the rig: ./gp10x_chat <first GGUF shard> <the run's snap folder> "<message>" [--seed N] [--max-tokens N]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
CUBINS=${CUBINS:?} KTABLE=${KTABLE:?} RUN=${RUN:?} PINC=${PINC:?} CINC=${CINC:?}
mkdir -p "$out"
tmp=$(mktemp -d)
mkdir -p "$tmp/inc" "$tmp/union"
cp "$PINC" "$tmp/inc/prompt_inputs.inc"
cp "$CINC" "$tmp/inc/chat_inputs.inc"
list() {    # list <card> <prefix> <window>
    # shellcheck disable=SC2086
    python3 -I p106/tools/launch_census/layer_list.py "$RUN/launches.tsv" "$RUN/allocs.tsv" "$KTABLE" "$RUN/snap" \
        --cubins "$CUBINS" --out "$tmp/list_$2" --card "$1" --prefix "$2" --window "$3" ${LIST_ARGS:-} > "$tmp/list_$2.log"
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
if grep -h "^window" "$tmp"/list_*.log | grep -v " 0 peeks, 0 router checks;"; then
    echo "a list reads a file of the census (a cuBLAS peek or a router check): build with --cublas-router"; exit 1
fi
echo "lists: 45, none reads a file of the census"
sort -u -o "$tmp/union/modules.txt" "$tmp/union/modules.txt"
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I shared/ -I p106/chat/ -I $tmp/inc/"
tinc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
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
        gp10x_resume gp10x_state_lo gp10x_state_hi; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $tinc -o "$tmp/chat_text.o" 00-engine/kernels/sm61/gp10x_chat_text.asm
nasm -f elf64 -Werror $tinc -o "$tmp/tokenizer.o" shared/tokenizer.asm
python3 -I p106/tools/launch_census/gen_prompt_test.py > /dev/null
python3 -I p106/tools/launch_census/gen_reply_test.py > /dev/null
python3 -I p106/tools/launch_census/gen_chat.py > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/chat.o" p106/chat/gp10x_chat.asm
# shellcheck disable=SC2086
ld -static -nostdlib -o "$out/gp10x_chat" "$tmp/gp10x_state_lo.o" "$tmp/chat.o" $objs "$tmp/gp10x_module.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o" \
    "$tmp/gp10x_inputs.o" "$tmp/gp10x_ple.o" "$tmp/gp10x_rng.o" "$tmp/chat_text.o" "$tmp/tokenizer.o" \
    "$tmp/gp10x_state_hi.o" "$tmp/gp10x_resume.o"
python3 -I scripts/check_isa.py --profile kbl "$out/gp10x_chat"
md5sum "$out/gp10x_chat"
rm -rf "$tmp"
