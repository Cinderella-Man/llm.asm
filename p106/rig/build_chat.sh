#!/usr/bin/env bash
# The chat program (QUEUES LA87): gp10x_chat with both seams filled. Its records are the launch-list templates (LA85,
# gp10x_lists.asm with p106/lists/gp10x_lists_tpl.inc.gz: the prompt's first, middle and last 4-token pass, its last
# pass of 3 and of 2 tokens, any 1-token pass, on nine cards), each pass's list made from its card's template for the
# pass's shape and position; every template's input kinds are p106/lists/lists_kinds.inc (lists_kinds.py); the start
# state is the port's own (LA86, gp10x_fresh.asm: every buffer zeroed, the pool tables as the server's warm-up leaves
# them; start_state.py inc says which buffer holds the tables). Each cubin the templates need becomes one module of
# their kernels (p106/lists/modules.txt, p106/lists/kernels/); the input code (gp10x_inputs.asm, gp10x_ple.asm,
# gp10x_rng.asm) and the text side (gp10x_chat_text.asm with upstream's tokenizer) are linked in, and LA79's
# gp10x_resume.asm (dma_any) in the reply test's order (gp10x_state_lo.o first, gp10x_state_hi.o and gp10x_resume.o
# last). No file of Miner Llama's run is read when the program runs, only the shards. In the build image:
#   CUBINS=<Miner Llama's sm_61 cubins and the port's llmasm_router.sm_61.cubin (tools/cublas_probe/build.sh)>
#   KTABLE=<kernel_named.tsv> RUN=<census r15: launches.tsv, allocs.tsv> PINC=<census r15's prompt_inputs.inc
#   (prompt_inputs.py --reply: the shards' row places, the n-gram parameters, the warm-up's passes)>
#   p106/rig/build_chat.sh <out>
# On the rig: ./gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
CUBINS=${CUBINS:?} KTABLE=${KTABLE:?} RUN=${RUN:?} PINC=${PINC:?}
mkdir -p "$out"
tmp=$(mktemp -d)
mkdir -p "$tmp/inc"
cp "$PINC" "$tmp/inc/prompt_inputs.inc"
cp p106/lists/lists_kinds.inc "$tmp/inc/lists_kinds.inc"
zcat p106/lists/gp10x_lists_tpl.inc.gz > "$tmp/inc/gp10x_lists_tpl.inc"
python3 -I p106/tools/launch_census/start_state.py inc "$RUN" "$KTABLE" "$PINC" "$tmp/inc/start_state.inc" > /dev/null
# the includes agree: every card's pool tables buffer is one of its templates' buffers, and every template has as many
# input kinds as it has inputs
python3 -I - "$tmp/inc/start_state.inc" "$tmp/inc/gp10x_lists_tpl.inc" "$tmp/inc/lists_kinds.inc" <<'PY'
import re, sys
ss, tpl, lk = (open(p, encoding="utf-8").read() for p in sys.argv[1:4])
tabs = re.search(r"fr_tabs:[^\n]*\n((?:\s+dq [^\n]*\n)+)", ss).group(1)
tabs = [int(v.split(",")[0].split()[1], 0) for v in tabs.strip().split("\n")]
bad = 0
for k, a in enumerate(tabs):
    regs = re.search(rf"lt_reg_c{k}:[^\n]*\n((?:\s+dq [^\n]*\n)+)", tpl).group(1)
    addrs = [int(r.split(",")[3], 0) for r in regs.strip().split("\n")]
    if addrs.count(a) != 1:
        print(f"card {k}: the pool tables' buffer {a:#x} is not one of the templates' buffers"); bad += 1
for kind in ("F", "M", "L4", "L3", "L2", "D"):
    for k in range(9):
        nin = int(re.search(rf"lt_{kind}_c{k}_rec:[^\n]*\n(?:\s+dq [^\n]*\n){{4}}\s+dq lt_{kind}_c{k}_pin, (\d+)",
                            tpl).group(1))
        nk = len(re.search(rf"lk_{kind}_c{k}:[^\n]*\n((?:    dq [^\n]*\n)*)", lk).group(1).strip().split("\n"))
        if nin != nk:
            print(f"{kind} card {k}: {nin} inputs, {nk} kinds"); bad += 1
if bad:
    sys.exit(1)
print("includes: the pool tables' buffer of every card is a template buffer; 54 templates, every input a kind")
PY
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I shared/ -I p106/chat/ -I $tmp/inc/"
tinc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
objs=""
nk=0
while read -r c; do
    [ -n "$c" ] || continue
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" "llmod_${c#llama-server.}" \
        "$tmp/$c.mod.asm" --only "p106/lists/kernels/kernels_$c.txt" > /dev/null
    nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
    objs="$objs $tmp/$c.mod.o"
    nk=$((nk + $(wc -l < "p106/lists/kernels/kernels_$c.txt")))
done < p106/lists/modules.txt
echo "modules: $(wc -l < p106/lists/modules.txt) cubins, $nk kernels"
for f in nvrm_gp10x gp10x_launch gp10x_module gp10x_split gguf_p106 gp10x_load gp10x_inputs gp10x_ple gp10x_rng \
        gp10x_lists gp10x_fresh gp10x_resume gp10x_state_lo gp10x_state_hi; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $tinc -o "$tmp/chat_text.o" 00-engine/kernels/sm61/gp10x_chat_text.asm
nasm -f elf64 -Werror $tinc -o "$tmp/chat_conv.o" 00-engine/kernels/sm61/gp10x_chat_conv.asm
# LA99: the keep-alive block (p106/kernels_src/keepalive.ptx, imported once as p106/chat/keepalive.mod.asm)
nasm -f elf64 -Werror $inc -o "$tmp/keepalive.o" p106/chat/keepalive.mod.asm
nasm -f elf64 -Werror $tinc -o "$tmp/tokenizer.o" shared/tokenizer.asm
python3 -I p106/tools/launch_census/gen_prompt_test.py > /dev/null
python3 -I p106/tools/launch_census/gen_reply_test.py > /dev/null
python3 -I p106/tools/launch_census/gen_chat.py > /dev/null
# shellcheck disable=SC2086
nasm -f elf64 -Werror $inc ${CHAT_DEFS:-} -o "$tmp/chat.o" p106/chat/gp10x_chat.asm   # CHAT_DEFS=-DTIMELINE: LA99's
# shellcheck disable=SC2086
ld -static -nostdlib -o "$out/gp10x_chat" "$tmp/gp10x_state_lo.o" "$tmp/chat.o" $objs "$tmp/gp10x_module.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o" \
    "$tmp/gp10x_inputs.o" "$tmp/gp10x_ple.o" "$tmp/gp10x_rng.o" "$tmp/gp10x_lists.o" "$tmp/gp10x_fresh.o" \
    "$tmp/chat_text.o" "$tmp/chat_conv.o" "$tmp/tokenizer.o" "$tmp/keepalive.o" "$tmp/gp10x_state_hi.o" "$tmp/gp10x_resume.o"
python3 -I scripts/check_isa.py --profile kbl "$out/gp10x_chat"
md5sum "$out/gp10x_chat"
rm -rf "$tmp"
