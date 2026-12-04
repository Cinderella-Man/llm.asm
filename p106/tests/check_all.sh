#!/usr/bin/env bash
# Every check of the P106 port that needs no card, in the build image (p106/docker), from the repository root:
#   OGKM=<open-gpu-kernel-modules 580.178.04 checkout> GGUFPY=<Miner Llama's gguf-py> CUBINS=<carved sm_61 cubins> \
#       [LISTINGS=<nvdisasm listings, for the hazard checks>] [LLAMA_SRC=<the fork's unicode sources and test vocabularies>] \
#       [LLAMA_TREE=<the fork's sources: common, include, ggml, src/*.h and src/llama-grammar.cpp (parameter names, the
#        prompt and grammar oracles)>] \
#       [CHAT_TEMPLATE=<a Qwen3.5 chat template, e.g. the fork's models/templates/Qwen3.5-4B.jinja (the grammar oracle)>] \
#       [FLASHNEXT_VOCAB=... FLASHNEXT_PROMPTS=... FLASHNEXT_IDS=... (Flash-Next's own vocabulary, check_flashnext_tok.sh)] \
#       [MASK_ORACLE_DIR=... AGENT_BODIES=... (with FLASHNEXT_VOCAB: the grammar mask against Miner Llama's, check_mask.sh)] \
#       [CHAT_ORACLE=<render_prompt> CHAT_R15=<census r15's files> (with FLASHNEXT_VOCAB, CHAT_TEMPLATE, MASK_ORACLE_DIR and
#        LLAMA_TREE: gp10x_chat's text side, check_chat_text.sh; its conversation, check_chat_loop.sh)] \
#       [CHAT_CUBINS=<Miner Llama's cubins and llmasm_router.sm_61.cubin> KTABLE=<kernel_named.tsv> CHAT_R15=... (gp10x_chat
#        built and its inputs made for r15's message, check_chat_inputs.sh; its hold and resume, check_chat_resume.sh)] \
#       [R15W1=<census r15: launches.tsv, allocs.tsv, snap/ with window 1's "before" dumps> KTABLE=<kernel_named.tsv>
#        PINC=<r15's prompt_inputs.inc> (with OGKM: the port's own start state against the dumps, check_fresh.sh)] \
#       [LISTS_WORK=<the censuses r15w1 r18a r18b r18c r19 r20a r20b r20c r20d with the cubin tables> (the lists made
#        again, check_lists.sh)] \
#       [DISK_IMAGES=<p106/own/disk_image.sh's output for 512 and 4096> (in the disk image, Dockerfile.disk, which has
#        QEMU: own.bin reads the table from the encrypted test disks through its AHCI driver, qemu_disk_test.sh)] \
#       p106/tests/check_all.sh
# Checks whose inputs are not given are skipped and named. Prints one line per check; exit 0 when all that ran passed.
# own_keyboard (own.bin's USB keyboard and line editor in QEMU, p106/own/qemu_kbd_test.sh) needs qemu-system-x86_64: it
# runs in the QEMU image (p106/docker/Dockerfile.qemu, the build image plus QEMU) and is skipped in the build image.
# own_network (own.bin's network in QEMU on an e1000, p106/own/qemu_net_test.sh: QEMU's user network, and the echo
# program through the layer) needs the same; own_network_tap (the DHCP decision against a router and a laptop on a tap)
# also QEMU_TAP=1, for a container started with --cap-add NET_ADMIN --device /dev/net/tun. own_chat (LA100: the chat's
# text code through own.bin's layer, hosted, its console a local TCP port) needs FLASHNEXT_VOCAB; own_chat_net (the same
# through the network console in QEMU) also QEMU_SYSTEM.
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
QEMU_SYSTEM=$(command -v qemu-system-x86_64 || true)
pass=0; failed=""; skipped=""
check() {   # check <name> <needs (space-separated variable names)> <command...>
    local name=$1 needs=$2 v t0
    shift 2
    for v in $needs; do
        if [ -z "${!v:-}" ]; then skipped="$skipped $name"; echo "skip  $name (no $v)"; return; fi
    done
    t0=$(date +%s)
    if "$@" > "$tmp/$name.log" 2>&1; then
        pass=$((pass + 1)); echo "ok    $name ($(( $(date +%s) - t0 )) s)"
    else
        failed="$failed $name"; echo "FAIL  $name: $(tail -n 3 "$tmp/$name.log" | tr '\n' ' ' | cut -c1-200)"
    fi
}
hazards() { # the committed rules on Miner Llama's own code: no more false alarms than recorded (910, sm61_hazards.md)
    local line n
    line=$(python3 -I p106/tools/sm61/sched.py check p106/tools/sm61/model/sched_rules.json.gz "$LISTINGS" | head -n 1)
    echo "$line"
    n=$(echo "$line" | sed -n 's/.*: \([0-9]*\) findings.*/\1/p')
    [ -n "$n" ] && [ "$n" -le 910 ]
}
check isa_probe        ""                    p106/tests/isa_probe.sh
check host_kbl         ""                    p106/tests/check_host_kbl.sh
check import_example   ""                    p106/tests/check_import_example.sh
check launch           ""                    p106/tests/check_launch.sh
check split            ""                    p106/tests/split/check_split.sh
check ple              ""                    p106/tests/ple/check_ple.sh
check rng              ""                    p106/tests/rng/check_rng.sh
check inputs           ""                    p106/tests/inputs/check_inputs.sh
check lists            ""                    p106/tests/lists/check_lists.sh
check expf             ""                    p106/tests/expf/check_expf.sh
check spec             ""                    p106/tests/spec/check_spec.sh
check pretok           "LLAMA_SRC"           p106/tests/pretok/check_pretok.sh
check bpe              "LLAMA_SRC GGUFPY"    p106/tests/bpe/check_bpe.sh
check taper            ""                    p106/tests/taper/check_taper.sh
check host_costs       ""                    p106/bench/check_host_costs.sh
check table_reads      "GGUFPY"              p106/bench/check_table_reads.sh
check timing           "OGKM"                p106/bench/check_timing.sh
check launch_cost      "OGKM"                p106/bench/check_launch_cost.sh
check pcie_bw          "OGKM"                p106/bench/check_pcie_bw.sh
check gguf             "GGUFPY"              p106/tests/gguf/check_gguf.sh
check kernel_meta      "CUBINS"              p106/tests/check_kernel_meta.sh
check kernel_params    "CUBINS"              p106/tests/check_kernel_params.sh
check fake_driver      "OGKM CUBINS"         env MODULE_CUBINS="$CUBINS/llama-server.102.sm_61.cubin $CUBINS/llama-server.135.sm_61.cubin" \
                                             FILL_CUBIN="$CUBINS/llama-server.124.sm_61.cubin" \
                                             p106/tests/fakerm/check_fakerm.sh
check loader           "OGKM GGUFPY"         p106/tests/load/check_load.sh
check fresh            "OGKM R15W1 KTABLE PINC" p106/tests/load/check_fresh.sh
check kernel_tests     "OGKM CUBINS"         p106/tests/fakerm/check_kernel_tests.sh
check grammar_oracle   "LLAMA_TREE CHAT_TEMPLATE" p106/tests/grammar/check_grammar_oracle.sh
check gbnf             "LLAMA_TREE"          p106/tests/gbnf/check_gbnf.sh
check flashnext_tok    "FLASHNEXT_VOCAB FLASHNEXT_PROMPTS FLASHNEXT_IDS" p106/tests/bpe/check_flashnext_tok.sh
check mask             "MASK_ORACLE_DIR FLASHNEXT_VOCAB AGENT_BODIES" p106/tests/gbnf/check_mask.sh
check first_light_kit  "OGKM CUBINS GGUFPY"  p106/rig/check_first_light.sh
check hazards          "LISTINGS"            hazards
check dual             "LISTINGS"            p106/tests/check_dual.sh
check chat_text        "FLASHNEXT_VOCAB CHAT_TEMPLATE CHAT_ORACLE MASK_ORACLE_DIR LLAMA_TREE" p106/tests/chat/check_chat_text.sh
check chat_loop        "FLASHNEXT_VOCAB CHAT_TEMPLATE CHAT_ORACLE MASK_ORACLE_DIR LLAMA_TREE" p106/tests/chat/check_chat_loop.sh
check chat_inputs      "CHAT_CUBINS KTABLE CHAT_R15" env CUBINS="${CHAT_CUBINS:-}" p106/tests/chat/check_chat_inputs.sh
check chat_resume      "CHAT_CUBINS KTABLE CHAT_R15" env CUBINS="${CHAT_CUBINS:-}" p106/tests/chat/check_chat_resume.sh
check own_xts          ""                    p106/tests/disk/check_xts.sh
check own_readonly     ""                    p106/tests/disk/check_readonly.sh
check own_disk         "DISK_IMAGES"         p106/own/qemu_disk_test.sh "$tmp/own_disk" "${DISK_IMAGES:-}"
check own_build        ""                    p106/own/build.sh "$tmp/own"
check own_keyboard     "QEMU_SYSTEM"         p106/own/qemu_kbd_test.sh "$tmp/own_kbd"
check own_network      "QEMU_SYSTEM"         p106/own/qemu_net_test.sh "$tmp/own_net" slirp layer
check own_network_tap  "QEMU_SYSTEM QEMU_TAP" p106/own/qemu_net_test.sh "$tmp/own_net_tap" router laptop
check own_chat         "FLASHNEXT_VOCAB"     p106/own/chat_desk_test.sh "$tmp/own_chat" "${FLASHNEXT_VOCAB:-}"
check own_chat_net     "QEMU_SYSTEM FLASHNEXT_VOCAB" env VOCAB="${FLASHNEXT_VOCAB:-}" p106/own/qemu_net_test.sh "$tmp/own_chat_net" chat chatint
echo "== $pass passed${failed:+; FAILED:$failed}${skipped:+; skipped:$skipped} (logs: $tmp)"
[ -z "$failed" ]
