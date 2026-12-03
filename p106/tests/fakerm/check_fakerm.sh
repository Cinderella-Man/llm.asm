#!/usr/bin/env bash
# The Pascal driver layer (00-engine/kernels/sm61/nvrm_gp10x.asm) against a fake NVIDIA driver and GPU front end
# (p106/tests/fakerm/fakerm.c, built on NVIDIA's 580.178.04 headers): no card needed. In the build image:
#   OGKM=<checkout of open-gpu-kernel-modules at 580.178.04> p106/tests/fakerm/check_fakerm.sh
# Exit 0 when the test program runs through, the log passes check_fakerm.py, and each negative control (a layer
# with a known Pascal mistake) is refused.
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
OGKM=${OGKM:?set OGKM to an open-gpu-kernel-modules 580.178.04 checkout}
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
fail=0

cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
cflags+=(-I p106/tests/headers)    # last: only clc1c0qmd.h (open-gpu-doc) is taken from there
gcc "${cflags[@]}" -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c || exit 1

build() {   # build <driver layer .asm> <out> [extra objects]
    nasm -f elf64 -Werror $inc -o "$tmp/nvrm.o" "$1" || return 1
    nasm -f elf64 -Werror $inc -o "$tmp/launch.o" 00-engine/kernels/sm61/gp10x_launch.asm
    nasm -f elf64 -Werror $inc -o "$tmp/smoke.o" 00-engine/kernels/sm61/smoke_sm61.asm
    nasm -f elf64 -Werror $inc -o "$tmp/test.o" p106/tests/fakerm/gp10x_driver_test.asm
    ld -static -nostdlib -o "$2" "$tmp/test.o" "$tmp/nvrm.o" "$tmp/launch.o" "$tmp/smoke.o" ${3:-}
}
# the Ampere layer has no g_gpu_verbose (the Pascal layer's progress switch): a stub for that build
printf 'section .bss\nglobal g_gpu_verbose\ng_gpu_verbose: resd 1\n' > "$tmp/verbose_stub.asm"
nasm -f elf64 -o "$tmp/verbose_stub.o" "$tmp/verbose_stub.asm"

echo "== the Pascal driver layer"
build 00-engine/kernels/sm61/nvrm_gp10x.asm "$tmp/test" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/nvrm.o" | head -n 1
objcopy -O binary -j .rodata "$tmp/smoke.o" "$tmp/smoke.bin"
"$tmp/fakerm" "$tmp/log.jsonl" "$tmp/test" > "$tmp/out.txt"
cat "$tmp/out.txt"
python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/log.jsonl" "$tmp/out.txt" "$OGKM" "$tmp/smoke.bin" || fail=1
cp "$tmp/log.jsonl" "${FAKERM_LOG:-/dev/null}" 2>/dev/null

# several cards in one process: the rigs' nine, and three (the smallest count the project supports)
for n in 9 3; do
    echo "== $n cards"
    nasm -f elf64 -Werror $inc -DN_CARDS=$n -o "$tmp/multi.o" p106/tests/fakerm/gp10x_multi_test.asm
    ld -static -nostdlib -o "$tmp/multi" "$tmp/multi.o" "$tmp/nvrm.o" "$tmp/launch.o" "$tmp/smoke.o"
    FAKERM_CARDS=$n "$tmp/fakerm" "$tmp/multi.jsonl" "$tmp/multi" > "$tmp/multi.txt"
    cat "$tmp/multi.txt"
    python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/multi.jsonl" "$tmp/multi.txt" "$OGKM" "$tmp/smoke.bin" --multi $n || fail=1
done
build 00-engine/kernels/sm61/nvrm_gp10x.asm "$tmp/test" || exit 1

# the CPU-free hop: 64 KiB through every card, each card waiting on the one before's semaphore in a shared host buffer
hoprun() {  # hoprun <n> <driver .o> <test .asm> <log> <out>
    nasm -f elf64 -Werror $inc -DN_CARDS=$1 ${HOPDEF:-} -o "$tmp/hop.o" "$3" || return 1
    ld -static -nostdlib -o "$tmp/hop" "$tmp/hop.o" "$2" "$tmp/launch.o"
    FAKERM_CARDS=$1 FAKERM_TIMEOUT=${HOP_TIMEOUT:-60} "$tmp/fakerm" "$4" "$tmp/hop" > "$5"
}
for n in 9 3; do
    echo "== the hop, $n cards"
    hoprun $n "$tmp/nvrm.o" p106/tests/fakerm/gp10x_hop_test.asm "$tmp/hop.jsonl" "$tmp/hop.txt"
    cat "$tmp/hop.txt"
    python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/hop.jsonl" "$tmp/hop.txt" "$OGKM" "$tmp/smoke.bin" --hop $n || fail=1
done
# the hop alone (-DHOP_ONLY): card 0's bytes put in its VRAM and the last card's checked outside the clock, new bytes
# each run; the negative control leaves card 0's VRAM as it was, so the old bytes arrive and the check must see it
for n in 2 3; do
    echo "== the hop alone, $n cards"
    HOPDEF=-DHOP_ONLY hoprun $n "$tmp/nvrm.o" p106/tests/fakerm/gp10x_hop_test.asm "$tmp/hop.jsonl" "$tmp/hop.txt"
    cat "$tmp/hop.txt"
    python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/hop.jsonl" "$tmp/hop.txt" "$OGKM" "$tmp/smoke.bin" --hop-only $n || fail=1
done
perl -0pe 's/    call    hop_prep  /    nop                /' p106/tests/fakerm/gp10x_hop_test.asm > "$tmp/hopo.asm"
if cmp -s "$tmp/hopo.asm" p106/tests/fakerm/gp10x_hop_test.asm; then
    echo "FAIL  negative control the hop alone without card 0's new bytes: nothing changed"; fail=1
elif HOPDEF=-DHOP_ONLY HOP_TIMEOUT=10 hoprun 2 "$tmp/nvrm.o" "$tmp/hopo.asm" "$tmp/negh.jsonl" "$tmp/negh.txt"; then
    echo "FAIL  negative control the hop alone without card 0's new bytes was accepted"; fail=1
elif grep -q "output differs" "$tmp/negh.txt"; then
    echo "ok    negative control the hop alone without card 0's new bytes refused: $(grep -m1 differs "$tmp/negh.txt")"
else
    echo "FAIL  negative control the hop alone without card 0's new bytes refused for another reason: $(tail -n 1 "$tmp/negh.txt")"; fail=1
fi
echo "== negative controls for the hop"
neghop() {  # neghop <name> <expected text> <perl on nvrm_gp10x.asm or ""> <perl on the test or "">
    cp 00-engine/kernels/sm61/nvrm_gp10x.asm "$tmp/hopn.asm"; cp p106/tests/fakerm/gp10x_hop_test.asm "$tmp/hopt.asm"
    [ -n "$3" ] && perl -0pi -e "$3" "$tmp/hopn.asm"
    [ -n "$4" ] && perl -0pi -e "$4" "$tmp/hopt.asm"
    if cmp -s "$tmp/hopn.asm" 00-engine/kernels/sm61/nvrm_gp10x.asm && cmp -s "$tmp/hopt.asm" p106/tests/fakerm/gp10x_hop_test.asm; then
        echo "FAIL  negative control $1: nothing changed"; fail=1; return; fi
    nasm -f elf64 -Werror $inc -o "$tmp/nvrm_h.o" "$tmp/hopn.asm" || { echo "FAIL  negative control $1 did not build"; fail=1; return; }
    if HOP_TIMEOUT=5 hoprun 9 "$tmp/nvrm_h.o" "$tmp/hopt.asm" "$tmp/negh.jsonl" "$tmp/negh.txt"; then
        echo "FAIL  negative control $1 was accepted"; fail=1
    elif grep -q "$2" "$tmp/negh.jsonl" "$tmp/negh.txt"; then
        why=$(grep -m1 -o "\"what\":\"[^\"]*" "$tmp/negh.jsonl" | cut -c9-)
        echo "ok    negative control $1 refused: ${why:-$(head -n 1 "$tmp/negh.txt")}"
    else
        echo "FAIL  negative control $1 refused for another reason: $(grep -m1 violation "$tmp/negh.jsonl")"; fail=1
    fi
}
neghop "the hop buffer not shared" "unmapped VA" 's/(gpu_share:\n)/$1    xor     eax, eax\n    ret\n/' ""
neghop "the owner's handle mapped on the next card, no duplicate" "into card" 's/    mov     \[rsp \+ NVOS46_HMEMORY\], r15d/    mov     [rsp + NVOS46_HMEMORY], r14d/' ""
neghop "the hop buffer in VRAM" "peer access" "" 's/    mov     edi, H_BYTES\n    mov     esi, SYS_CPU/    mov     edi, H_BYTES\n    mov     esi, GPU_ALLOC_CPU/'
neghop "no semaphore wait (the last card reads at once)" "hop mismatch\|timeout" "" 's/    call    gp10x_push_sem_acquire_geq          ; wait/    call    gp10x_push_sem_release              ; wait/'

# modules of compiled kernels: each of Miner Llama's cubins in MODULE_CUBINS imported, made into a module image, loaded,
# and every kernel launched with all its banks. The loader's negative controls run on the last one, which must have
# kernels with static shared memory and a bank 2 (llama-server.135, the flash-attention helpers, does; 102 does not)
modrun() {  # modrun <loader .asm> <cubin> <log> <out>: build the module test and run it on the fake driver
    nasm -f elf64 -Werror $inc -o "$tmp/loader.o" "$1" || return 1
    ld -static -nostdlib -o "$tmp/mtest" "$tmp/mtest.o" "$tmp/loader.o" "$tmp/module.o" "$tmp/nvrm.o" "$tmp/launch.o"
    FAKERM_TIMEOUT=10 "$tmp/fakerm" "$3" "$tmp/mtest" > "$4"
}
for MODULE_CUBIN in ${MODULE_CUBINS:-}; do
    echo "== module $(basename "$MODULE_CUBIN")"
    zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$MODULE_CUBIN" "$tmp/imported.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$MODULE_CUBIN" "$tmp/imported.asm" test_module "$tmp/module.asm"
    nasm -f elf64 -Werror $inc -o "$tmp/module.o" "$tmp/module.asm"
    nasm -f elf64 -Werror $inc -o "$tmp/loader.o" 00-engine/kernels/sm61/gp10x_module.asm
    nasm -f elf64 -Werror $inc -o "$tmp/mtest.o" p106/tests/fakerm/gp10x_module_test.asm
    ld -static -nostdlib -o "$tmp/mtest" "$tmp/mtest.o" "$tmp/loader.o" "$tmp/module.o" "$tmp/nvrm.o" "$tmp/launch.o"
    python3 -I scripts/check_isa.py --profile kbl "$tmp/loader.o" | head -n 1
    "$tmp/fakerm" "$tmp/mod.jsonl" "$tmp/mtest" > "$tmp/mod.txt"
    cat "$tmp/mod.txt"
    python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/mod.jsonl" "$tmp/mod.txt" "$OGKM" "$MODULE_CUBIN" --module "$MODULE_CUBIN" || fail=1
done
# one compiled kernel with real data: fill_kernel<float> from FILL_CUBIN (llama-server.124); the fake GPU does not run
# it, so the test must report "not written" (exit 3) after a launch whose parameters are the ones it set
if [ -n "${FILL_CUBIN:-}" ]; then
    echo "== fill_kernel<float> from $(basename "$FILL_CUBIN"), found by name"
    zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$FILL_CUBIN" "$tmp/fill.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$FILL_CUBIN" "$tmp/fill.asm" test_module "$tmp/fill.mod.asm" > /dev/null
    nasm -f elf64 -Werror $inc -o "$tmp/fill.mod.o" "$tmp/fill.mod.asm"
    nasm -f elf64 -Werror $inc -o "$tmp/loader.o" 00-engine/kernels/sm61/gp10x_module.asm
    nasm -f elf64 -Werror $inc -o "$tmp/ftest.o" p106/tests/fakerm/gp10x_fill_test.asm
    ld -static -nostdlib -o "$tmp/ftest" "$tmp/ftest.o" "$tmp/loader.o" "$tmp/fill.mod.o" "$tmp/nvrm.o" "$tmp/launch.o"
    "$tmp/fakerm" "$tmp/fill.jsonl" "$tmp/ftest" > "$tmp/fill.txt"; frc=$?
    cat "$tmp/fill.txt"
    python3 -I - "$tmp/fill.jsonl" "$tmp/fill.txt" "$frc" <<'PY' || fail=1
import json, sys
ev = [json.loads(l) for l in open(sys.argv[1])]
la = [e for e in ev if e["ev"] == "launch"]
dmas = [e for e in ev if e["ev"] == "map_dma"]
vram = [d["va"] for d in dmas if d["of"] == "NV01_MEMORY_LOCAL_USER" and d["length"] == 65536 * 4]
viol = [e for e in ev if e["ev"] == "violation"]
ok = (sys.argv[3] == "3" and "was not written" in open(sys.argv[2]).read() and len(la) == 1 and not viol
      and la[0]["grid"] == [256, 1, 1] and la[0]["block"] == [256, 1, 1] and la[0]["param0"] in vram
      and la[0]["param1"] == 65536 and la[0]["release0"] == 1)
print(("ok    " if ok else "FAIL  ") + "fill_kernel<float> found by name and launched over 65,536 floats of VRAM "
      "(grid 256 x 256, dst in VRAM, k = 65,536); not run by the fake GPU, so reported as not written")
sys.exit(0 if ok else 1)
PY
fi
if [ -n "${MODULE_CUBINS:-}" ]; then   # a launch graph of every kernel of the last module, run three times with patches
    echo "== a launch graph of $(basename "$MODULE_CUBIN"), three runs"
    nasm -f elf64 -Werror $inc -o "$tmp/graph.o" 00-engine/kernels/sm61/gp10x_graph.asm
    nasm -f elf64 -Werror $inc -o "$tmp/gtest.o" p106/tests/fakerm/gp10x_graph_test.asm
    nasm -f elf64 -Werror $inc -o "$tmp/loader.o" 00-engine/kernels/sm61/gp10x_module.asm
    ld -static -nostdlib -o "$tmp/gtest" "$tmp/gtest.o" "$tmp/graph.o" "$tmp/loader.o" "$tmp/module.o" "$tmp/nvrm.o" "$tmp/launch.o"
    python3 -I scripts/check_isa.py --profile kbl "$tmp/graph.o" | head -n 1
    "$tmp/fakerm" "$tmp/graph.jsonl" "$tmp/gtest" > "$tmp/graph.txt"
    cat "$tmp/graph.txt"
    python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/graph.jsonl" "$tmp/graph.txt" "$OGKM" "$MODULE_CUBIN" --graph "$MODULE_CUBIN" || fail=1
    neggraph() {    # neggraph <name> <expected text> <perl substitution on gp10x_graph.asm>
        perl -0pe "$3" 00-engine/kernels/sm61/gp10x_graph.asm > "$tmp/mgraph.asm"
        cmp -s "$tmp/mgraph.asm" 00-engine/kernels/sm61/gp10x_graph.asm && { echo "FAIL  negative control $1: nothing changed"; fail=1; return; }
        nasm -f elf64 -Werror $inc -o "$tmp/graph_m.o" "$tmp/mgraph.asm"
        ld -static -nostdlib -o "$tmp/gneg" "$tmp/gtest.o" "$tmp/graph_m.o" "$tmp/loader.o" "$tmp/module.o" "$tmp/nvrm.o" "$tmp/launch.o"
        FAKERM_TIMEOUT=10 "$tmp/fakerm" "$tmp/gneg.jsonl" "$tmp/gneg" > "$tmp/gneg.txt" 2>&1
        if python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/gneg.jsonl" "$tmp/gneg.txt" "$OGKM" "$MODULE_CUBIN" --graph "$MODULE_CUBIN" > "$tmp/gneg.chk" 2>&1; then
            echo "FAIL  negative control $1 passed the check"; fail=1
        elif grep -q "$2" "$tmp/gneg.chk"; then
            echo "ok    negative control $1 refused: $(grep -m1 "^FAIL" "$tmp/gneg.chk" | cut -c7-120)"
        else
            echo "FAIL  negative control $1 refused for another reason: $(grep -m1 "^FAIL" "$tmp/gneg.chk")"; fail=1
        fi
    }
    echo "== negative controls for the graph"
    neggraph "no wait between launches" "WAIT_FOR_IDLE" 's/    mov     dword \[rax\], PUSH_INCR\(SUBCH_COMPUTE, NVC1C0_WAIT_FOR_IDLE, 1\)\n    mov     dword \[rax \+ 4\], 0\n    lea     r13, \[rax \+ 8\]/    mov     r13, rax/'
    neggraph "the patches not applied" "patched parameter" 's/    mov     eax, \[rsi\]\n    mov     \[rbp \+ rdx\], eax/    mov     eax, [rsi]/'
fi
if [ -n "${MODULE_CUBINS:-}" ]; then   # negative controls for the loader, on the last module: the check must fail
    echo "== negative controls for the module loader"
    negmod() {  # negmod <name> <expected text> <perl substitution on gp10x_module.asm>
        perl -0pe "$3" 00-engine/kernels/sm61/gp10x_module.asm > "$tmp/mload.asm"
        cmp -s "$tmp/mload.asm" 00-engine/kernels/sm61/gp10x_module.asm && { echo "FAIL  negative control $1: nothing changed"; fail=1; return; }
        modrun "$tmp/mload.asm" "$MODULE_CUBIN" "$tmp/negm.jsonl" "$tmp/negm.txt" || true
        if python3 -I p106/tests/fakerm/check_fakerm.py "$tmp/negm.jsonl" "$tmp/negm.txt" "$OGKM" "$MODULE_CUBIN" --module "$MODULE_CUBIN" > "$tmp/negm.chk" 2>&1; then
            echo "FAIL  negative control $1 passed the check"; fail=1
        elif grep -q "$2" "$tmp/negm.chk"; then
            echo "ok    negative control $1 refused: $(grep -m1 "^FAIL" "$tmp/negm.chk" | sed -e 's/^FAIL  //' -e 's/.*as loaded; //' | cut -c1-170)"
        else
            echo "FAIL  negative control $1 refused for another reason: $(grep -m1 "^FAIL" "$tmp/negm.chk" | cut -c1-200)"; fail=1
        fi
    }
    negmod "relocations against the zeroed part's base" "point" 's/(\.rl_init:\n    add     rax, \[r13 \+ )MR_GLOBAL_VA\]/${1}MR_GZERO_VA]/'
    negmod "the kernel's bank 2 not bound" "bank 2 not bound" 's/(\.bind2:\n    mov     rdi, r12\n    mov     esi, )2/${1}5/'
    negmod "every kernel at the module's first" "launched once" 's/    mov     rax, \[rbx \+ MK_CODE_OFF\]\n/    xor     eax, eax\n/'
    negmod "static shared memory left out" "smem" 's/    add     \[r14 \+ LP_SMEM\], eax/    nop/'
fi

# negative controls: each must be refused (fakerm exits non-zero)
neg() {     # neg <name> <expected violation text> <perl substitution on nvrm_gp10x.asm | "ampere">
    if [ "$3" = ampere ]; then src=00-engine/kernels/sm86/dense/nvrm.asm
    else src="$tmp/mut.asm"; perl -0pe "$3" 00-engine/kernels/sm61/nvrm_gp10x.asm > "$src"
         cmp -s "$src" 00-engine/kernels/sm61/nvrm_gp10x.asm && { echo "FAIL  negative control $1: the mutation changed nothing"; fail=1; return; }
    fi
    extra=""; [ "$3" = ampere ] && extra="$tmp/verbose_stub.o"
    build "$src" "$tmp/neg" "$extra" || { echo "FAIL  negative control $1 did not build"; fail=1; return; }
    if FAKERM_TIMEOUT=5 "$tmp/fakerm" "$tmp/neg.jsonl" "$tmp/neg" > "$tmp/neg.out" 2>&1; then
        echo "FAIL  negative control $1 was accepted"; fail=1
    elif grep -q "$2" "$tmp/neg.jsonl" "$tmp/neg.out"; then
        why=$(grep -m1 -o "\"what\":\"[^\"]*" "$tmp/neg.jsonl" | cut -c9-)
        echo "ok    negative control $1 refused: ${why:-$(head -n 1 "$tmp/neg.out")}"
    else
        echo "FAIL  negative control $1 refused for another reason: $(grep -m1 violation "$tmp/neg.jsonl")"; fail=1
    fi
}
echo "== negative controls"
neg "the Ampere layer as it is" "TURING_USERMODE_A" ampere
neg "the 610 driver's channel parameters" "NV_CHANNEL_ALLOC_PARAMS is 368" 's/(%include "nvrm_consts_r580.inc"[^\n]*\n)/$1%undef NVCHAN_SIZE\n%define NVCHAN_SIZE 376\n%undef NVCHAN_HUSERD_MEM\n%define NVCHAN_HUSERD_MEM 36\n%undef NVCHAN_USERD_OFF\n%define NVCHAN_USERD_OFF 72\n%undef NVCHAN_ENGINETYPE\n%define NVCHAN_ENGINETYPE 136\n/'
neg "USERD's in-page offset ignored" "timeout" 's/    add     rax, r13\n//'
neg "client USERD memory (the Ampere way)" "hUserdMemory set" 's/(    mov     eax, \[rbx \+ GPU_GPFIFO_HMEM\]\n    mov     \[rdx \+ NVCHAN_HOBJ_BUF\], eax\n)/$1    mov     [rdx + NVCHAN_HUSERD_MEM], eax\n/'
neg "an asynchronous subcontext" "SYNC" 's/NVCTXSHARE_FLAGS\], 0 /NVCTXSHARE_FLAGS], CTXSHARE_FLAGS_ASYNC /'
negm() {    # negm <name> <expected text> <perl substitution>: the nine-card test on a mutated layer
    perl -0pe "$3" 00-engine/kernels/sm61/nvrm_gp10x.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/nvrm_gp10x.asm && { echo "FAIL  negative control $1: the mutation changed nothing"; fail=1; return; }
    nasm -f elf64 -Werror $inc -o "$tmp/nvrm_m.o" "$tmp/mut.asm" || { echo "FAIL  negative control $1 did not build"; fail=1; return; }
    nasm -f elf64 -Werror $inc -DN_CARDS=9 -o "$tmp/multi.o" p106/tests/fakerm/gp10x_multi_test.asm
    ld -static -nostdlib -o "$tmp/negm" "$tmp/multi.o" "$tmp/nvrm_m.o" "$tmp/launch.o" "$tmp/smoke.o"
    if FAKERM_CARDS=9 FAKERM_TIMEOUT=5 "$tmp/fakerm" "$tmp/neg.jsonl" "$tmp/negm" > "$tmp/neg.out" 2>&1; then
        echo "FAIL  negative control $1 was accepted"; fail=1
    elif grep -q "$2" "$tmp/neg.jsonl" "$tmp/neg.out"; then
        why=$(grep -m1 -o "\"what\":\"[^\"]*" "$tmp/neg.jsonl" | cut -c9-)
        echo "ok    negative control $1 refused: ${why:-$(head -n 1 "$tmp/neg.out")}"
    else
        echo "FAIL  negative control $1 refused for another reason: $(grep -m1 violation "$tmp/neg.jsonl")"; fail=1
    fi
}
negm "nine cards sharing one high VA window" "overlaps one at" 's/    shl     rax, 36\n/    shl     rax, 0\n/'
negm "every card's device file taken from the last card opened" "mapped through" 's/    call    build_dev_path              ; P106/    nop                                 ; P106/'
neg "the copy engine's launch at a wrong method" "undefined\|not handled\|timeout\|mismatch" 's/NVM_HDR\(4, NVC1B5_LAUNCH_DMA, 1\)/NVM_HDR(4, NVC1B5_LAUNCH_DMA + 4, 1)/'
rm -rf "$tmp"
[ $fail = 0 ] && echo "check_fakerm: all passed" || echo "check_fakerm: FAILED"
exit $fail
