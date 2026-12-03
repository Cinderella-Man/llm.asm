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

build() {   # build <driver layer .asm> <out>
    nasm -f elf64 -Werror $inc -o "$tmp/nvrm.o" "$1" || return 1
    nasm -f elf64 -Werror $inc -o "$tmp/launch.o" 00-engine/kernels/sm61/gp10x_launch.asm
    nasm -f elf64 -Werror $inc -o "$tmp/smoke.o" 00-engine/kernels/sm61/smoke_sm61.asm
    nasm -f elf64 -Werror $inc -o "$tmp/test.o" p106/tests/fakerm/gp10x_driver_test.asm
    ld -static -nostdlib -o "$2" "$tmp/test.o" "$tmp/nvrm.o" "$tmp/launch.o" "$tmp/smoke.o"
}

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

# negative controls: each must be refused (fakerm exits non-zero)
neg() {     # neg <name> <expected violation text> <perl substitution on nvrm_gp10x.asm | "ampere">
    if [ "$3" = ampere ]; then src=00-engine/kernels/sm86/dense/nvrm.asm
    else src="$tmp/mut.asm"; perl -0pe "$3" 00-engine/kernels/sm61/nvrm_gp10x.asm > "$src"
         cmp -s "$src" 00-engine/kernels/sm61/nvrm_gp10x.asm && { echo "FAIL  negative control $1: the mutation changed nothing"; fail=1; return; }
    fi
    build "$src" "$tmp/neg" || { echo "FAIL  negative control $1 did not build"; fail=1; return; }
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
neg "the 610 driver's channel parameters" "NV_CHANNEL_ALLOC_PARAMS is 368" 's/%include "nvrm_consts_r580.inc"/%include "nvrm_consts.inc"\n%define PASCAL_CHANNEL_GPFIFO_A 0xc06f\n%define PASCAL_COMPUTE_B 0xc1c0\n%define PASCAL_DMA_COPY_B 0xc1b5\n%define USERD_C06F_GPPUT 140/'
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
neg "the copy engine's launch at a wrong method" "undefined\|not handled\|timeout\|mismatch" 's/%define NVC1B5_LAUNCH_DMA                       0x0300/%define NVC1B5_LAUNCH_DMA                       0x0304/'
rm -rf "$tmp"
[ $fail = 0 ] && echo "check_fakerm: all passed" || echo "check_fakerm: FAILED"
exit $fail
