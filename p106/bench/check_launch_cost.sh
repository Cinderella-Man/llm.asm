#!/usr/bin/env bash
# launch_cost on the fake driver, in the build image: it builds, uses only the Celeron's instructions, makes every
# launch it should (5 tries x (1 + 16 + 256 + 1,024) x 2 kinds) with no violation, and prints both kinds' lines.
#   OGKM=<open-gpu-kernel-modules 580.178.04> p106/bench/check_launch_cost.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
for f in nvrm_gp10x gp10x_launch; do nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm" || exit 1; done
nasm -f elf64 -Werror $inc -o "$tmp/lc.o" p106/bench/launch_cost.asm || exit 1
ld -static -nostdlib -o "$tmp/launch_cost" "$tmp/lc.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/lc.o" | head -n 1
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c || exit 1
"$tmp/fakerm" "$tmp/l.jsonl" "$tmp/launch_cost" > "$tmp/l.txt"; rc=$?
cat "$tmp/l.txt"
n=$(grep -c '"ev":"launch"' "$tmp/l.jsonl")
v=$(grep -c '"ev":"violation"' "$tmp/l.jsonl")
lines=$(grep -c "^launch cost" "$tmp/l.txt")
rm -rf "$tmp"
if [ "$rc" = 0 ] && [ "$n" = 12970 ] && [ "$v" = 0 ] && [ "$lines" = 8 ]; then
    echo "launch_cost: PASS ($n launches on the fake driver, 0 violations; its times are for the rig)"
else
    echo "launch_cost: FAIL (exit $rc, $n launches, $v violations, $lines lines)"; exit 1
fi
