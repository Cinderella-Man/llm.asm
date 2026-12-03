#!/usr/bin/env bash
# pcie_bw on the fake driver with 9 and 3 cards, in the build image: every card's 8 MiB come back right, every copy is
# made (8 + 8 per card alone, 8 per card together), no violation; a control with the comparison's source shifted must
# report the data differing. The times are for the rig.
#   OGKM=<open-gpu-kernel-modules 580.178.04> p106/bench/check_pcie_bw.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
for f in nvrm_gp10x gp10x_launch; do nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm" || exit 1; done
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c || exit 1
for n in 9 3; do
    nasm -f elf64 -Werror $inc -DN_CARDS=$n -o "$tmp/bw$n.o" p106/bench/pcie_bw.asm || exit 1
    ld -static -nostdlib -o "$tmp/pcie_bw$n" "$tmp/bw$n.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" || exit 1
    FAKERM_CARDS=$n "$tmp/fakerm" "$tmp/l$n.jsonl" "$tmp/pcie_bw$n" > "$tmp/o$n.txt"; rc=$?
    ok=$(grep -c "data ok" "$tmp/o$n.txt")
    cps=$(grep -c '"ev":"copy"' "$tmp/l$n.jsonl")
    v=$(grep -c '"ev":"violation"' "$tmp/l$n.jsonl")
    all=$(grep -c "^all $n cards at once" "$tmp/o$n.txt")
    if [ "$rc" = 0 ] && [ "$ok" = "$n" ] && [ "$cps" = $((24 * n)) ] && [ "$v" = 0 ] && [ "$all" = 1 ]; then
        echo "ok    $n cards: every card's data back right, $cps copies, no violation"
    else
        echo "FAIL  $n cards: exit $rc, $ok data ok, $cps copies, $v violations"; cat "$tmp/o$n.txt"; fail=1
    fi
done
python3 -I scripts/check_isa.py --profile kbl "$tmp/bw9.o" | head -n 1
# control: compare against the next word of the source; the check must say the data differs
perl -0pe 's/    mov     rsi, \[p_src \+ r12 \* 8\]\n    mov     rdi, \[p_dst \+ r12 \* 8\]\n    mov     ecx, BYTES \/ 8\n    repe    cmpsq/    mov     rsi, [p_src + r12 * 8]\n    add     rsi, 8\n    mov     rdi, [p_dst + r12 * 8]\n    mov     ecx, BYTES \/ 8 - 1\n    repe    cmpsq/' \
    p106/bench/pcie_bw.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" p106/bench/pcie_bw.asm && { echo "FAIL  the control changed nothing"; exit 1; }
nasm -f elf64 -Werror $inc -DN_CARDS=3 -o "$tmp/m.o" "$tmp/mut.asm" && ld -static -nostdlib -o "$tmp/m" "$tmp/m.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
FAKERM_CARDS=3 "$tmp/fakerm" "$tmp/m.jsonl" "$tmp/m" > "$tmp/m.txt"; rc=$?
if [ "$rc" = 2 ] && grep -q "DATA DIFFERS" "$tmp/m.txt"; then
    echo "control (the comparison shifted by a word): refused: exit 2, the data reported differing"
else
    echo "FAIL  control accepted (exit $rc)"; fail=1
fi
rm -rf "$tmp"
[ $fail = 0 ] && echo "pcie_bw: PASS" || { echo "pcie_bw: FAIL"; exit 1; }
