#!/usr/bin/env bash
# The port's own start state (QUEUES LA86, docs/start_state.md): gp10x_fresh.asm on the fake driver for every card of
# census r15, each buffer filled with 0xA5 first, then read back and checked against the census's window-1 "before"
# dumps (start_state.py check: the pool tables byte for byte; every other byte the dump's, or a warm-up leftover the
# port leaves zero); and the census's own account of those leftovers (start_state.py map: the pool tables equal the
# desk reference on every card, window 1 reads nothing it did not write first, every leftover written by the pass
# before any read, zeroed by its fills, or never touched). Three negative controls on card 0 must fail. In the build
# image, from the repository root:
#   OGKM=<open-gpu-kernel-modules 580.178.04> R15W1=<census r15: launches.tsv, allocs.tsv, snap/ with window 1's
#   "before" dumps> KTABLE=<kernel_named.tsv, kernel_structs.tsv beside it> PINC=<prompt_inputs.inc of r15
#   (prompt_inputs.py --reply)> p106/tests/load/check_fresh.sh
# Needs about 1 GB of memory a card at a time and as much free disk in TMPDIR.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ss=p106/tools/launch_census/start_state.py
python3 -I $ss inc "$R15W1" "$KTABLE" "$PINC" "$tmp/start_state.inc"
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I shared/ -I $tmp/"
for f in nvrm_gp10x gp10x_launch gp10x_inputs gp10x_fresh; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $inc -o "$tmp/test.o" p106/tests/load/gp10x_fresh_test.asm
link() { ld -static -nostdlib -o "$1" "$tmp/test.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_inputs.o" "$2"; }
link "$tmp/gp10x_fresh_test" "$tmp/gp10x_fresh.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/gp10x_fresh.o" | head -n 1
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c
# the census's account of every non-zero byte
python3 -I $ss map "$R15W1" "$KTABLE" --pinc "$PINC" --out "$tmp/leftovers.tsv" > "$tmp/map.txt"
sed -n '/^non-zero bytes/,$p' "$tmp/map.txt"
[ "$(grep -c "the warm-up's tables .*: equal$" "$tmp/map.txt")" = 9 ] || { echo "the pool tables are not the desk reference's"; exit 1; }
grep -q "READ first\|NOT covered" "$tmp/leftovers.tsv" && { echo "a leftover is read before the pass writes it"; exit 1; }
grep -q " 0  reads of nothing the pass wrote" "$tmp/map.txt" || { echo "window 1 reads bytes it did not write"; exit 1; }
# the port's start state, card by card
run_card() {    # run_card <binary> <card> -> the check's exit status
    mkdir -p "$tmp/img"
    if ! "$tmp/fakerm" "$tmp/log.jsonl" "$1" "$tmp/img" "$2" > "$tmp/run.txt"; then
        tail -n 3 "$tmp/run.txt"; rm -rf "$tmp/img"; return 1
    fi
    python3 -I $ss check "$R15W1" "$KTABLE" "$tmp/img" --cards "$2" > "$tmp/check.txt"
    local rc=$?
    rm -rf "$tmp/img"
    return $rc
}
fail=0
for k in 0 1 2 3 4 5 6 7 8; do
    if run_card "$tmp/gp10x_fresh_test" $k; then
        echo "card $k: $(tail -n 1 "$tmp/check.txt")"
    else
        echo "card $k: FAILED"; cat "$tmp/check.txt" 2>/dev/null | grep -v "all the dump's\|leftover bytes" | head; fail=1
    fi
done
[ $fail = 0 ] || exit 1
# negative controls: each must make card 0's check fail
neg() {     # neg <name> <perl substitution on gp10x_fresh.asm>
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_fresh.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_fresh.asm && { echo "negative control $1: nothing changed"; exit 1; }
    nasm -f elf64 -Werror $inc -o "$tmp/mut.o" "$tmp/mut.asm"
    link "$tmp/neg" "$tmp/mut.o"
    if run_card "$tmp/neg" 0; then echo "negative control $1: ACCEPTED - the check cannot tell"; exit 1; fi
    echo "negative control $1: refused ($(grep -c "differ" "$tmp/check.txt") buffers wrong)"
}
neg "(only the first MiB zeroed)" 's/(\.grow:\n    cmp     r15, r13\n)    jae     \.tables/$1    jmp     .tables/'
neg "(the members one row early)" 's/    lea     rdi, \[r12 \+ r14 \* 4\]/    lea     rdi, [r12 + r14 * 4 - 16]/'
neg "(no pool tables)" 's/    mov     r14, \[rbx \+ FR_ROWS\]\n/    xor     r14d, r14d\n/'
echo "start state: every card's buffers the dumps' but for the warm-up's leftovers; 3 negative controls refused"
