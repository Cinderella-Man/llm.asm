#!/usr/bin/env bash
# Run each ISA probe natively and under qemu-x86_64 -cpu "$RIG_CPU"; print a table and fail on any surprise.
# Expected on the rig's CPU: SSE2 SSSE3 SSE41 SSE42 POPCNT LZCNT MOVBE run; AVX AVX2 FMA F16C BMI1 BMI2 fault.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-/tmp/isa_probe}
mkdir -p "$out"
has="SSE2 SSSE3 SSE41 SSE42 POPCNT LZCNT MOVBE"
lacks="AVX AVX2 FMA F16C BMI1 BMI2"
fail=0
printf '%-7s %-8s %-10s %s\n' probe native rig_cpu expected
for p in $has $lacks; do
    nasm -f elf64 -DPROBE_$p -o "$out/$p.o" "$here/isa_probe.asm" && ld -o "$out/$p" "$out/$p.o" || { echo "build $p failed"; exit 2; }
    "$out/$p" 2>/dev/null; n=$?
    qemu-x86_64 -cpu "$RIG_CPU" "$out/$p" 2>/dev/null; q=$?
    case " $has " in *" $p "*) want=0 ;; *) want=132 ;; esac
    [ "$q" = "$want" ] || fail=1
    printf '%-7s %-8s %-10s %s\n' "$p" "$n" "$q" "$want"
done
[ "$fail" = 0 ] && echo "isa_probe: PASS" || echo "isa_probe: FAIL"
exit $fail
