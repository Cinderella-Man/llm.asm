#!/usr/bin/env bash
# Build p106/bench/host_costs.asm, check it uses only the Kaby Lake Celeron's instructions, and run it natively and
# under qemu-x86_64 -cpu "$RIG_CPU" (the build image's rig CPU model). Its numbers mean something only on the rig
# (QUEUES LA14); here the check is that every measure runs and prints a positive value. In the build image.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
nasm -f elf64 -Werror -o "$tmp/host_costs.o" p106/bench/host_costs.asm
ld -static -nostdlib -o "$tmp/host_costs" "$tmp/host_costs.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/host_costs.o" | head -n 1
for how in native qemu; do
    if [ $how = native ]; then out=$(timeout 120 "$tmp/host_costs"); else out=$(timeout 600 qemu-x86_64 -cpu "$RIG_CPU" "$tmp/host_costs"); fi
    n=$(printf '%s\n' "$out" | awk 'NF == 3 && $2 > 0' | wc -l)
    echo "== $how: $n of 9 measures"
    printf '%s\n' "$out" | sed 's/^/   /'
    [ "$n" = 9 ] || { echo "host_costs: FAIL ($how)"; exit 1; }
done
echo "host_costs: PASS (every measure ran natively and under the rig's CPU model; the numbers are the build host's)"
rm -rf "$tmp"
