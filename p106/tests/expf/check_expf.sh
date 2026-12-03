#!/usr/bin/env bash
# gp10x_expf (00-engine/kernels/sm61/gp10x_expf.asm) against glibc's expf on every float, in the build image:
# natively with libm's ifunc held to its SSE2 build (as the rig's Celeron selects it), then slices under qemu with the
# rig's CPU model, then two controls: glibc's FMA build must differ (the check sees a one-bit difference) and a changed
# port must be refused.
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
nasm -f elf64 -Werror -o "$tmp/e.o" 00-engine/kernels/sm61/gp10x_expf.asm || exit 1
gcc -O2 -o "$tmp/all" p106/tests/expf/expf_all.c "$tmp/e.o" -lm -lpthread -z noexecstack || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/e.o" | head -n 1
t=$(nproc); [ "$t" -gt 16 ] && t=16
r=$(GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA "$tmp/all" "$t" | tail -n 1)
echo "every float, glibc's SSE2 build: $r"
case "$r" in "4294967296 inputs compared, 0 differ") ;; *) fail=1 ;; esac
# the two inputs where glibc's FMA build rounds differently, and the edges, under the rig's CPU model
for s in 0x42020000 0xc27c0000 0x00000000 0x80000000 0x42b00000 0xc2b00000 0xc2ce0000 0x7f800000 0xff800000; do
    r=$(qemu-x86_64 -cpu "$RIG_CPU" "$tmp/all" 8 "$s" 0x100000 2>/dev/null | tail -n 1)
    echo "under the rig CPU model, 2^20 floats from $s: $r"
    case "$r" in "1048576 inputs compared, 0 differ") ;; *) fail=1 ;; esac
done
# control 1: glibc's FMA build (the build host's own selection) is a different function on two inputs
r=$("$tmp/all" "$t" | tail -n 1)
echo "control, glibc's FMA build: $r"
case "$r" in *", 0 differ") echo "FAIL  the FMA build did not differ: the check may not be comparing what it says"; fail=1 ;; esac
# control 2: the port with its cubic's first two terms summed in the other order
perl -0pe 's/    mulsd   xmm1, xmm2\n    addsd   xmm0, xmm1                  ; y = z \* r2 \+ y/    addsd   xmm1, xmm1\n    mulsd   xmm1, xmm2\n    addsd   xmm0, xmm1/' \
    00-engine/kernels/sm61/gp10x_expf.asm > "$tmp/mut.asm"
cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_expf.asm && { echo "FAIL  the control changed nothing"; exit 1; }
nasm -f elf64 -Werror -o "$tmp/m.o" "$tmp/mut.asm" && gcc -O2 -o "$tmp/mall" p106/tests/expf/expf_all.c "$tmp/m.o" -lm -lpthread -z noexecstack
r=$(GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA "$tmp/mall" "$t" 0x3f000000 0x1000000 | tail -n 1)
echo "control, the cubic's term doubled: $r"
case "$r" in *", 0 differ") echo "FAIL  the changed port was accepted"; fail=1 ;; esac
rm -rf "$tmp"
[ $fail = 0 ] && echo "expf: PASS" || { echo "expf: FAIL"; exit 1; }
