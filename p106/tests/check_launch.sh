#!/usr/bin/env bash
# Pascal launch layer (00-engine/kernels/sm61/gp10x_launch.asm) against a C reference built on NVIDIA's headers.
# In the build image (gcc comes with the CUDA devel image). Exit 0 when the committed field table is current and
# every descriptor and command word matches.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
python3 -I p106/tools/gen_qmd.py p106/tests/headers/clc1c0qmd.h "$tmp/qmd_v02_01.inc" >/dev/null
cmp -s "$tmp/qmd_v02_01.inc" 00-engine/kernels/sm61/qmd_v02_01.inc && echo "qmd_v02_01.inc: current" \
    || { echo "qmd_v02_01.inc: OUT OF DATE (rerun p106/tools/gen_qmd.py)"; exit 1; }
nasm -Werror -f elf64 -I 00-engine/kernels/sm61/ -o "$tmp/launch.o" 00-engine/kernels/sm61/gp10x_launch.asm
nasm -Werror -f elf64 -I 00-engine/kernels/sm61/ -o "$tmp/harness.o" p106/tests/qmd_push_harness.asm
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/launch.o"
gcc -O1 -Wall -Wno-unused-function -I p106/tests/headers -o "$tmp/oracle" p106/tests/qmd_push_oracle.c
python3 -I scripts/check_isa.py --profile kbl "$tmp/launch.o" | head -n 1
python3 -I p106/tests/qmd_push_test.py "$tmp/harness" "$tmp/oracle"
python3 -I p106/tests/cbuf0_test.py "$tmp/harness" p106/kernels_src/cbuf0_probe.ptx
# the smoke kernel: NASM source rebuilds the bytes ptxas produced for p106/kernels_src/smoke.ptx
nasm -Werror -f elf64 -I 00-engine/kernels/sm61/ -o "$tmp/smoke.o" 00-engine/kernels/sm61/smoke_sm61.asm
objcopy -O binary -j .rodata "$tmp/smoke.o" "$tmp/smoke_sm61.bin"
(cd "$tmp" && sha256sum -c "$root/p106/tests/smoke_sm61.sha256")
rm -rf "$tmp"
