#!/usr/bin/env bash
# The speculative step's host draws (00-engine/kernels/sm61/gp10x_spec.asm) against Miner Llama's own functions
# (spec_oracle.cpp), in the build image, with libm's expf held to the SSE2 build the rig's Celeron uses.
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
for f in gp10x_spec gp10x_rng gp10x_expf; do
    nasm -f elf64 -Werror -o "$tmp/$f.o" 00-engine/kernels/sm61/$f.asm || exit 1
done
nasm -f elf64 -Werror -o "$tmp/harness.o" p106/tests/spec/spec_harness.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/gp10x_spec.o" "$tmp/gp10x_rng.o" "$tmp/gp10x_expf.o" || exit 1
g++ -O3 -DNDEBUG -std=c++17 -w -o "$tmp/oracle" p106/tests/spec/spec_oracle.cpp || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/gp10x_spec.o" | head -n 1
export GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA
python3 -I p106/tests/spec/spec_test.py "$tmp/harness" "$tmp/oracle" 40000 || fail=1
# the same records' first part under qemu with the rig's CPU model (glibc picks its SSE2 expf there by itself)
printf '#!/bin/sh\nexec qemu-x86_64 -cpu "%s" %s "$@" 2>/dev/null\n' "$RIG_CPU" "$tmp/harness" > "$tmp/h_rig"
printf '#!/bin/sh\nexec qemu-x86_64 -cpu "%s" %s "$@" 2>/dev/null\n' "$RIG_CPU" "$tmp/oracle" > "$tmp/o_rig"
chmod +x "$tmp/h_rig" "$tmp/o_rig"
env -u GLIBC_TUNABLES python3 -I p106/tests/spec/spec_test.py "$tmp/h_rig" "$tmp/o_rig" 4000 7 | sed 's/^/under the rig CPU model: /' || fail=1
# controls: each must be refused
control() { # <name> <perl substitution>
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_spec.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_spec.asm && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    nasm -f elf64 -Werror -o "$tmp/mut.o" "$tmp/mut.asm" && \
        ld -static -nostdlib -o "$tmp/mh" "$tmp/harness.o" "$tmp/mut.o" "$tmp/gp10x_rng.o" "$tmp/gp10x_expf.o"
    if python3 -I p106/tests/spec/spec_test.py "$tmp/mh" "$tmp/oracle" 4000 > "$tmp/c.txt"; then
        echo "FAIL  control '$1' was accepted"; fail=1
    else
        echo "control ($1): refused at $(head -c 60 "$tmp/c.txt")"
    fi
}
control "heap ties broken the other way" 's/    jbe     \.keep                       ; comp/    jb      .keep                       ; comp/'
control "a draw taken where p equals q" 's/    comiss  xmm0, xmm1\n    jae     \.accept/    comiss  xmm0, xmm1\n    ja      .accept/'
control "the grammar's rescaling left out" 's/%%scaled:\n    mulss   xmm0, \[rsp\]/%%scaled:/'
control "the softmax summed in float" 's/    cvtss2sd xmm0, xmm0\n    addsd   xmm0, \[rsp \+ 8\]/    addss   xmm0, [rsp + 8]\n    cvtss2sd xmm0, xmm0/'
rm -rf "$tmp"
[ $fail = 0 ] && echo "spec: PASS" || { echo "spec: FAIL"; exit 1; }
