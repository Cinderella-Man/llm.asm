#!/usr/bin/env bash
# The kit's compiled-kernel tests that check outputs against the CPU, on the fake driver (which runs no kernels): the
# scale_f32 test built with -DSELFTEST emulates the kernel on the CPU from its own parameter block, so its reference,
# its fast-division constants and its position-by-position check all run and must agree; with -DSELFTEST_BREAK one
# value is corrupted and must be reported. The relu_sqr (4b) and quantize_q8_1 (4d) tests get the same; the quantizer's
# also a build that rounds its 744 planted exact ties the other way, which must pass. In the build image:
#   OGKM=<open-gpu-kernel-modules 580.178.04> CUBINS=<carved sm_61 cubins> p106/tests/fakerm/check_kernel_tests.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
for f in nvrm_gp10x gp10x_launch gp10x_module; do nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm" || exit 1; done
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
c=llama-server.34
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null || exit 1
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null || exit 1
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm" || exit 1
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c || exit 1
build() { # <name> <defines...>
    local n=$1; shift
    nasm -f elf64 -Werror $inc "$@" -o "$tmp/$n.o" p106/tests/fakerm/gp10x_scale_test.asm || exit 1
    ld -static -nostdlib -o "$tmp/$n" "$tmp/$n.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" || exit 1
}
build self -DSELFTEST
build broken -DSELFTEST -DSELFTEST_BREAK
"$tmp/fakerm" "$tmp/s.jsonl" "$tmp/self" > "$tmp/s.txt"; rc=$?
if [ "$rc" = 0 ] && grep -q "output ok" "$tmp/s.txt"; then
    echo "ok    scale_f32 emulated from its parameter block: $(grep -m1 "output ok" "$tmp/s.txt")"
else
    echo "FAIL  the self-test (exit $rc): $(cat "$tmp/s.txt")"; fail=1
fi
"$tmp/fakerm" "$tmp/b.jsonl" "$tmp/broken" > "$tmp/b.txt"; rc=$?
if [ "$rc" = 1 ] && grep -q "differs from the CPU" "$tmp/b.txt"; then
    echo "control (one value off by its last bit): refused: $(grep -m1 "differs" "$tmp/b.txt" | cut -c1-110)"
else
    echo "FAIL  the corrupted value was not reported (exit $rc)"; fail=1
fi
# the relu_sqr test the same way (cubin 51)
c=llama-server.51
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null || exit 1
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null || exit 1
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm" || exit 1
for v in "self -DSELFTEST" "broken -DSELFTEST -DSELFTEST_BREAK"; do
    set -- $v
    n=u$1; shift
    nasm -f elf64 -Werror $inc "$@" -o "$tmp/$n.o" p106/tests/fakerm/gp10x_unary_test.asm || exit 1
    ld -static -nostdlib -o "$tmp/$n" "$tmp/$n.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" || exit 1
done
"$tmp/fakerm" "$tmp/us.jsonl" "$tmp/uself" > "$tmp/us.txt"; rc=$?
if [ "$rc" = 0 ] && grep -q "output ok" "$tmp/us.txt"; then
    echo "ok    relu_sqr emulated: $(grep -m1 "output ok" "$tmp/us.txt")"
else
    echo "FAIL  the relu_sqr self-test (exit $rc): $(cat "$tmp/us.txt")"; fail=1
fi
"$tmp/fakerm" "$tmp/ub.jsonl" "$tmp/ubroken" > "$tmp/ub.txt"; rc=$?
if [ "$rc" = 1 ] && grep -q "differs from the CPU" "$tmp/ub.txt"; then
    echo "control (one relu_sqr value off by its last bit): refused: $(grep -m1 "differs" "$tmp/ub.txt" | cut -c1-90)"
else
    echo "FAIL  the corrupted relu_sqr value was not reported (exit $rc)"; fail=1
fi
# and the quantize_q8_1 test (cubin 30)
c=llama-server.30
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null || exit 1
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null || exit 1
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm" || exit 1
for v in "self -DSELFTEST" "broken -DSELFTEST -DSELFTEST_BREAK" "alt -DSELFTEST -DSELFTEST_ALT" "dry"; do
    set -- $v
    n=q$1; shift
    nasm -f elf64 -Werror $inc "$@" -o "$tmp/$n.o" p106/tests/fakerm/gp10x_quant_test.asm || exit 1
    ld -static -nostdlib -o "$tmp/$n" "$tmp/$n.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" || exit 1
done
"$tmp/fakerm" "$tmp/qs.jsonl" "$tmp/qself" > "$tmp/qs.txt"; rc=$?
if [ "$rc" = 0 ] && grep -q "output ok" "$tmp/qs.txt"; then
    echo "ok    quantize_q8_1 emulated as the kernel indexes it: $(grep -m1 "output ok" "$tmp/qs.txt")"
else
    echo "FAIL  the quantize_q8_1 self-test (exit $rc): $(cat "$tmp/qs.txt")"; fail=1
fi
"$tmp/fakerm" "$tmp/qb.jsonl" "$tmp/qbroken" > "$tmp/qb.txt"; rc=$?
if [ "$rc" = 1 ] && grep -q "differs from the CPU" "$tmp/qb.txt"; then
    echo "control (one quantized byte off by a bit): refused: $(grep -m1 "differs" "$tmp/qb.txt" | cut -c1-90)"
else
    echo "FAIL  the corrupted byte was not reported (exit $rc)"; fail=1
fi
"$tmp/fakerm" "$tmp/qa.jsonl" "$tmp/qalt" > "$tmp/qa.txt"; rc=$?
if [ "$rc" = 0 ] && grep -q "744 q near a rounding boundary, 744 of them the other neighbour" "$tmp/qa.txt"; then
    echo "ok    the 744 planted ties rounded the other way are accepted (either neighbour is right at a tie)"
else
    echo "FAIL  the ties rounded the other way (exit $rc): $(cat "$tmp/qa.txt")"; fail=1
fi
if ! grep -q "744 q near a rounding boundary, 0 of them" "$tmp/qs.txt"; then
    echo "FAIL  the self-test did not count the 744 planted ties: $(cat "$tmp/qs.txt")"; fail=1
fi
"$tmp/fakerm" "$tmp/qd.jsonl" "$tmp/qdry" > "$tmp/qd.txt"; rc=$?
if [ "$rc" = 3 ] && grep -q "was not written" "$tmp/qd.txt" && ! grep -q '"violation"' "$tmp/qd.jsonl"; then
    echo "ok    quantize_q8_1 dry run: launched once, no violation, output not written (no kernel runs here)"
else
    echo "FAIL  the quantize_q8_1 dry run (exit $rc)"; fail=1
fi
rm -rf "$tmp"
[ $fail = 0 ] && echo "kernel_tests: PASS" || { echo "kernel_tests: FAIL"; exit 1; }
