#!/usr/bin/env bash
# The engine's host code on the P106 rig's CPU (Kaby Lake Celeron: SSE up to 4.2, no AVX/FMA/F16C/BMI), in the build
# image. Builds the SSE2 (kbl) variants, scans them with scripts/check_isa.py --profile kbl, runs the CPU tests natively
# and under qemu-x86_64 -cpu "$RIG_CPU", and compares with the AVX2 builds. Exit 0 when everything passes.
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
fail=0
step() { echo "== $*"; }
rig() { printf '#!/bin/sh\nexec qemu-x86_64 -cpu "$RIG_CPU" %s "$@"\n' "$1" > "$2"; chmod +x "$2"; }
isa() { python3 -I scripts/check_isa.py --profile kbl "$1" 2>/dev/null | head -n 1; python3 -I scripts/check_isa.py --profile kbl "$1" >/dev/null 2>&1 || fail=1; }
D=00-engine/kernels/sm86/dense
KBL="-Werror -f elf64 -I. -I../../../runtime/http-server -I../../../../shared -DSSE2=1"

step "qwen35 (the Qwen3.5/3.6 MoE engine) for kbl"
make -s -C 00-engine/kernels/sm86/qwen35-moe BUILD=build-kbl ASMFLAGS=-DSSE2=1 >/dev/null || fail=1
isa 00-engine/kernels/sm86/qwen35-moe/build-kbl/qwen35

step "the HTTP server (no SSE2 build needed)"
make -s -C 00-engine/runtime/http-server >/dev/null || fail=1
isa 00-engine/runtime/http-server/build/asm-llm-server

step "shared maths: test_math, SSE2 build natively and on the rig CPU, AVX2 build natively"
make -s BUILD=build-sse2 SSE2=1 build-sse2/test_math >/dev/null || fail=1
make -s BUILD=build-avx2 build-avx2/test_math >/dev/null || fail=1
isa build-sse2/test_math
rig "$root/build-sse2/test_math" /tmp/tm_rig
for b in build-avx2/test_math build-sse2/test_math /tmp/tm_rig; do
    python3 -I scripts/test_math.py "$b" >/tmp/tm.out 2>&1 && echo "$b: $(tail -n 1 /tmp/tm.out)" || { echo "$b: FAILED"; tail -n 3 /tmp/tm.out; fail=1; }
done

step "GGUF loader: test_gguf_loader, SSE2 build natively and on the rig CPU, AVX2 build natively"
make -s -C $D BUILD=build-kbl NASMFLAGS="$KBL" build-kbl/test_gguf_loader >/dev/null || fail=1
make -s -C $D BUILD=build-ref build-ref/test_gguf_loader >/dev/null || fail=1
isa $D/build-kbl/test_gguf_loader
rig "$root/$D/build-kbl/test_gguf_loader" /tmp/tg_rig
for b in $D/build-ref/test_gguf_loader $D/build-kbl/test_gguf_loader /tmp/tg_rig; do
    (cd $D && python3 -I test_gguf_loader.py "$( [ "${b#/}" = "$b" ] && echo "$root/$b" || echo "$b" )") >/tmp/tg.out 2>&1 \
        && echo "$b: $(tail -n 1 /tmp/tg.out)" || { echo "$b: FAILED"; tail -n 3 /tmp/tg.out; fail=1; }
done

step "the CLI (llm-asm: GGUF inspect, VRAM plan, chat front end): SSE2 build, its tests natively and on the rig CPU"
make -s -C 00-engine/runtime/cli BUILD=build-kbl ASMFLAGS="-Werror -f elf64 -I../../../shared/ -I../../kernels/sm86/dense/ -DSSE2=1" >/dev/null || fail=1
isa 00-engine/runtime/cli/build-kbl/llm-asm
rig "$root/00-engine/runtime/cli/build-kbl/llm-asm" /tmp/cli_rig
(cd 00-engine/runtime/cli && PYTHONDONTWRITEBYTECODE=1 python3 tests/test_cli.py "$root/00-engine/runtime/cli/build-kbl/llm-asm") >/tmp/cli.out 2>&1 \
    && echo "native: $(grep -E '^(Ran|OK)' /tmp/cli.out | tr '\n' ' ')" || { echo "native: FAILED"; tail -n 12 /tmp/cli.out; fail=1; }
# Under qemu the executable is a shell wrapper, so the two tests that read the file itself (readelf, a copy beside its
# siblings) cannot pass there; they pass natively above. Every other test must pass on the rig CPU.
(cd 00-engine/runtime/cli && PYTHONDONTWRITEBYTECODE=1 python3 tests/test_cli.py /tmp/cli_rig) >/tmp/cli.out 2>&1
errs=$(grep -E '^(ERROR|FAIL): ' /tmp/cli.out | sed 's/ (.*//; s/^[A-Z]*: //' | sort | tr '\n' ' ')
oks=$(grep -c '\.\.\. ok$' /tmp/cli.out)
if [ "$errs" = "test_installed_sibling_dispatch test_static_elf " ]; then
    echo "rig CPU: $oks tests ok; test_installed_sibling_dispatch and test_static_elf read the wrapper, not run here"
else
    echo "rig CPU: FAILED ($errs)"; fail=1
fi

step "FP16 conversions, exhaustive, against F16C (native)"
nasm -f elf64 -I shared/ -o /tmp/f16x.o p106/tests/f16_exhaustive.asm && ld -o /tmp/f16x /tmp/f16x.o || fail=1
/tmp/f16x || fail=1

step "FP32/FP16 row packers: SSE2 build against AVX2+F16C build (and the SSE2 build on the rig CPU)"
for v in ref kbl; do
    if [ $v = kbl ]; then F="$KBL -DLOADER_ROW_TEST"; else F="-Werror -f elf64 -I. -I../../../runtime/http-server -I../../../../shared -DLOADER_ROW_TEST"; fi
    mkdir -p /tmp/pr_$v
    (cd $D && nasm $F -o /tmp/pr_$v/gguf_loader.o gguf_loader.asm) || fail=1
    nasm -f elf64 -o /tmp/pr_$v/harness.o p106/tests/pack_rows_test.asm || fail=1
    objs="/tmp/pr_$v/harness.o /tmp/pr_$v/gguf_loader.o $D/build-$v/tokenizer_gguf.o $D/build-$v/tokenizer.o $D/build-$v/pretok.o $D/build-$v/syscalls.o $D/build-$v/math.o"
    ld -static -nostdlib -o /tmp/pr_$v/pack_rows $objs || fail=1
done
rig /tmp/pr_kbl/pack_rows /tmp/pr_rig
python3 -I p106/tests/pack_rows_test.py /tmp/pr_ref/pack_rows /tmp/pr_kbl/pack_rows /tmp/pr_rig || fail=1

[ "$fail" = 0 ] && echo "check_host_kbl: PASS" || echo "check_host_kbl: FAIL"
exit $fail
