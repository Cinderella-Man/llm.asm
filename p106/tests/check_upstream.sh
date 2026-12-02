#!/usr/bin/env bash
# Build upstream's Linux engine binaries and run its CPU test suites, in the build image (p106/docker).
# The bare-metal EFI image is left out: it embeds a model from a local path and targets Ampere only.
# Usage (repository root): p106/tests/check_upstream.sh   -> prints a summary, exit 0 when everything passes.
set -u
cd "$(dirname "$0")/../../00-engine"
bins="asm-llm-gpu qwen35 multi-arch asm-llm-server llm-asm asm-llm-gpu-os"
fail=0
for b in $bins; do
    if make -j8 "bin/$b" > "/tmp/build_$b.log" 2>&1; then echo "build $b: ok ($(stat -c %s bin/$b) bytes)"; else echo "build $b: FAILED"; tail -n 5 "/tmp/build_$b.log"; fail=1; fi
done
for b in $bins; do
    [ -f "bin/$b" ] || continue
    if readelf -lW "bin/$b" | grep -q INTERP; then echo "static $b: FAILED (dynamic)"; fail=1
    elif readelf -lW "bin/$b" | grep GNU_STACK | grep -q RWE; then echo "static $b: FAILED (executable stack)"; fail=1
    else echo "static $b: ok"; fi
done
for t in runtime/http-server runtime/cli runtime/scheduler; do
    if make -C "$t" test > "/tmp/test_${t//\//_}.log" 2>&1; then
        echo "test $t: ok ($(grep -Eo 'Ran [0-9]+ tests?' "/tmp/test_${t//\//_}.log" | tail -n 1))"
    else
        echo "test $t: FAILED"; tail -n 8 "/tmp/test_${t//\//_}.log"; fail=1
    fi
done
[ "$fail" = 0 ] && echo "check_upstream: PASS" || echo "check_upstream: FAIL"
exit $fail
