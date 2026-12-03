#!/usr/bin/env bash
# The first-light kit on the fake driver: a dry run must pass, and two faults must be reported for what they are.
#   OGKM=... CUBINS=... p106/rig/check_first_light.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
p106/rig/build_first_light.sh "$tmp" || exit 1
# every program in the kit, as linked, uses only the Celeron's instructions
for f in "$tmp"/first_light/*; do
    file -b "$f" | grep -q ELF || continue
    r=$(python3 -I scripts/check_isa.py --profile kbl "$f" | head -n 1)
    case "$r" in *", 0 not on a Kaby Lake Celeron") ;; *) echo "FAIL  $r"; fail=1 ;; esac
done
[ "$fail" = 0 ] && echo "ok    every program in the kit uses only the Celeron's instructions"
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c || exit 1
cd "$tmp/first_light"
echo "== the dry run"
FAKERM="$tmp/fakerm" ./first_light.sh > "$tmp/dry.txt" 2>&1 && grep -q "== 0 step(s) failed" "$tmp/dry.txt" \
    && echo "ok    every step passed on 9 fake cards" || { echo "FAIL  the dry run"; cat "$tmp/dry.txt"; fail=1; }
echo "== a refused class"
FAKERM_FAIL_CLASS=c06f FAKERM="$tmp/fakerm" ./first_light.sh > "$tmp/f1.txt" 2>&1
grep -q "failed at step 23: allocating the compute channel" "$tmp/f1.txt" && grep -q "NV_ERR_INVALID_CLASS" "$tmp/f1.txt" \
    && echo "ok    reported as: $(grep -m1 "failed at step" "$tmp/f1.txt" | sed 's/^ *//')" \
    || { echo "FAIL  the refused class was not reported as such"; head -n 20 "$tmp/f1.txt"; fail=1; }
echo "== a card that never runs its channel"
LIMIT=5 FAKERM_NO_KICK=1 FAKERM="$tmp/fakerm" ./first_light.sh > "$tmp/f2.txt" 2>&1
grep -q "HUNG after 5 s. Last gpu_init step reported: gpu_init step 35" "$tmp/f2.txt" \
    && echo "ok    reported as: $(grep -m1 "HUNG" "$tmp/f2.txt" | sed 's/^ *//')" \
    || { echo "FAIL  the hang was not reported as such"; head -n 20 "$tmp/f2.txt"; fail=1; }
if [ -n "${GGUFPY:-}" ]; then
    echo "== the model step (MODEL=...): a three-shard model loaded on 9 fake cards and read back"
    first=$(cd "$root" && python3 -I p106/tests/load/load_test.py "$GGUFPY" --build-only "$tmp/model")
    MODEL="$tmp/model/$first" FAKERM="$tmp/fakerm" ./first_light.sh > "$tmp/m.txt" 2>&1
    grep -q "all verified" "$tmp/m.txt" && grep -q "== 0 step(s) failed" "$tmp/m.txt" \
        && echo "ok    $(grep -m1 "all verified" "$tmp/m.txt" | sed 's/^ *//')" \
        || { echo "FAIL  the model step"; tail -n 20 "$tmp/m.txt"; fail=1; }
    grep -q "ok: warm: " "$tmp/m.txt" \
        && echo "ok    the table step ran on it ($(grep -m1 "ok: warm: " "$tmp/m.txt" | sed 's/^ *ok: //'))" \
        || { echo "FAIL  the table step"; fail=1; }
fi
cp "$tmp/first_light.tar.gz" "$tmp/first_light.tar.gz.md5" "${KIT_OUT:-/tmp}/" 2>/dev/null
rm -rf "$tmp"
[ $fail = 0 ] && echo "check_first_light: all passed" || echo "check_first_light: FAILED"
exit $fail
