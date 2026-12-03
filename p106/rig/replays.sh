#!/usr/bin/env bash
# LA55's replays of Miner Llama's launches on card 0: each test twice, then its negative control once (a CPU reference
# made wrong on purpose: it must report a difference). From the unpacked kit's replays/ folder, as root:
#   ./replays.sh                         on the real card
#   FAKERM=<path to fakerm> ./replays.sh a dry run on the fake driver (kernels do not run: every program exits 3)
# Exit 0 when every test passed and every control refused.
set -u
cd "$(dirname "$0")"
LIMIT=${LIMIT:-60}
fails=0
go() {          # go <program>: its output and exit code in $out and $rc
    if [ -n "${FAKERM:-}" ]; then
        out=$(FAKERM_CARDS=1 timeout "$LIMIT" "$FAKERM" "fakerm_$1.jsonl" "./$1" 2>&1); rc=$?
    else
        out=$(timeout "$LIMIT" "./$1" 2>&1); rc=$?
    fi
}
echo "replays, $(date '+%Y-%m-%d %H:%M:%S'), kit $(cat ../KIT_VERSION 2>/dev/null)"
while IFS=$'\t' read -r name idx what okl; do
    for k in 1 2; do
        go "$name"
        if [ -n "${FAKERM:-}" ]; then
            [ "$rc" = 3 ] && grep -q "not written" <<< "$out" && ok=1 || ok=0
        else
            [ "$rc" = 0 ] && grep -q "$okl" <<< "$out" && ok=1 || ok=0
        fi
        if [ "$ok" = 1 ]; then echo "ok    $name (launch $idx, $what), run $k: $(tail -n 1 <<< "$out")"
        else echo "FAIL  $name (launch $idx, $what), run $k, exit $rc: $(tail -n 2 <<< "$out" | tr '\n' ' ')"; fails=$((fails + 1)); fi
    done
    go "${name}_break"
    if [ -n "${FAKERM:-}" ]; then
        [ "$rc" = 3 ] && ok=1 || ok=0
    else
        [ "$rc" = 1 ] && grep -q "differs" <<< "$out" && ok=1 || ok=0
    fi
    if [ "$ok" = 1 ]; then echo "ok    ${name}_break refused: $(tail -n 1 <<< "$out")"
    else echo "FAIL  ${name}_break was not refused, exit $rc: $(tail -n 2 <<< "$out" | tr '\n' ' ')"; fails=$((fails + 1)); fi
done < replays.tsv
echo "== $fails failed"
exit $((fails > 0))
