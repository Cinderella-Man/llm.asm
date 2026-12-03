#!/usr/bin/env bash
# The dual-issue rules (p106/tools/sm61/dual.py, model/dual_rules.json) on Miner Llama v5's compiled code: learned on
# half the modules, held-out false alarms no more than recorded (46, sm61_hazards.md) and every control caught; the
# committed rules pass all the code. In the build image: LISTINGS=<nvdisasm listings> p106/tests/check_dual.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=$(python3 -I p106/tools/sm61/dual.py evaluate "$LISTINGS") || { echo "$out"; exit 1; }
echo "$out" | grep -v "^    "
fail=0
held=$(echo "$out" | sed -n 's/^\[product\] held out .*: \([0-9]*\) findings.*/\1/p')
[ -n "$held" ] && [ "$held" -le 46 ] || { echo "FAIL  held-out false alarms: ${held:-?} (recorded: 46)"; fail=1; }
n=$(echo "$out" | grep -c "^\[product\] control")
ok=$(echo "$out" | sed -n 's/^\[product\] control .*: caught \([0-9]*\) of \([0-9]*\)$/\1 \2/p' | awk '$1 == $2 && $2 > 0' | wc -l)
[ "$n" = 4 ] && [ "$ok" = 4 ] || { echo "FAIL  controls: $ok of $n caught in full"; fail=1; }
python3 -I p106/tools/sm61/dual.py check p106/tools/sm61/model/dual_rules.json "$LISTINGS" || fail=1
[ $fail = 0 ] && echo "dual: PASS" || { echo "dual: FAIL"; exit 1; }
