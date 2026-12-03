#!/usr/bin/env bash
# QUEUES LA14 on the rig, as root: the host's own costs (host_costs) with the CPU's energy-performance preference as it
# is, then with every core at "performance", then the preference put back as it was. Prints both tables side by side.
#   ./run_host_costs.sh [path to host_costs]
set -u
bin=${1:-./host_costs}
epp=(/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference)
before=$("$bin")
if [ -w "${epp[0]}" ]; then
    saved=(); for f in "${epp[@]}"; do saved+=("$(cat "$f")"); done
    for f in "${epp[@]}"; do echo performance > "$f"; done
    after=$("$bin")
    i=0; for f in "${epp[@]}"; do echo "${saved[$i]}" > "$f"; i=$((i + 1)); done
    echo "energy-performance preference: ${saved[0]} (as found, restored), then performance"
else
    after=""
    echo "energy-performance preference: not available here; one run"
fi
printf '%-34s %14s %14s\n' measure "as found" "performance"
paste <(printf '%s\n' "$before") <(printf '%s\n' "${after:-}") | awk -F'\t' '{split($1, a, " "); split($2, b, " ");
    printf "%-34s %10s %-3s %10s %-3s\n", a[1], a[2], a[3], b[2], b[3]}'
