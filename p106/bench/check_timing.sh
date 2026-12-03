#!/usr/bin/env bash
# The LA23 timing kernels: generated, assembled, read back by nvdisasm as the instructions and stalls intended, compared
# with the hazard checker's learned latencies, and run on the fake driver (which runs no kernels: "nothing written").
# In the build image: OGKM=<open-gpu-kernel-modules 580.178.04> p106/bench/check_timing.sh
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
python3 -I p106/tools/sm61/gen_timing.py "$tmp/timing.asm"
nasm -f bin $inc -o "$tmp/timing.bin" "$tmp/timing.asm"
python3 -I - "$tmp/timing.bin" <<'PY'
import subprocess, sys, re, os
sys.path.insert(0, "p106/tools/sm61")
import sass61
raw = open(sys.argv[1], "rb").read()
sys.path.insert(0, "p106/tools/sm61")
import gen_timing
ops = gen_timing.OPS
n = 15 * len(ops)
bad = 0
for k in range(n):
    code = raw[k * 768: (k + 1) * 768]                  # 21 bundles (672 bytes), at 256-byte steps: 768 apart
    open("/tmp/k.bin", "wb").write(code[:672])
    txt = subprocess.run(["nvdisasm", "-b", "SM61", "-hex", "/tmp/k.bin"], capture_output=True, text=True).stdout
    name, oid, setup, step, want, pair = ops[k // 15]
    s = k % 15 + 1
    ins = re.findall(r"/\*[0-9a-f]{4}\*/\s+([A-Z][A-Z0-9_.]*)", txt)
    words = [int(w, 16) for w in re.findall(r"/\* (0x[0-9a-f]{16}) \*/", txt)]
    stalls = []
    for b in range(0, len(words), 4):
        f, _ = sass61.ctrl_split(words[b])
        stalls += [sass61.ctrl_decode(x)["stall"] for x in f]
    base = name.split(".")[0]
    clocks = [i for i, m in enumerate(ins) if m.startswith("CS2R")]
    lo, hi = (clocks[0], clocks[1]) if len(clocks) == 2 else (0, 0)    # the chain lies between the two clock reads
    mine = [i for i, m in enumerate(ins) if lo < i < hi and m.split(".")[0] == base and (pair is None or base != "IADD")]
    if pair is None:
        ok = len(mine) == 48 and all(stalls[i] == s for i in mine)
    else:
        adds = [i for i, m in enumerate(ins) if lo < i < hi and m.split(".")[0] == "IADD"]
        ok = len(mine) == 24 and len(adds) == 24 and all(stalls[i] == s for i in mine) and all(stalls[i] == 15 for i in adds)
    ok = ok and "EXIT" in ins
    bad += not ok
    if not ok and bad < 4:
        print("kernel", k, name, s, "found", len(mine), sorted(set(ins)))
print(f"nvdisasm reads all {n} kernels as intended ({len(ops)} instructions x 15 stalls): {'yes' if not bad else 'NO (%d differ)' % bad}")
sys.exit(1 if bad else 0)
PY
python3 -I - <<'PY'
import gzip, json, sys
sys.path.insert(0, "p106/tools/sm61")
import sched
rules = sched.load_rules("p106/tools/sm61/model/sched_rules.json.gz")
for op, text in [("IADD", "IADD R0, R0, R1"), ("FFMA", "FFMA R0, R0, R1, R2"), ("XMAD", "XMAD R0, R0, R1, R2"),
                 ("IDP", "IDP.4A.S8.S8 R0, R1, R2, R0"), ("ISCADD", "ISCADD R0, R0, R1, 0x0"), ("FADD.FTZ", "FADD.FTZ R0, R0, R1")]:
    print(f"the hazard checker's learned distance, {op} -> {op}: {sched.latency(rules, text, op)} cycles "
          f"(the least ptxas used; the card's own latency is what LA23 measures)")
PY
nasm -f elf64 -Werror $inc -o "$tmp/timing.o" "$tmp/timing.asm"
for f in nvrm_gp10x gp10x_launch; do nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"; done
nasm -f elf64 -Werror $inc -o "$tmp/host.o" p106/bench/sm61_timing.asm
ld -static -nostdlib -o "$tmp/sm61_timing" "$tmp/host.o" "$tmp/timing.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/host.o" | head -n 1
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c
set +e
"$tmp/fakerm" "$tmp/t.jsonl" "$tmp/sm61_timing" > "$tmp/t.txt"; rc=$?
set -e
cat "$tmp/t.txt"
n=$(grep -c '"ev":"launch"' "$tmp/t.jsonl")
want=$(python3 -I -c "import sys; sys.path.insert(0, 'p106/tools/sm61'); import gen_timing; print(15 * len(gen_timing.OPS))")
[ "$rc" = 3 ] && [ "$n" = "$want" ] && grep -q "nothing written" "$tmp/t.txt" \
    && echo "timing: PASS ($n kernels launched on the fake driver, none run, as expected)" \
    || { echo "timing: FAIL (exit $rc, $n launches)"; exit 1; }
# the variable-latency kernels: chains with scoreboards, timed by the clock (sm61_vtiming.asm)
python3 -I p106/tools/sm61/gen_timing.py --variable "$tmp/vtiming.asm"
nasm -f bin $inc -o "$tmp/vtiming.bin" "$tmp/vtiming.asm"
python3 -I p106/bench/check_vtiming.py "$tmp/vtiming.bin" "$tmp"
# control: the same kernels with every chain step's wait removed must be refused (by the read-back and the checker)
sed 's/S61C(2,1,0,7,1,0)/S61C(2,1,0,7,0,0)/g' "$tmp/vtiming.asm" > "$tmp/vnowait.asm"
cmp -s "$tmp/vnowait.asm" "$tmp/vtiming.asm" && { echo "variable timing: the control changed nothing"; exit 1; }
nasm -f bin $inc -o "$tmp/vnowait.bin" "$tmp/vnowait.asm"
if python3 -I p106/bench/check_vtiming.py "$tmp/vnowait.bin" "$tmp" > "$tmp/vn.txt"; then
    echo "variable timing: the control without waits was accepted"; exit 1
fi
echo "control (no waits in the chains): refused; $(grep 'hazard checker' "$tmp/vn.txt")"
nasm -f elf64 -Werror $inc -o "$tmp/vtiming.o" "$tmp/vtiming.asm"
nasm -f elf64 -Werror $inc -o "$tmp/vhost.o" p106/bench/sm61_vtiming.asm
ld -static -nostdlib -o "$tmp/sm61_vtiming" "$tmp/vhost.o" "$tmp/vtiming.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/vhost.o" | head -n 1
set +e
"$tmp/fakerm" "$tmp/v.jsonl" "$tmp/sm61_vtiming" > "$tmp/v.txt"; rc=$?
set -e
cat "$tmp/v.txt"
n=$(grep -c '"ev":"launch"' "$tmp/v.jsonl")
want=$(python3 -I -c "import sys; sys.path.insert(0, 'p106/tools/sm61'); import gen_timing; print(2 * len(gen_timing.VOPS))")
[ "$rc" = 3 ] && [ "$n" = "$want" ] && grep -q "nothing written" "$tmp/v.txt" \
    && echo "variable timing: PASS ($n kernels launched on the fake driver, none run, as expected)" \
    || { echo "variable timing: FAIL (exit $rc, $n launches)"; exit 1; }
# the throughput kernels: many warps, independent chains (sm61_throughput.asm)
python3 -I p106/tools/sm61/gen_timing.py --throughput "$tmp/ttiming.asm"
nasm -f bin $inc -o "$tmp/ttiming.bin" "$tmp/ttiming.asm"
python3 -I p106/bench/check_ttiming.py "$tmp/ttiming.bin" "$tmp"
# control: the fixed-latency chains issued back to back (one chain instead of eight) must be refused by the checker
python3 -I - "$tmp" <<'PY'
import sys
sys.path.insert(0, "p106/tools/sm61")
import gen_timing
gen_timing.TOPS = [(n, s, st.replace("{r}, {r}", "10, 10").replace("{r}", "10"), v) for n, s, st, v in gen_timing.TOPS if not v]
sys.argv = ["x", "--throughput", sys.argv[1] + "/tone.asm"]
gen_timing.main()
PY
nasm -f bin $inc -o "$tmp/tone.bin" "$tmp/tone.asm"
if python3 -I p106/bench/check_ttiming.py "$tmp/tone.bin" "$tmp" > "$tmp/tn.txt" 2>&1; then
    echo "throughput: the one-chain control was accepted"; exit 1
fi
echo "control (one dependent chain at stall 1): refused; $(grep 'checkers on them' "$tmp/tn.txt")"
nasm -f elf64 -Werror $inc -o "$tmp/ttiming.o" "$tmp/ttiming.asm"
nasm -f elf64 -Werror $inc -o "$tmp/thost2.o" p106/bench/sm61_throughput.asm
ld -static -nostdlib -o "$tmp/sm61_throughput" "$tmp/thost2.o" "$tmp/ttiming.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
python3 -I scripts/check_isa.py --profile kbl "$tmp/thost2.o" | head -n 1
set +e
"$tmp/fakerm" "$tmp/tt.jsonl" "$tmp/sm61_throughput" > "$tmp/tt.txt"; rc=$?
set -e
cat "$tmp/tt.txt"
n=$(grep -c '"ev":"launch"' "$tmp/tt.jsonl")
want=$(python3 -I -c "import sys; sys.path.insert(0, 'p106/tools/sm61'); import gen_timing; print(len(gen_timing.TOPS))")
[ "$rc" = 3 ] && [ "$n" = "$want" ] && grep -q "nothing written" "$tmp/tt.txt" \
    && echo "throughput: PASS ($n kernels launched on the fake driver, none run, as expected)" \
    || { echo "throughput: FAIL (exit $rc, $n launches)"; exit 1; }
rm -rf "$tmp"
