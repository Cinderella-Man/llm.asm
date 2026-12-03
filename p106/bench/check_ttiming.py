#!/usr/bin/env python3
"""The throughput kernels (gen_timing.py --throughput) read back by nvdisasm: between the two clock reads each has its
chains' 32 steps (8 chains for fixed latency, 6 on their own scoreboards for variable latency), the thread's output
slot computed from its ids first; and the hazard checker's and the dual-issue checker's findings on them (none expected).

  check_ttiming.py <ttiming.bin> <scratch dir>    exit 0 when all hold
"""
import collections
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, "p106/tools/sm61")
import sass61  # noqa: E402
import sched  # noqa: E402
import dual  # noqa: E402
import gen_timing  # noqa: E402

raw, tmp = open(sys.argv[1], "rb").read(), sys.argv[2]
rules = sched.load_rules("p106/tools/sm61/model/sched_rules.json.gz")
drules = json.load(open("p106/tools/sm61/model/dual_rules.json"))
bad, findings = 0, []
for k, (name, setup, step, variable) in enumerate(gen_timing.TOPS):
    code = raw[k * 4096: (k + 1) * 4096].rstrip(b"\0")
    code = code + b"\0" * ((-len(code)) % 32)
    open(f"{tmp}/t.bin", "wb").write(code)
    txt = subprocess.run(["nvdisasm", "-b", "SM61", "-hex", f"{tmp}/t.bin"], capture_output=True, text=True).stdout
    func = sass61.parse_listing(".text.t:\n" + txt)["t"]
    ins = [(a, t, c) for a, t, w, c in sass61.instructions(func) if t is not None]
    mn = [re.sub(r"^@!?P[T0-6]\s+", "", t).split()[0] for a, t, c in ins]
    clocks = [i for i, m in enumerate(mn) if m.startswith("CS2R")]
    lo, hi = (clocks[0], clocks[1]) if len(clocks) == 2 else (0, 0)
    chains = 6 if variable else 8
    want = step.split("__")[0].replace("_", ".").split(".")[0]
    chain = [i for i in range(lo + 1, hi) if not mn[i].startswith("NOP")]
    ok = len(chain) == chains * gen_timing.TSTEP and all(mn[i].split(".")[0] == want for i in chain)
    ok = ok and any(m == "S2R" for m in mn[:lo]) and "EXIT" in mn
    if variable:
        ctl = [sass61.ctrl_decode(ins[i][2]) for i in chain]
        ok = ok and all(c["wr"] == j % chains and c["wait"] == 1 << (j % chains) for j, c in enumerate(ctl))
    bad += not ok
    if not ok and bad < 4:
        print("kernel", k, name, "chain", len(chain), [mn[i] for i in chain[:3]])
    f = []
    for blk in sched.blocks(func):
        sched.check_block(blk, rules, f, name)
    dual.check_seq([(t, c) for a, t, c in ins], drules, f, name)
    findings += f
n = len(gen_timing.TOPS)
print(f"nvdisasm reads all {n} throughput kernels as intended (8 independent chains, or 6 on their own scoreboards, "
      f"of {gen_timing.TSTEP} steps): {'yes' if not bad else 'NO (%d differ)' % bad}")
kinds = collections.Counter(x[0] for x in findings)
print(f"the hazard and dual-issue checkers on them: {len(findings)} findings" +
      ("" if not findings else ": " + ", ".join(f"{v} {k}" for k, v in kinds.items())))
for x in findings[:4]:
    print("  ", x)
sys.exit(1 if bad or findings else 0)
