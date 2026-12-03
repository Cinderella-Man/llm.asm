#!/usr/bin/env python3
"""The variable-latency timing kernels (gen_timing.py --variable) read back by nvdisasm: every chain has its steps
between the two clock reads, each step setting scoreboard 0 and waiting on it, the second clock read waiting for the
last step; and the hazard checker's findings on them (none expected).

  check_vtiming.py <vtiming.bin> <scratch dir>    exit 0 when all hold
"""
import collections, subprocess, sys, re, os
sys.path.insert(0, "p106/tools/sm61")
import sass61, sched, gen_timing
raw, tmp = open(sys.argv[1], "rb").read(), sys.argv[2]
rules = sched.load_rules("p106/tools/sm61/model/sched_rules.json.gz")
bad, findings, listing = 0, [], []
k = 0
for name, setup, steps, res, kind in gen_timing.VOPS:
    for n in (gen_timing.VSTEP, 2 * gen_timing.VSTEP):
        code = raw[k * 2048: (k + 1) * 2048].rstrip(b"\0")
        code = code + b"\0" * ((-len(code)) % 32)
        open(f"{tmp}/v.bin", "wb").write(code)
        txt = subprocess.run(["nvdisasm", "-b", "SM61", "-hex", f"{tmp}/v.bin"], capture_output=True, text=True).stdout
        func = sass61.parse_listing(".text.v:\n" + txt)["v"]
        ins = [(a, t, c) for a, t, w, c in sass61.instructions(func) if t is not None]
        mn = [re.sub(r"^@!?P[T0-6]\s+", "", t).split()[0] for a, t, c in ins]
        clocks = [i for i, m in enumerate(mn) if m.startswith("CS2R")]
        lo, hi = (clocks[0], clocks[1]) if len(clocks) == 2 else (0, 0)
        want = [st.split("__")[0].replace("_", ".") for st in steps]
        chain = [i for i in range(lo + 1, hi) if not mn[i].startswith("NOP")]
        got = [mn[i] for i in chain]
        expect = [w for _ in range(n) for w in want]
        same = len(got) == len(expect) and all(g.startswith(e.split(".")[0]) for g, e in zip(got, expect))
        ctl = [sass61.ctrl_decode(ins[i][2]) for i in chain]
        if kind == "bar":
            sb = all(c["wr"] == 7 for c in ctl)
        else:
            sb = all(c["wr"] == 0 and c["wait"] & 1 for c in ctl) and sass61.ctrl_decode(ins[hi][2])["wait"] & 1
        ok = same and sb and any(m == "EXIT" for m in mn)
        bad += not ok
        if not ok and bad < 4:
            print("kernel", k, name, n, "chain", len(got), "of", len(expect), got[:4], "scoreboards ok:", bool(sb))
        f = []
        for blk in sched.blocks(func):
            sched.check_block(blk, rules, f, f"{name} {n}")
        findings += f
        k += 1
print(f"nvdisasm reads all {k} variable-latency kernels as intended ({len(gen_timing.VOPS)} instructions x 16 and 32 "
      f"dependent steps, each waiting on the step before's scoreboard): {'yes' if not bad else 'NO (%d differ)' % bad}")
kinds = collections.Counter(x[0] for x in findings)
print(f"the hazard checker on them: {len(findings)} findings" + ("" if not findings else ": " + ", ".join(f"{v} {k}" for k, v in kinds.items())))
for x in findings[:4]:
    print("  ", x)
sys.exit(1 if bad or findings else 0)
