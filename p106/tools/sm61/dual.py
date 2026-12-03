#!/usr/bin/env python3
"""Dual issue in Pascal (sm_61) machine code: which instruction pairs ptxas issues in one cycle, learned from its
output, and a check for code written by hand (QUEUES LA24).

A stall count of 0 with the yield bit set marks a dual-issued pair: the instruction and the next one issue together
(nvdisasm prints braces around exactly those pairs). In Miner Llama v5's code the first is an arithmetic or logic
operation and the second a memory, shuffle, barrier or control operation; the pair may start in any slot of a bundle
(so it can span two bundles); the second never reads what the first writes and is never itself stall 0; stall 0
without the yield bit occurs only on NOPs (padding). The check flags code that leaves those bounds:

  stall 0 without the dual-issue mark    a non-NOP with stall 0 and the yield bit clear
  dual issue at the end                  a pair start with no instruction after it
  three in one issue                     the second of a pair is itself stall 0
  dual pair ptxas never issued           (first opcode, second unit) not among the learned pairs
  second reads the first's result        the second reads a register the first writes

  dual.py learn    <listings dir> <rules.json> [--split even|odd|all]
  dual.py check    <rules.json> <listings dir> [--split even|odd|all]
  dual.py evaluate <listings dir>     learn on the even files, check the odd ones, controls on the odd ones; then
                                      learn on all and check all (one parse of every listing)
"""
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass61  # noqa: E402
import sched  # noqa: E402


def sequences(path):
    """Per function: [(text, ctrl21)] for every instruction, in address order."""
    out = []
    for f in sass61.parse_listing(open(path).read()).values():
        out.append([(t, c) for a, t, w, c in sass61.instructions(f) if t is not None])
    return out


def key(t1, t2):
    return f"{sched.klass(t1)}|{sched.unit(t2)}"


def learn_from(seqs):
    pairs = collections.Counter()
    for seq in seqs:
        for i, (t, c) in enumerate(seq):
            d = sass61.ctrl_decode(c)
            if d["stall"] == 0 and d["yield"] == 1 and i + 1 < len(seq):
                pairs[key(t, seq[i + 1][0])] += 1
    first = collections.Counter(k.split("|")[0] for k in pairs.elements())
    second = collections.Counter(k.split("|")[1] for k in pairs.elements())
    return {"pairs": dict(sorted(pairs.items())), "first": dict(sorted(first.items())),
            "second": dict(sorted(second.items())), "n": sum(pairs.values())}


MODE = "product"    # "pair": the exact (first opcode, second unit) pairs; "product": any learned first with any second


def allowed(rules, t1, t2):
    if MODE == "pair":
        return key(t1, t2) in rules["pairs"]
    return sched.klass(t1) in rules["first"] and sched.unit(t2) in rules["second"]


def check_seq(seq, rules, findings, where):
    for i, (t, c) in enumerate(seq):
        d = sass61.ctrl_decode(c)
        if d["stall"] != 0:
            continue
        if d["yield"] == 0:
            if sched.klass(t) != "NOP":
                findings.append(("stall 0 without the dual-issue mark", where, i, t, ""))
            continue
        if i + 1 >= len(seq):
            findings.append(("dual issue at the end", where, i, t, ""))
            continue
        t2, c2 = seq[i + 1]
        if sass61.ctrl_decode(c2)["stall"] == 0:
            findings.append(("three in one issue", where, i, t, t2))
        if not allowed(rules, t, t2):
            findings.append(("dual pair ptxas never issued", where, i, t, t2))
        d1, _ = sched.defs_uses(t)
        _, u2 = sched.defs_uses(t2)
        if d1 & u2:
            findings.append(("second reads the first's result", where, i, t, t2))


def check_all(files_seqs, rules):
    findings, n = [], 0
    for path, seqs in files_seqs:
        for k, seq in enumerate(seqs):
            n += len(seq)
            check_seq(seq, rules, findings, f"{os.path.basename(path)}#{k}")
    return findings, n


LAST_REG = re.compile(r"(?<![\w.])R(\d+)\b(?!.*(?<![\w.])R\d+\b)")


def controls(files_seqs, rules, per_kind=3000, seed=1):
    """Break correct code four ways; count how often the check notices (each kind: its own finding)."""
    rng = random.Random(seed)
    tried, caught = collections.Counter(), collections.Counter()

    def run(seq):
        f = []
        check_seq(seq, rules, f, "m")
        return {x[0] for x in f}

    def with_ctrl(seq, j, **chg):
        s2 = list(seq)
        d = sass61.ctrl_decode(s2[j][1])
        d.update(chg)
        s2[j] = (s2[j][0], sass61.ctrl_encode(d))
        return s2

    alu = set(rules["first"]) - {"NOP"} - set(rules["second"])
    for path, seqs in files_seqs:
        for seq in seqs:
            if run(seq):
                continue                                  # only code the check passes as it is
            for i in range(len(seq) - 1):
                t, c = seq[i]
                d = sass61.ctrl_decode(c)
                t2 = seq[i + 1][0]
                if d["stall"] == 0 and d["yield"] == 1:
                    if tried["triple"] < per_kind and i + 2 < len(seq):
                        tried["triple"] += 1
                        caught["triple"] += "three in one issue" in run(with_ctrl(seq, i + 1, stall=0, **{"yield": 1}))
                    if tried["unmarked"] < per_kind and sched.klass(t) != "NOP":
                        tried["unmarked"] += 1
                        caught["unmarked"] += "stall 0 without the dual-issue mark" in run(
                            with_ctrl(seq, i, **{"yield": 0}))
                    d1, _ = sched.defs_uses(t)
                    r1 = sorted(r for r in d1 if r.startswith("R") and r != "RZ")
                    if tried["dependent"] < per_kind and r1 and LAST_REG.search(t2):
                        t2m = LAST_REG.sub(r1[0], t2)
                        if r1[0] in sched.defs_uses(t2m)[1]:
                            s2 = list(seq)
                            s2[i + 1] = (t2m, seq[i + 1][1])
                            tried["dependent"] += 1
                            caught["dependent"] += "second reads the first's result" in run(s2)
                elif d["stall"] > 0 and tried["alu pair"] < per_kind and sched.klass(t) in alu \
                        and sched.klass(t2) in alu and sched.unit(t2) == sched.klass(t2) and rng.random() < 0.05:
                    d1, _ = sched.defs_uses(t)
                    if not d1 & sched.defs_uses(t2)[1]:
                        tried["alu pair"] += 1
                        caught["alu pair"] += "dual pair ptxas never issued" in run(
                            with_ctrl(seq, i, stall=0, **{"yield": 1}))
        if min(tried[k] for k in ("triple", "unmarked", "dependent", "alu pair")) >= per_kind:
            break
    return {k: (caught[k], tried[k]) for k in ("triple", "unmarked", "dependent", "alu pair")}


def load(src, split):
    return [(p, sequences(p)) for p in sched.listing_files(src, split)]


def main():
    a = sys.argv[1:]
    split = "all"
    if "--split" in a:
        i = a.index("--split")
        split = a[i + 1]
        del a[i: i + 2]
    if a[0] == "learn":
        rules = learn_from(s for _, seqs in load(a[1], split) for s in seqs)
        json.dump(rules, open(a[2], "w"), indent=1, sort_keys=True)
        print(f"learned {len(rules['pairs'])} dual-issue pairs from {rules['n']} pairs")
    elif a[0] == "check":
        rules = json.load(open(a[1]))
        findings, n = check_all(load(a[2], split), rules)
        kinds = collections.Counter(x[0] for x in findings)
        print(f"checked {n} instructions: {len(findings)} dual-issue findings")
        for k, v in kinds.most_common():
            print(f"  {v:8d}  {k}")
        sys.exit(1 if findings else 0)
    elif a[0] == "evaluate":
        global MODE
        fs = load(a[1], "all")
        even, odd = fs[0::2], fs[1::2]
        r_even = learn_from(s for _, seqs in even for s in seqs)
        print(f"learned on the even files: {len(r_even['pairs'])} pairs from {r_even['n']} dual issues; "
              f"{len(r_even['first'])} first opcodes, {len(r_even['second'])} second units: {sorted(r_even['second'])}")
        both = sorted(set(r_even["first"]) & set(r_even["second"]))
        print(f"  opcodes seen both first and second: {both}")
        for MODE in ("pair", "product"):
            f_odd, n_odd = check_all(odd, r_even)
            kinds = collections.Counter(x[0] for x in f_odd)
            print(f"[{MODE}] held out (the odd files, {n_odd} instructions): {len(f_odd)} findings" +
                  ("" if not f_odd else " (" + ", ".join(f"{v} {k}" for k, v in kinds.most_common()) + ")"))
            for x in f_odd[:3]:
                print("   ", x)
            for k, (c, t) in controls(odd, r_even).items():
                print(f"[{MODE}] control {k}: caught {c} of {t}")
        MODE = "product"
        r_all = learn_from(s for _, seqs in fs for s in seqs)
        f_all, n_all = check_all(fs, r_all)
        print(f"learned on all files: {len(r_all['pairs'])} pairs from {r_all['n']} dual issues; "
              f"all {n_all} instructions checked: {len(f_all)} findings")
        if len(a) > 2:
            json.dump(r_all, open(a[2], "w"), indent=1, sort_keys=True)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
