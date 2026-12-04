#!/usr/bin/env python3
"""The templates of gp10x_lists_tpl.inc (LA85) against layer_list.py's records, the lists gp10x_reply_test ran on the
rig: for each card, the prompt's first, middle and last 4-token list and the 1-token list (kinds F, M, L4, D) against
layer_list.py --cublas-router on census r15's snapshot windows 1, 2, 3 and 4 (the same passes), entry for entry:
kernel, grid, block, shared memory, parameter bytes (the masked padding as zeros), pointers (region, offset), copies
and fills, and the port's routers in their places. Standard library only.

  lists_vs_layer_list.py <work: r15w1/ with snap/, kernel_named.tsv, cubins/> <scratch dir>
"""
import gzip
import os
import re
import subprocess
import sys

SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
HASHES = r"_INTERNAL_[0-9a-f]{8}_|_cu_[0-9a-f]{8}|_GLOBAL__N__[0-9a-f]{8}_|_INTERNAL_H_|_cu_H|_GLOBAL__N__H_"


def labels(text):
    """A NASM include's data by label: label -> its dd/dq/db lines."""
    lab, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^(\w+):", line)
        if m:
            cur = m.group(1)
            lab[cur] = []
            rest = line[len(m.group(0)):].strip()
            if rest.startswith("db"):
                lab[cur].append(rest)
            continue
        line = line.split(";")[0].strip()
        if cur and line.startswith(("dd", "dq", "db")):
            lab[cur].append(line)
    return lab


def nums(lines):
    return [x.strip() for ln in lines if ln.startswith(("dd", "dq", "db")) for x in ln[2:].split(",")]


def ival(x):
    try:
        return int(x, 0)
    except ValueError:
        return x


def entries(text, first, nops, kern):
    """The record's entries from label first on, as (kind, kernel, grid, block, shared, blob, pointers) for launches
    and the 64-byte fields for copies and fills."""
    lab = labels(text)
    kv = nums(lab[kern])
    names = [re.match(r'db "(.*)", 0', lab[kv[i + 1]][0]).group(1) for i in range(0, len(kv), 2)]
    order = list(lab)
    ents = []
    for name in order[order.index(first):]:
        v = nums(lab[name])
        while v and len(ents) < nops:
            nd, nq = (12, 2) if ival(v[0]) in (0, 5) else (8, 4)
            if len(v) < nd + nq:
                break
            ents.append(([ival(x) for x in v[:nd]], [ival(x) for x in v[nd:nd + nq]]))
            v = v[nd + nq:]
        if len(ents) >= nops:
            break
    out = []
    for dd, dq in ents:
        if dd[0] in (0, 5):
            blob = bytes(int(x, 0) for x in nums(lab[dq[0]])) if dd[9] else b""
            rv = [ival(x) for x in nums(lab[dq[1]])] if dd[10] else []
            rels = tuple((rv[3 * j], rv[3 * j + 1], rv[3 * j + 2]) for j in range(dd[10]))
            nm = names[dd[1]] if dd[1] >= 0 else "router_sgemm_tn"      # no router cubin given: layer_list's -1
            nm = "router_sgemm_tn" if "router_sgemm" in nm else re.sub(HASHES, "", nm)
            out.append(("L", nm, tuple(dd[2:5]), tuple(dd[5:8]), dd[8], blob, rels))
        else:
            out.append(tuple([dd[0]] + dd[1:8] + dq[:3]))
    return out


def main():
    work, tmp = sys.argv[1], sys.argv[2]
    masks = [(re.sub(HASHES, "", f[0]), int(f[1]), int(f[2])) for f in
             (ln.split("\t") for ln in open(f"{SRC}/p106/lists/masks.tsv").read().splitlines()[1:])]
    mine = gzip.open(f"{SRC}/p106/lists/gp10x_lists_tpl.inc.gz", "rt").read()

    def masked(x):
        if x[0] != "L":
            return x
        for k, o, sz in masks:
            if k == x[1]:
                b = bytearray(x[5])
                b[o:o + sz] = bytes(sz)
                x = x[:5] + (bytes(b),) + x[6:]
        return x

    tot = nrouter = 0
    for kd, win in (("F", 1), ("M", 2), ("L4", 3), ("D", 4)):
        for c in range(9):
            out = os.path.join(tmp, f"{kd}{c}")
            os.makedirs(out, exist_ok=True)
            subprocess.run(["python3", "-I", f"{SRC}/p106/tools/launch_census/layer_list.py",
                            f"{work}/r15w1/launches.tsv", f"{work}/r15w1/allocs.tsv", f"{work}/kernel_named.tsv",
                            f"{work}/r15w1/snap", "--cubins", f"{work}/cubins", "--out", out, "--card", str(c),
                            "--window", str(win), "--tensors", f"{SRC}/p106/docs/tables/flash_next_v5_tensors.tsv",
                            "--cublas-router"], capture_output=True)
            ll = open(os.path.join(out, "layer_list.inc")).read()
            a = [masked(x) for x in entries(ll, "ll_ops", int(re.search(r"%define LL_NOPS (\d+)", ll).group(1)),
                                            "ll_kern")]
            m = re.search(rf"lt_{kd}_c{c}_rec:.*\n    dq (\S+), (\d+), \S+, \d+, \S+, \d+, (\S+),", mine)
            b = entries(mine, m.group(1), int(m.group(2)), m.group(3))
            nrouter += sum(1 for x in b if x[0] == "L" and x[1] == "router_sgemm_tn")
            diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            tot += len(diffs) + abs(len(a) - len(b))
            if diffs or len(a) != len(b):
                print(f"{kd} card {c}: layer_list {len(a)} entries, gp10x_lists {len(b)}; {len(diffs)} differ, e.g. "
                      f"{[(i, str(a[i])[:100], str(b[i])[:100]) for i in diffs[:2]]}")
    print(f"layer_list.py: {tot} entries differ in 36 lists (F, M, L4, D on nine cards; {nrouter} routers)")
    sys.exit(1 if tot else 0)


if __name__ == "__main__":
    main()
