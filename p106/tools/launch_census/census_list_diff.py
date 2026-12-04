#!/usr/bin/env python3
"""LA88: two passes' launch lists on one card, kernel by kernel (short name, grid, block, dynamic shared memory), as a
multiset diff (the keep-alive kernel left out). Imports census_passes.py from <tools>.
  census_list_diff.py <tools> <card> <runA> <passA> <runB> <passB>"""
import collections, sys
sys.path.insert(0, sys.argv[1])
import census_passes as cp
card = int(sys.argv[2])
def lst(run, want):
    k, cur, out = -1, None, []
    for line in open(run + "/launches.tsv", encoding="utf-8", errors="replace"):
        f = line.split("\t", 8)
        if len(f) < 7:
            continue
        c = int(f[1])
        if c != cur:
            cur = c
            if c == card:
                k += 1
                if k > want:
                    break
        if c == card and k == want and "keepalive" not in f[3]:
            out.append((cp.short(cp.norm(f[3])), f[4], f[5], f[6]))
    return out
a, b = lst(sys.argv[3], int(sys.argv[4])), lst(sys.argv[5], int(sys.argv[6]))
ca, cb = collections.Counter(a), collections.Counter(b)
print(len(a), len(b))
for key in sorted(set(ca) | set(cb)):
    if ca[key] != cb[key]:
        print(f"  {ca[key]:3d} -> {cb[key]:3d}  {key}")
