#!/usr/bin/env python3
"""LA88: which of a census's upload files to copy, so the copy skips most of them (r18a's 38,431 small files took 14
minutes off the rig's USB disk). Writes the list of file names (one a line) to <out>:
- card 0's uploads of 16 x n and 10,240 x n bytes (n = 1..4) of every pass and the load: the positions census_passes.py
  reads and the token-embedding rows reply_tokens.py checks;
- every upload, on every card, of the passes asked for: a pass's uploads are those after the previous pass's last
  launch (any card) up to its own last launch.
Passes are cut as census_passes.py cuts them (the k-th run of each card's launches is the k-th pass); a pass's first
position is the tokens of the passes before it from the third pass on (two warm-up passes, then the prompt's first
pass at position 0), its tokens the grid's z of card 0's first op_repeat launch. Prints the pass table's outline and,
per 4-token pass, whether card 0 attends with flash_attn_tile or the sparse kernel; passes where that changes are
taken with three on each side. Standard library only.

  census_upload_select.py <run folder> <out list> <first position ranges a-b,c-d,...> [--reply-ends n]
"""
import bisect
import collections
import sys


def main():
    run, out, ranges = sys.argv[1], sys.argv[2], sys.argv[3]
    reply_ends = int(sys.argv[sys.argv.index("--reply-ends") + 1]) if "--reply-ends" in sys.argv else 3
    want = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",") if r]

    passes = collections.defaultdict(list)       # card -> [[first t, last t, ntok, attention kernels]]
    cur = None
    for line in open(run + "/launches.tsv", encoding="utf-8", errors="replace"):
        f = line.split("\t", 6)
        if len(f) < 6:
            continue
        c, t = int(f[1]), int(f[0])
        if c != cur:
            passes[c].append([t, t, None, set()])
            cur = c
        p = passes[c][-1]
        p[1] = t
        if c == 0 and p[2] is None and "op_repeat" in f[3]:
            p[2] = int(f[4].split(",")[2])
        if "flash_attn_tile" in f[3]:
            p[3].add("tile")
        elif "sparse_pascal" in f[3]:
            p[3].add("sparse")
    cards = sorted(passes)
    npass = min(len(passes[c]) for c in cards)
    if any(len(passes[c]) != npass for c in cards):
        print("uneven passes:", {c: len(passes[c]) for c in cards})
    end = [max(passes[c][k][1] for c in cards) for k in range(npass)]
    ntok = [passes[0][k][2] for k in range(npass)]
    att = ["+".join(sorted(passes[0][k][3])) or "-" for k in range(npass)]
    pos = [None] * npass
    s = 0
    for k in range(2, npass):
        pos[k] = s
        s += ntok[k] or 0
    print(f"{npass} passes, cards {cards}; tokens after the warm-up {s}")

    take = set()
    for k in range(npass):
        if pos[k] is not None and any(a <= pos[k] <= b for a, b in want):
            take.add(k)
    n1 = [k for k in range(npass) if ntok[k] == 1]
    take.update(n1[:reply_ends] + n1[-reply_ends:])
    prev = None
    for k in range(2, npass):
        if ntok[k] == 4:
            if prev is not None and att[k] != att[prev]:
                print(f"4-token passes: attention {att[prev]} at pass {prev} (position {pos[prev]}) -> {att[k]} at pass "
                      f"{k} (position {pos[k]})")
                take.update(range(max(0, k - 3), min(npass, k + 4)))
            prev = k
    runs = []
    for k in range(npass):
        key = (ntok[k], att[k])
        if runs and runs[-1][0] == key:
            runs[-1][2] = k
        else:
            runs.append([key, k, k])
    for (n, a), k0, k1 in runs:
        print(f"  passes {k0}-{k1}: {n} tokens, attention {a}, positions {pos[k0]}-{pos[k1]}")

    sizes0 = {16 * n for n in range(1, 5)} | {10240 * n for n in range(1, 5)}
    names, per_pass = [], collections.Counter()
    tk = sorted(take)
    for line in open(run + "/uploads/index.tsv"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6:
            continue
        t, c, nb, fn = int(f[1]), int(f[2]), int(f[4]), f[5]
        names.append((t, c, nb, fn))
    # each upload's pass: the first pass whose last launch is at or after it
    sel = []
    for t, c, nb, fn in names:
        k = bisect.bisect_left(end, t)
        if k in take or (c == 0 and nb in sizes0):
            sel.append(fn)
            if k in take:
                per_pass[k] += 1
    with open(out, "w") as fo:
        fo.write("".join(fn + "\n" for fn in sel))
    print(f"{len(sel)} of {len(names)} uploads; whole passes {tk} "
          f"({sum(per_pass.values())} uploads), the rest card 0's positions and embedding rows")
    print("  positions of the whole passes:", [pos[k] for k in tk])


if __name__ == "__main__":
    main()
