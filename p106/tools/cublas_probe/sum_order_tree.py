#!/usr/bin/env python3
"""sum_order_probe.cu's results read as a summation tree (the router's drift): per test (a, b) the result is k minus
the size of the subtree where terms a and b first meet. For each anchor a tested against every other position, the
sizes it meets the others at, in order, with which positions join at each (as runs of positions, and as classes mod
16). A sequential chain shows as one position a level; a block added at once as many positions at one level.

  sum_order_tree.py <k> <n> <pairs.bin> <out.bin>

pairs.bin: int32 a, b per test (sum_order_probe's input); out.bin: per test its n results (float32).
"""
import collections
import struct
import sys


def runs(js):
    out, s = [], None
    for x in js:
        if s is not None and x == p + 1:
            p = x
            continue
        if s is not None:
            out.append((s, p))
        s = p = x
    if s is not None:
        out.append((s, p))
    return out


def main():
    k, n = int(sys.argv[1]), int(sys.argv[2])
    pr = open(sys.argv[3], "rb").read()
    pairs = [struct.unpack("<ii", pr[i:i + 8]) for i in range(0, len(pr), 8)]
    raw = open(sys.argv[4], "rb").read()
    res = struct.unpack(f"<{len(raw) // 4}f", raw)
    by = collections.OrderedDict()
    cols = 0
    for t, (a, b) in enumerate(pairs):
        r = res[n * t:n * t + n]
        cols += len(set(r)) > 1
        by.setdefault(a, collections.OrderedDict()).setdefault(k - r[0], []).append(b)
    print(f"{len(pairs)} tests; the {n} columns disagree in {cols}")
    for a, levels in by.items():
        print(f"anchor {a}: {len(levels)} levels")
        for size in sorted(levels):
            js = sorted(levels[size])
            rr = runs(js)
            cls = sorted({j % 16 for j in js})
            txt = ", ".join(f"{s}-{e}" if s != e else f"{s}" for s, e in rr[:6]) + (" ..." if len(rr) > 6 else "")
            print(f"  meets {len(js):4d} positions in a subtree of {size:g}: {txt}; classes mod 16 {cls[:16]}")


if __name__ == "__main__":
    main()
