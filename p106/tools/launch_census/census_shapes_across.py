#!/usr/bin/env python3
"""The launch lists of several censuses side by side (LA84): census_passes.py's passes.tsv of each run, and per card
every distinct list (its signature without the parameter blocks), with the passes of each run that launch it: kind,
tokens, positions. Shows which lists two runs share (the same kernels, grids, blocks and shared memory) and so how
many lists the port needs for any position. Writes lists.tsv and lists.md to <out>.

  census_shapes_across.py <out> <name>=<passes.tsv> ...
"""
import collections
import os
import sys


def spans(ks):
    out, a, b = [], None, None
    for k in ks:
        if a is None:
            a = b = k
        elif k == b + 1:
            b = k
        else:
            out.append((a, b))
            a = b = k
    if a is not None:
        out.append((a, b))
    return out


def main():
    outdir = sys.argv[1]
    runs = [a.split("=", 1) for a in sys.argv[2:]]
    os.makedirs(outdir, exist_ok=True)
    lists = collections.OrderedDict()           # (card, sig) -> {run: [(pass, kind, tokens, position, launches)]}
    for name, path in runs:
        for line in open(path):
            f = line.rstrip("\n").split("\t")
            if f[0] == "pass":
                continue
            k, kind, ntok, pos, card, nl, _, _, sig = f[:9]
            lists.setdefault((int(card), sig), collections.OrderedDict()).setdefault(name, []).append(
                (int(k), kind, ntok, pos, nl))
    cards = sorted({c for c, _ in lists})
    with open(os.path.join(outdir, "lists.tsv"), "w") as fo, open(os.path.join(outdir, "lists.md"), "w") as fm:
        fo.write("card\tlist\tsig_list\tlaunches\truns\t"
                 "passes (run: pass range at the first position of its first and last pass)\n")
        fm.write("| card | list | launches | kinds and tokens | where (run: passes at the first position of the first "
                 "and last) |\n|---|---|---|---|---|\n")
        for c in cards:
            n = 0
            for (cc, sig), byrun in lists.items():
                if cc != c:
                    continue
                n += 1
                nl = next(iter(byrun.values()))[0][4]
                kinds = sorted({f"{kind} {ntok}-token" for v in byrun.values() for _, kind, ntok, _, _ in v})
                where = []
                for name, v in byrun.items():
                    by = {k: (kind, ntok, pos) for k, kind, ntok, pos, _ in v}
                    for a, b in spans(sorted(by)):
                        pa, pb = by[a][2], by[b][2]
                        where.append(f"{name}: {a}" + (f"-{b}" if b != a else "") + f" at {pa}" +
                                     (f"-{pb}" if b != a else ""))
                fo.write(f"{c}\t{n}\t{sig}\t{nl}\t{len(byrun)}\t{'; '.join(where)}\n")
                fm.write(f"| {c} | {n} | {nl} | {', '.join(kinds)} | {'; '.join(where)} |\n")
    print(f"{len(lists)} lists over cards {cards}; written to {outdir}")


if __name__ == "__main__":
    main()
