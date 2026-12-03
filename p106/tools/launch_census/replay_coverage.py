#!/usr/bin/env python3
"""How much of a census pass the port's replay tests cover (LA55): every launch of the replay table (census_replay.py)
whose kernel is the kernel of one of the given launches counts, as the tests replay a kernel instance, whatever its
launch's sizes.

  replay_coverage.py <replay.tsv[.gz]> <launch index> ... [--left]

Prints the kernel instances covered of all in the table, the launches covered of all, and card 0's; --left lists the
instances not covered yet, most launches first.
"""
import collections
import gzip
import sys


def main():
    path = sys.argv[1]
    want = {int(a) for a in sys.argv[2:] if a.isdigit()}
    op = gzip.open if path.endswith(".gz") else open
    rows = []
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0] == "index" or c[0].startswith("#") or len(c) < 3:
                continue
            rows.append((int(c[0]), int(c[1]), c[2]))
    names = {n for i, _, n in rows if i in want}
    missing = want - {i for i, _, _ in rows}
    if missing:
        raise SystemExit(f"no launches {sorted(missing)} in {path}")
    per = collections.Counter(n for _, _, n in rows)
    cov = [r for r in rows if r[2] in names]
    c0 = [r for r in rows if r[1] == 0]
    print(f"{len(names)} of {len(per)} kernel instances; {len(cov):,} of {len(rows):,} launches; card 0: "
          f"{sum(1 for r in c0 if r[2] in names)} of {len(c0)}")
    if "--left" in sys.argv:
        for n, k in per.most_common():
            if n not in names:
                print(f"{k:6d}  {n}")


if __name__ == "__main__":
    main()
