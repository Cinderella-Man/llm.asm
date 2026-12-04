#!/usr/bin/env python3
"""LA88, LA89: LA84's rule checked on a census (census_passes.py's tables), and the new kernels' parameters decoded.
1. Per card, every place where the list of the 4-token prompt passes, or of the 1-token passes (the reply's, and a
   1-token last prompt pass), changes from one pass to the next of the same token count (from pass 3 on), with the
   pass's first position s. Each change is named by what moved between the two passes, by LA84's formulas with n the
   pass's tokens: the pool rows R = max(64, ceil((floor((s+n)/4)+1)/64)*64) ("R"), the cache view V = max(256,
   ceil((s+n)/256)*256) ("V"); a change where neither moved is printed as an exception, and a step of R or V with no
   change is counted. (For 4-token passes R steps at s = 252 mod 256 and V at s = 0 mod 256; for 1-token passes at 255
   and 0.) With each card's launch count per list, and the passes of other token counts (the prompt's last pass).
2. The fields that change inside a list (fields.tsv): those of this run not seen in the earlier runs' fields.tsv
   given, and for every field whether it changes in a list past position --late (default 1,536).
3. Every field of the attention and top-k kernels (the sparse and tile attention, the bitonic, radix and CUB top-k),
   decoded from the launch log's parameter blocks at the passes given, on card 0.
Standard library only; imports census_passes.py from the folder given.

  census_rule_check.py <tools folder> <run> <out> <kernel_named.tsv> <kernel_structs.tsv> <earlier fields.tsv ...>
               [--passes k,k,...] [--late <position>]
"""
import collections
import sys


def main():
    tools, run, out, named, structs = sys.argv[1:6]
    rest = sys.argv[6:]
    want = [int(x) for x in rest[rest.index("--passes") + 1].split(",")] if "--passes" in rest else []
    late_pos = int(rest[rest.index("--late") + 1]) if "--late" in rest else 1536
    r18_fields = [a for a in rest if a.endswith("fields.tsv")]
    sys.path.insert(0, tools)
    import census_passes as cp

    # 1. where the 4-token prompt list and the 1-token list change
    def rows_r(s, n):
        return max(64, -(-((s + n) // 4 + 1) // 64) * 64)

    def view_v(s, n):
        return max(256, -(-(s + n) // 256) * 256)

    rows = collections.defaultdict(list)
    for line in open(out + "/passes.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "pass":
            continue
        rows[int(f[4])].append((int(f[0]), f[1], int(f[2]), int(f[3]) if f[3] not in ("", "None") else None,
                                int(f[5]), f[7]))
    print("## 1. Where each card's 4-token prompt list and 1-token list change (from pass 3)\n")
    bad = 0
    quiet_total = collections.Counter()
    for c in sorted(rows):
        r = sorted(rows[c])
        for n_grp, label in ((4, "4-token prompt"), (1, "1-token")):
            steps, prev, quiet = [], None, 0
            for k, kind, n, s, nl, sh in r:
                if n != n_grp or k < 3 or s is None or (n_grp == 4 and kind != "prompt"):
                    continue
                if prev is not None:
                    moved = ("R" if rows_r(s, n) != rows_r(prev[3], n) else "") + \
                            ("V" if view_v(s, n) != view_v(prev[3], n) else "")
                    if sh != prev[1]:
                        what = moved or "EXCEPTION"
                        bad += what == "EXCEPTION"
                        steps.append(f"{k}@{s}:{what}{'' if nl == prev[2] else f'({prev[2]}->{nl})'}")
                    elif moved:
                        quiet += 1
                prev = (k, sh, nl, s)
            if prev is None:
                continue
            quiet_total[label] += quiet
            print(f"card {c}, {label}: {len(steps)} changes, {quiet} steps of R or V with no change: {' '.join(steps)}")
        counts = collections.OrderedDict()
        for k, kind, n, s, nl, sh in r:
            counts.setdefault((kind, n, nl), []).append(k)
        print("  launches: " + "; ".join(f"{kind} {n}-token {nl} (passes {ks[0]}-{ks[-1]}, {len(ks)})"
                                         for (kind, n, nl), ks in counts.items()))
        others = [f"{k}@{s} {kind} {n}-token {sh} {nl}" for k, kind, n, s, nl, sh in r
                  if k >= 2 and n not in (1, 4)]
        if others:
            print("  other passes: " + "; ".join(others))
    print(f"\nchanges at neither step: {bad}; steps with no change: {dict(quiet_total)}\n")

    # 2. fields that change inside a list
    def fields(path):
        d = {}
        for line in open(path):
            f = line.rstrip("\n").split("\t")
            if f[0] == "card":
                continue
            d[(int(f[0]), f[1], f[2])] = f
        return d
    f19 = fields(out + "/fields.tsv")
    f18 = {}
    for p in r18_fields:
        f18.update(fields(p))
    shape_pos = {}
    for line in open(out + "/shapes.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "card" or len(f) < 7:
            continue
        shape_pos[(int(f[0]), f[1])] = (f[5], f[6])           # tokens, positions a-b
    print("## 2. Fields that change inside a list\n")
    print(f"this run: {len(f19)} (card, kernel, field) rows; the earlier runs: {len(f18)}; in this run and not in the "
          f"earlier ones:")
    for key in sorted(set(f19) - set(f18)):
        print("  ", key, f19[key][8][:300])
    print("not in this run and in the earlier ones (lists this run does not have):")
    for key in sorted(set(f18) - set(f19)):
        print("  ", key)
    kinds = collections.Counter()
    late = collections.defaultdict(set)
    for (c, kern, fld), f in f19.items():
        for item in f[8].split():
            sh, cnt = item.split(":")
            ch, npass = (int(x) for x in cnt.split("/"))
            tok, pos = shape_pos.get((c, sh), ("?", "?-?"))
            try:
                a = int(pos.split("-")[0])
            except ValueError:
                continue
            if ch and a >= late_pos:
                late[(kern, fld)].add(c)
    print(f"fields that change inside a list past position {late_pos} (cards):")
    for (kern, fld), cs in sorted(late.items()):
        print(f"   {kern}.{fld}: cards {sorted(cs)}")
    print()

    # 3. the new kernels' parameters at the passes given (card 0)
    if not want:
        return
    lay = cp.Layouts(named, structs)

    def decode_all(name, raw):
        out = []
        for fn, ft, off, size in lay.k.get(name, []):
            r = raw[off:off + size]
            mem = lay.s.get(ft.split("::")[-1].strip())
            if mem:
                for mn, mt, mo, ms in mem:
                    out.append(f"{fn}.{mn}={cp.decode(mt, r[mo:mo + ms])}")
            elif size > 8:
                out.append(f"{fn}=" + ",".join(cp.decode("int", r[o:o + 4]) for o in range(0, size, 4)))
            else:
                out.append(f"{fn}={cp.decode(ft, r)}")
        return out

    print("## 3. The new kernels' parameters (card 0)\n")
    keep = ("sparse", "top_k_radix", "k_argsort", "flash_attn", "RadixSort", "init_indices", "init_offsets")
    k, cur = -1, None
    seen = set()
    for line in open(run + "/launches.tsv", encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        c = int(f[1])
        if c != cur:
            cur = c
            if c == 0:
                k += 1
        if c != 0 or k not in want:
            continue
        name = cp.norm(f[3])
        sn = cp.short(name)
        if not any(x in sn for x in keep):
            continue
        params = f[8] if len(f) > 8 else ""
        key = (k, sn, f[4], f[5], f[6], params)
        if key in seen:
            continue
        seen.add(key)
        vals = decode_all(name, bytes.fromhex(params)) if params else []
        vals = [v for v in vals if "0x" not in v]                  # pointers move with the copies
        print(f"pass {k}: {sn} grid {f[4]} block {f[5]} smem {f[6]}: {' '.join(vals)}")


if __name__ == "__main__":
    main()
