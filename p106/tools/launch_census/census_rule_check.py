#!/usr/bin/env python3
"""LA88: LA84's rule checked on a census past a cache view of 3,840 cells (census_passes.py's tables of r19), and the
new kernels' parameters decoded.
1. Per card, every place where the list of the 4-token prompt passes changes (from the second prompt pass on), with
   the pass's first position s: a pool-row step is s = 252 mod 256 (the pass's last token at 256k-1), a cache-view
   step s = 0 mod 256; anything else is printed as an exception. With each card's launch count per list.
2. The fields that change inside a list (fields.tsv): those of r19 not seen in r18a/b/c, and for every field whether
   it changes in a list past position 1,536 (the part LA84 did not record).
3. Every field of the attention and top-k kernels new in r19 (the sparse kernel in 4-token passes, the radix top-k),
   decoded from the launch log's parameter blocks at the passes given, on card 0.
Standard library only; imports census_passes.py from the folder given.

  census_rule_check.py <tools folder> <r19 run> <out_r19> <kernel_named.tsv> <kernel_structs.tsv> <r18 fields.tsv ...>
               --passes k,k,...
"""
import collections
import sys


def main():
    tools, run, out, named, structs = sys.argv[1:6]
    rest = sys.argv[6:]
    want = [int(x) for x in rest[rest.index("--passes") + 1].split(",")] if "--passes" in rest else []
    r18_fields = [a for a in rest if a.endswith("fields.tsv")]
    sys.path.insert(0, tools)
    import census_passes as cp

    # 1. where the 4-token prompt list changes
    rows = collections.defaultdict(list)
    for line in open(out + "/passes.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "pass":
            continue
        rows[int(f[4])].append((int(f[0]), f[1], int(f[2]), int(f[3]) if f[3] not in ("", "None") else None,
                                int(f[5]), f[7]))
    print("## 1. Where each card's 4-token prompt list changes (from pass 3)\n")
    bad = 0
    for c in sorted(rows):
        r = sorted(rows[c])
        steps, prev = [], None
        for k, kind, n, s, nl, sh in r:
            if kind != "prompt" or n != 4 or k < 3:
                continue
            if prev is not None and sh != prev[1]:
                what = "R" if s % 256 == 252 else "V" if s % 256 == 0 else "EXCEPTION"
                bad += what == "EXCEPTION"
                steps.append(f"{k}@{s}:{what}{'' if nl == prev[2] else f'({prev[2]}->{nl})'}")
            prev = (k, sh, nl)
        counts = collections.OrderedDict()
        for k, kind, n, s, nl, sh in r:
            counts.setdefault((kind, n, nl), []).append(k)
        print(f"card {c}: {len(steps)} changes: {' '.join(steps)}")
        print("  launches: " + "; ".join(f"{kind} {n}-token {nl} (passes {ks[0]}-{ks[-1]}, {len(ks)})"
                                         for (kind, n, nl), ks in counts.items()))
    print(f"\nchanges at neither step: {bad}\n")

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
    print(f"r19: {len(f19)} (card, kernel, field) rows; r18a/b/c: {len(f18)}; in r19 and not in r18a/b/c:")
    for key in sorted(set(f19) - set(f18)):
        print("  ", key, f19[key][8][:300])
    print("not in r19 and in r18a/b/c (lists r19 does not have):")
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
            if ch and a >= 1536:
                late[(kern, fld)].add(c)
    print("fields that change inside a list past position 1,536 (cards):")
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
    keep = ("sparse", "top_k_radix", "k_argsort", "flash_attn")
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
