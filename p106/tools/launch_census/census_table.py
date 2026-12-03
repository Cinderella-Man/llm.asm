#!/usr/bin/env python3
"""LA03's census from a launch log (launch_log.c): the launches cut into passes where the cards go quiet (a gap longer
than --gap microseconds between two launches), and per pass and kernel: how many launches, on which cards, with which
grid, block and dynamic shared memory; kernels matched to the cubin tables by mangled name (kernel_params.tsv) when
given. Prints a summary and writes census.tsv (pass, kernel, launches, cards, shapes, cubin).

  census_table.py <launches.tsv> <out folder> [--gap 2000] [--params kernel_params.tsv]
"""
import collections
import os
import re
import subprocess
import sys


def norm(name):
    """A mangled name without the per-build hashes of file-local names (_INTERNAL_<hash>_..._cu_<hash>), which
    differ between two builds of the same source (also the anonymous namespaces' _GLOBAL__N__<hash>_)."""
    name = re.sub(r"_GLOBAL__N__[0-9a-f]{8}_", "_GLOBAL__N__H_", name)
    return re.sub(r"_cu_[0-9a-f]{8}", "_cu_H", re.sub(r"_INTERNAL_[0-9a-f]{8}_", "_INTERNAL_H_", name))


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout
        return dict(zip(names, out.splitlines()))
    except Exception:
        return {n: n for n in names}


def base(d):
    d = d.replace("(anonymous namespace)::", "")
    if d.startswith("void "):
        d = d[5:]
    depth, cut = 0, len(d)
    for i, ch in enumerate(d):                      # the argument list: the first "(" outside template brackets
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    d = d[:cut]
    depth, out = 0, []
    for ch in d:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).split("::")[-1].strip() or d


def main():
    log, outdir = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    gap = int(args[args.index("--gap") + 1]) if "--gap" in args else 2000
    params = args[args.index("--params") + 1] if "--params" in args else None
    rows = []
    for line in open(log, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        rows.append((int(f[0]), int(f[1]), f[2], f[3], f[4], f[5], int(f[6]), f[7]))
    cubin = {}
    if params:
        for line in open(params, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2:
                cubin.setdefault(norm(f[1]), f[0])
    dem = demangle(sorted({r[3] for r in rows}))
    passes, cur, last = [], [], None
    for r in rows:
        if last is not None and r[0] - last > gap * 1000:
            passes.append(cur)
            cur = []
        cur.append(r)
        last = r[0]
    if cur:
        passes.append(cur)
    os.makedirs(outdir, exist_ok=True)
    total = collections.Counter(base(dem[r[3]]) for r in rows)
    print(f"{len(rows)} launches, {len(total)} distinct kernel functions, {len(passes)} passes (gap > {gap} us)")
    names = {r[3] for r in rows}
    missing = sorted(n for n in names if norm(n) not in cubin)
    print(f"matched to the cubins: {len(names) - len(missing)} of {len(names)} distinct kernels" if params else "")
    for n in missing[:12]:
        print("   not in the cubins:", dem[n][:150])
    with open(os.path.join(outdir, "census.tsv"), "w") as out:
        out.write("pass\tstart_ms\tlaunches_in_pass\tkernel\tlaunches\tcards\tshapes\tcubin\tmangled\n")
        for k, p in enumerate(passes):
            by = collections.OrderedDict()
            for r in p:
                by.setdefault(r[3], []).append(r)
            for name, rs in by.items():
                cards = ",".join(str(c) for c in sorted({r[1] for r in rs}))
                shapes = collections.Counter(f"g{r[4]} b{r[5]} s{r[6]}" for r in rs)
                sh = "; ".join(f"{s} x{n}" for s, n in shapes.most_common(4))
                out.write(f"{k}\t{p[0][0] / 1e6:.3f}\t{len(p)}\t{base(dem[name])}\t{len(rs)}\t{cards}\t{sh}\t"
                          f"{cubin.get(norm(name), '')}\t{name}\n")
    big = sorted(range(len(passes)), key=lambda k: -len(passes[k]))[:12]
    for k in sorted(big):
        p = passes[k]
        cards = collections.Counter(r[1] for r in p)
        print(f"  pass {k}: at {p[0][0] / 1e6:.1f} ms, {len(p)} launches over {(p[-1][0] - p[0][0]) / 1e6:.1f} ms, "
              f"cards " + " ".join(f"{c}:{n}" for c, n in sorted(cards.items())))
    sizes = collections.Counter(len(p) for p in passes)
    print("passes by launch count:", ", ".join(f"{n} launches x{c}" for n, c in sorted(sizes.items())[:20]))
    print("kernels by launches:", ", ".join(f"{k} {v}" for k, v in total.most_common(25)))


if __name__ == "__main__":
    main()
