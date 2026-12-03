#!/usr/bin/env python3
"""Names for every compiled kernel's parameters: the fork's CUDA sources declare each kernel (__global__) with named
arguments; matched by the kernel's name and argument count, they are added to kernel_params.py's table, so that a
launch's parameter block reads as `ncols_x@40:4` rather than `int@40:4`.

  kernel_names.py <ggml-cuda source folder> <kernel_params.tsv> <out.tsv>

Prints how many kernels (and distinct kernel functions) got names, and the functions it could not match.
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_params import split_top  # noqa: E402

SKIP = {"__launch_bounds__", "__attribute__", "__maxnreg__", "alignas", "decltype"}


def declarations(folder):
    """{function name: [[argument names], ...]} for every __global__ in the folder's .cu/.cuh files."""
    out = collections.defaultdict(list)
    for root, _, files in os.walk(folder):
        for f in files:
            if not f.endswith((".cu", ".cuh")):
                continue
            src = open(os.path.join(root, f), encoding="utf-8", errors="replace").read()
            src = re.sub(r"//[^\n]*", "", src)
            src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
            for m in re.finditer(r"\b__global__\b", src):
                i = m.end()
                # the first IDENT( after __global__, attribute groups such as __launch_bounds__(...) skipped whole
                while True:
                    mm = re.compile(r"([A-Za-z_]\w*)\s*\(").search(src, i, i + 4000)
                    if not mm:
                        break
                    j = mm.end()               # just past '('
                    depth, k = 1, j
                    while k < len(src) and depth:
                        if src[k] == "(":
                            depth += 1
                        elif src[k] == ")":
                            depth -= 1
                        k += 1
                    if mm.group(1) in SKIP:
                        i = k
                        continue
                    args = split_top(src[j: k - 1])
                    names = []
                    for a in args:
                        a = a.split("=")[0].strip()
                        a = re.sub(r"\[[^\]]*\]$", "", a).strip()
                        n = re.findall(r"[A-Za-z_]\w*", a)
                        nm = n[-1] if n else "?"
                        names.append(nm + "..." if "..." in a else nm)
                    if names == ["void"]:
                        names = []
                    out[mm.group(1)].append(names)
                    break
    return out


def base_name(demangled):
    """'void ns::k<...>(...)' -> 'k'."""
    head = demangled
    depth, cut = 0, len(head)
    for i in range(len(head) - 1, -1, -1):           # drop the argument list
        if head[i] == ")":
            depth += 1
        elif head[i] == "(":
            depth -= 1
            if depth == 0:
                cut = i
                break
    head = head[:cut]
    while head.endswith(">"):                         # drop the template arguments
        depth = 0
        for i in range(len(head) - 1, -1, -1):
            if head[i] == ">":
                depth += 1
            elif head[i] == "<":
                depth -= 1
                if depth == 0:
                    head = head[:i]
                    break
    return re.findall(r"[A-Za-z_]\w*", head)[-1] if re.findall(r"[A-Za-z_]\w*", head) else ""


def main():
    decls = declarations(sys.argv[1])
    rows, named, funcs, funcs_named, missing = [], 0, set(), set(), collections.Counter()
    lines = [l.rstrip("\n").split("\t") for l in open(sys.argv[2]) if l.strip()]
    for cubin, mangled, base, cells, dem in lines:
        parts = cells.split("; ") if cells else []
        n = len(parts)
        fn = base_name(dem)
        funcs.add(fn)
        cands = [c for c in decls.get(fn, []) if len(c) == n]
        if not cands:                                 # a pack: expanded to the arguments left
            for c in decls.get(fn, []):
                packs = [i for i, nm in enumerate(c) if nm.endswith("...")]
                if len(packs) == 1 and n >= len(c) - 1:
                    p = packs[0]
                    extra = n - (len(c) - 1)
                    cands = [c[:p] + [f"{c[p][:-3]}[{q}]" for q in range(extra)] + c[p + 1:]]
                    break
        if cands:
            names = cands[0]
            named += 1
            funcs_named.add(fn)
            cells2 = "; ".join(f"{nm} {p}" for nm, p in zip(names, parts))
        else:
            missing[fn] += 1
            cells2 = cells
        rows.append("\t".join([cubin, mangled, base, cells2, dem]))
    open(sys.argv[3], "w").write("\n".join(rows) + "\n")
    print(f"{len(decls)} kernel functions declared in the sources; {len(lines)} compiled kernels, {named} named "
          f"({len(funcs_named)} of {len(funcs)} distinct functions)")
    print("not matched (kernels): " + ", ".join(f"{f} {c}" for f, c in missing.most_common(10)))
    # only the CUDA libraries' own kernels (CUB, Thrust) may stay unnamed: they are not in ggml's sources
    other = [f for f in missing if not (f.startswith("Device") or f in ("EmptyKernel",))]
    if other:
        print("kernels of ggml's own without names: " + ", ".join(other[:10]))
    sys.exit(1 if other else 0)


if __name__ == "__main__":
    main()
