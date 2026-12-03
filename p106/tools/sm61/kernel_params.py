#!/usr/bin/env python3
"""Every compiled kernel's parameters: the types from its demangled name (cu++filt) joined with the offsets and sizes the
cubin records (EIATTR_KPARAM_INFO, kept by kernel_meta.py), checked against each other. The table LA32's graph builder
fills launches from: which byte of the parameter block is which argument, and of what type.

  kernel_params.py <kernel_meta.json[.gz]> <out.tsv> [--cu++filt PATH]

The demangler prints references to the kernel's template parameters as Tn (the n-th template argument, counted from
1) and a parameter pack as "Tn..."; they are replaced by that template argument, and a pack is expanded to as many
arguments as the cubin has left (their types as far as the name shows them).

Checks: the parameter count from the name (packs expanded) equals the cubin's; a scalar, vector or pointer type has
the size the cubin gives it; in kernels whose arguments all have known types, each sits at the offset the CUDA layout
gives (the next multiple of its alignment, in order). Struct and class arguments passed by value take the cubin's
size (printed with their type). Prints the counts; exit 1 if a known-size parameter disagrees.
"""
import gzip
import json
import re
import subprocess
import sys

ALIGN = {"int3": 4, "uint3": 4, "dim3": 4, "float2": 8, "int2": 8, "uint2": 8, "float4": 16, "int4": 16, "uint4": 16,
         "__half2": 4, "half2": 4, "char4": 4, "uchar4": 4}
SIZES = {
    "bool": 1, "char": 1, "signed char": 1, "unsigned char": 1, "short": 2, "unsigned short": 2, "int": 4,
    "unsigned int": 4, "long": 8, "unsigned long": 8, "long long": 8, "unsigned long long": 8, "float": 4,
    "double": 8, "__half": 2, "half": 2, "__nv_bfloat16": 2, "__half2": 4, "half2": 4, "float2": 8, "int2": 8,
    "uint2": 8, "float4": 16, "int4": 16, "uint4": 16, "int3": 12, "uint3": 12, "dim3": 12, "char4": 4, "uchar4": 4,
}


def split_top(s):
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def params_of(demangled):
    """The argument list of 'void f<...>(a, b, c)': the last top-level parenthesised group."""
    depth, end = 0, None
    for i in range(len(demangled) - 1, -1, -1):
        ch = demangled[i]
        if ch == ")":
            if depth == 0:
                end = i
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0 and end is not None:
                inner = demangled[i + 1: end]
                return [] if inner.strip() in ("", "void") else split_top(inner)
    return None


def template_args(demangled):
    """The kernel's own template arguments: the <...> right before its argument list."""
    depth, end = 0, None
    for i in range(len(demangled) - 1, -1, -1):
        ch = demangled[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None or end == 0 or demangled[end - 1] != ">":
        return []
    depth = 0
    for i in range(end - 1, -1, -1):
        ch = demangled[i]
        if ch == ">":
            depth += 1
        elif ch == "<":
            depth -= 1
            if depth == 0:
                return split_top(demangled[i + 1: end - 1])
    return []


def resolve(types, targs, n_cubin):
    out = []
    for t in types:
        m = re.fullmatch(r"\s*T(\d+)\.\.\.\s*", t)
        if m:                                   # a pack: as many as the cubin has left
            k = int(m.group(1))
            left = n_cubin - (len(types) - 1)
            shown = targs[k - 1:] if k - 1 < len(targs) else []
            for j in range(max(left, 0)):
                out.append((shown[j] if j < len(shown) else (shown[-1] if shown else "?")) + " (pack)")
            continue
        out.append(re.sub(r"\bT(\d+)\b", lambda mm: targs[int(mm.group(1)) - 1] if int(mm.group(1)) - 1 < len(targs)
                          else mm.group(0), t))
    return out


def base_type(t):
    t = re.sub(r"\b(const|volatile|__restrict__|__restrict|struct|class|enum)\b", "", t).strip()
    return re.sub(r"\s+", " ", t)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    filt = sys.argv[sys.argv.index("--cu++filt") + 1] if "--cu++filt" in sys.argv else "cu++filt"
    meta = json.load(gzip.open(src, "rt") if src.endswith(".gz") else open(src))
    kernels = []
    for cubin, c in meta["cubins"].items():
        for name, k in c["kernels"].items():
            kernels.append((cubin, name, k.get("params", []), k.get("param_base", 0x140)))
    names = "\n".join(n for _, n, _, _ in kernels) + "\n"
    dem = subprocess.run([filt], input=names, capture_output=True, text=True, check=True).stdout.split("\n")
    n_k = n_count_ok = n_known = n_known_ok = n_struct = n_off_ok = n_off = 0
    bad, structs = [], {}
    rows = []
    for (cubin, name, params, base), d in zip(kernels, dem):
        types = params_of(d)
        if types is None:
            bad.append(f"{name}: no argument list in {d[:80]}")
            continue
        n_k += 1
        kp = sorted(params)                     # (ordinal, offset, size)
        types = resolve(types, template_args(d), len(kp))
        if len(types) != len(kp):
            bad.append(f"{d[:100]}: {len(types)} arguments, the cubin {len(kp)}")
            continue
        n_count_ok += 1
        cells, off, layout_ok, all_known = [], 0, True, True
        for t, (_, o, sz) in zip(types, kp):
            b = base_type(t.replace(" (pack)", ""))
            ptr = b.endswith("*") or b.endswith("&")
            want = 8 if ptr else SIZES.get(b)
            if want is None:
                n_struct += 1
                structs.setdefault(b, set()).add(sz)
                all_known = False
                align = 1
            else:
                n_known += 1
                if want == sz:
                    n_known_ok += 1
                else:
                    bad.append(f"{d[:100]}: {t} is {sz} bytes in the cubin, {want} by its type")
                align = 8 if ptr else ALIGN.get(b, want)
            off = (off + align - 1) // align * align
            if off != o:
                layout_ok = False
                if all_known:
                    bad.append(f"{d[:100]}: {t} at offset {o} in the cubin, {off} by the layout")
            off = o + sz
            cells.append(f"{t}@{o}:{sz}")
        if all_known:
            n_off += 1
            n_off_ok += layout_ok
        rows.append(f"{cubin}\t{name}\t{base:#x}\t{'; '.join(cells)}\t{d}")
    open(dst, "w").write("\n".join(rows) + "\n")
    print(f"{len(kernels)} kernels; argument lists read for {n_k}; the count equals the cubin's for {n_count_ok}")
    print(f"scalar and pointer arguments: {n_known}, of the size their type gives: {n_known_ok}")
    print(f"arguments by value of a struct or class: {n_struct} ({len(structs)} types; e.g. " +
          ", ".join(f"{t} {sorted(s)}" for t, s in list(structs.items())[:4]) + ")")
    print(f"kernels with every argument's type known whose offsets follow the CUDA layout (each at its alignment, in "
          f"order): {n_off_ok} of {n_off}")
    for b in bad[:6]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
