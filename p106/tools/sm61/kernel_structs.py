#!/usr/bin/env python3
"""The layouts of the structs ggml's kernels take by value (dmt_args, mmvqp_args, kcol::args, soft_max_params ...): read
from the fork's CUDA sources (struct definitions, with their namespaces; fields laid out by C's rules: each at the next
multiple of its alignment, the struct's size a multiple of its largest alignment) and checked against the sizes the
cubins give those arguments (kernel_params.py's table). For LA32: which byte of an argument block is which field.

  kernel_structs.py <ggml-cuda source folder> <kernel_params.tsv> <out.tsv>

Prints, per struct type the kernels use, whether the size computed from the source equals the cubin's; exit 1 if one
differs or cannot be read.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel_params as kp  # noqa: E402

SCALAR = dict(kp.SIZES)
SCALAR.update({"unsigned": 4, "signed": 4, "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4, "int64_t": 8,
               "uint64_t": 8, "size_t": 8, "ptrdiff_t": 8, "ggml_fp16_t": 2, "half": 2, "nv_bfloat16": 2})
ALIGN = dict(kp.ALIGN)


def strip_comments(src):
    src = re.sub(r"//[^\n]*", "", src)
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


def scan(folder):
    """{qualified name: (base, body text)} for struct definitions (base: the one it derives from, or None); enum names;
    constexpr ints. folder may be several folders joined by os.pathsep."""
    structs, enums, consts = {}, set(), {}
    for root, _, files in (w for d in folder.split(os.pathsep) for w in os.walk(d)):
        for f in files:
            if not f.endswith((".cu", ".cuh", ".h")):
                continue
            src = strip_comments(open(os.path.join(root, f), encoding="utf-8", errors="replace").read())
            for m in re.finditer(r"\b(?:static\s+)?constexpr\s+(?:int|size_t|int64_t|uint32_t)\s+(\w+)\s*=\s*(\d+)\s*;", src):
                consts[m.group(1)] = int(m.group(2))
            for m in re.finditer(r"\benum\s+(?:class\s+)?(\w+)", src):
                enums.add(m.group(1))
            # walk the braces, keeping the namespace stack
            stack, i = [], 0
            token = re.compile(r"\bnamespace\s*(\w*)\s*\{|\bstruct\s+(?:alignas\(\d+\)\s+)?(\w+)\s*(?::\s*(?:public\s+)?([\w:]+)\s*)?\{|\{|\}")
            while True:
                m = token.search(src, i)
                if not m:
                    break
                if m.group(0).startswith("namespace"):
                    stack.append(("ns", m.group(1) or "<unnamed>"))
                    i = m.end()
                elif m.group(0).startswith("struct"):
                    name = m.group(2)
                    depth, k = 1, m.end()
                    while k < len(src) and depth:
                        if src[k] == "{":
                            depth += 1
                        elif src[k] == "}":
                            depth -= 1
                        k += 1
                    ns = [n for kind, n in stack if kind == "ns"]
                    qual = "::".join(ns + [name])
                    base = m.group(3)
                    if base and "::" not in base and ns:     # a base named inside the same namespace
                        base_q = "::".join(ns + [base])
                    else:
                        base_q = base
                    structs.setdefault(qual, (base_q, src[m.end(): k - 1]))
                    structs.setdefault(name, (base_q, src[m.end(): k - 1]))
                    i = k
                elif m.group(0) == "{":
                    stack.append(("blk", ""))
                    i = m.end()
                else:
                    if stack:
                        stack.pop()
                    i = m.end()
    return structs, enums, consts


def layout(name, structs, enums, consts, seen=()):
    """-> (size, align, [(field, type, offset, size)]) or raises ValueError."""
    if name in seen:
        raise ValueError(f"recursive {name}")
    ent = structs.get(name)
    if ent is None:
        raise ValueError(f"no definition of {name}")
    base_name, body = ent
    body = re.sub(r"\{[^{}]*\}", ";", body)               # member functions' bodies
    fields, off, align_max = [], 0, 1
    if base_name:                                         # a plain base comes first, whole (no tail reuse for a POD)
        if base_name not in structs and base_name.split("::")[-1] in structs:
            base_name = base_name.split("::")[-1]
        bsize, balign, bfields = layout(base_name, structs, enums, consts, seen + (name,))
        fields, off, align_max = list(bfields), bsize, balign
    for decl in body.split(";"):
        decl = decl.strip()
        if not decl or "(" in decl or decl.startswith(("static", "using", "typedef", "template", "public", "private",
                                                       "friend", "constexpr")):
            continue
        decl = re.sub(r"^(?:const|volatile|mutable)\s+", "", decl).split("=")[0].strip()
        m = re.match(r"(.+?)\s*((?:\*\s*)*)(\w+)\s*((?:\[[^\]]+\])*)\s*(?:,\s*(.*))?$", decl)
        if not m:
            raise ValueError(f"{name}: cannot read '{decl}'")
        base, stars, fname, dims, more = m.group(1).strip(), m.group(2), m.group(3), m.group(4), m.group(5)
        names = [(stars, fname, dims)]
        if more:
            for extra in more.split(","):
                mm = re.match(r"\s*((?:\*\s*)*)(\w+)\s*((?:\[[^\]]+\])*)", extra)
                if mm:
                    names.append((mm.group(1), mm.group(2), mm.group(3)))
        base = kp.base_type(base)
        for st, fn, dm in names:
            if st.strip() or base.endswith("*"):
                sz, al = 8, 8
            elif base in SCALAR:
                sz = SCALAR[base]
                al = ALIGN.get(base, sz)
            elif base in enums:
                sz, al = 4, 4
            else:
                sz, al, _ = layout(base, structs, enums, consts, seen + (name,))
            count = 1
            for d in re.findall(r"\[([^\]]+)\]", dm):
                d = d.strip()
                count *= int(d) if d.isdigit() else consts.get(d, None) or (_ for _ in ()).throw(
                    ValueError(f"{name}.{fn}: array bound {d}"))
            off = (off + al - 1) // al * al
            fields.append((fn, base + ("*" if st.strip() else "") + dm, off, sz * count))
            off += sz * count
            align_max = max(align_max, al)
    size = (off + align_max - 1) // align_max * align_max
    return size, align_max, fields


def main():
    structs, enums, consts = scan(sys.argv[1])
    used = {}
    for line in open(sys.argv[2]):
        cubin, name, base, cells, dem = line.rstrip("\n").split("\t")
        if not cells:
            continue
        for cell in cells.split("; "):
            if "@" not in cell:
                continue
            t, os_ = cell.rsplit("@", 1)
            b = kp.base_type(t.replace(" (pack)", ""))
            if b.endswith("*") or b.endswith("&") or b in kp.SIZES or "cub::" in b or "thrust::" in b or "cuda::" in b:
                continue
            used.setdefault(b, set()).add(int(os_.split(":")[1]))
    rows, ok, bad = [], 0, []
    for t, sizes in sorted(used.items()):
        key = t.replace("<unnamed>::", "")
        if key in enums or t in enums:
            if sizes == {4}:
                ok += 1
                rows.append(f"{t}\tenum\t4")
            else:
                bad.append(f"{t}: an enum, the cubin says {sorted(sizes)}")
            continue
        try:
            size, al, fields = layout(t if t in structs else key, structs, enums, consts)
        except ValueError as e:
            bad.append(f"{t}: {e}")
            continue
        if {size} == sizes:
            ok += 1
        else:
            bad.append(f"{t}: {size} bytes from the source, {sorted(sizes)} in the cubins")
        rows.append(f"{t}\t{size}\t" + "; ".join(f"{fn} {ft}@{o}:{s}" for fn, ft, o, s in fields))
    open(sys.argv[3], "w").write("\n".join(rows) + "\n")
    print(f"{len(used)} struct and enum types that ggml's kernels take by value: {ok} laid out from the source with "
          f"the size the cubins give, {len(bad)} not")
    for b in bad[:8]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
