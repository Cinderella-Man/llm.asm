#!/usr/bin/env python3
"""Turn compiled sm_61 kernels into NASM assembly source, and check that NASM rebuilds them byte for byte.

  import_cubin.py <model.json.gz> <index.json> <cubin> <out.asm> [--test <inc dir>]

The cubin is listed with `nvdisasm -hex -c`. Each function becomes a block of NASM source: a label, then for each
32-byte bundle one S61_CTRL line (the three instructions' stall, yield, barriers, wait mask and reuse flags) and three
instruction lines. An instruction is written as its form's macro from sass_sm61_forms.inc when the learned encoding
gives exactly its word; otherwise as `dq <word>` with its text. Branch targets inside the function become local labels.
With --test the file is assembled with `nasm -f bin` and compared with the original words; the script prints one line
of counts and exits 1 on any difference.
"""
import gzip
import json
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn   # noqa: E402
import sass61  # noqa: E402

LABEL_CANDS = ("relb", "rel8", "rel0", "abs")


def fmt(v):
    return f"0x{v:x}" if v > 9 else str(v)


def import_function(name, func, models, index, fno):
    resolved_text = {a: t for a, t, w, c in sass61.instructions(func)}
    addrs = set(resolved_text)
    out, labels, n_macro, n_raw = [], set(), 0, 0
    body = []
    words = func["words"]
    for b in range(0, len(words), 4):
        fields, _ = sass61.ctrl_split(words[b])
        cs = []
        for f in fields:
            d = sass61.ctrl_decode(f)
            cs.append(f"S61C({d['stall']},{d['yield']},{d['wr']},{d['rd']},{d['wait']},{d['reuse']})")
        body.append(("ctrl", b * 8, "    S61_CTRL " + ", ".join(cs)))
        for k in range(1, 4):
            if b + k >= len(words):
                break
            addr = (b + k) * 8
            text = func["text"].get(addr)
            resolved = resolved_text.get(addr)
            word = words[b + k]
            line = None
            if resolved is not None:
                key, feats = learn.features(resolved, addr)
                m = models.get(key)
                if m is not None and learn.encode(m, feats) == word:
                    spec = index[key]
                    args, ok = [], True
                    for i, c in spec["args"]:
                        if c in LABEL_CANDS:
                            # the branch operand's target, from the resolved text
                            vals = [v for v in sass61.form_of(resolved)[2] if isinstance(v, tuple) and v[0] == "label"]
                            tgt = vals[0][1] if vals else None
                            if tgt is None or tgt not in addrs:
                                ok = False
                                break
                            labels.add(tgt)
                            args.append(f".a{tgt:x}")
                        else:
                            if c not in feats[i]:
                                ok = False
                                break
                            v = feats[i][c]
                            args.append(fmt(v))
                    if ok:
                        line = f"    {spec['macro']} {', '.join(args)}"
                        n_macro += 1
            if line is None:
                line = f"    dq 0x{word:016x}"
                n_raw += 1
            body.append(("ins", addr, f"{line:<60} ; {text or ''}"))
    out.append(f"; ---- {name}")
    out.append(f"sm61_fn{fno}:")
    out.append(f"%define S61_KBASE sm61_fn{fno}")
    for kind, addr, line in body:
        if kind == "ins" and addr in labels:
            out.append(f".a{addr:x}:")
        out.append(line)
    out.append("%undef S61_KBASE")
    return out, n_macro, n_raw


def main():
    models = json.load(gzip.open(sys.argv[1], "rt"))
    index = json.load(open(sys.argv[2]))
    cubin, dst = sys.argv[3], sys.argv[4]
    test_inc = sys.argv[sys.argv.index("--test") + 1] if "--test" in sys.argv else None
    listing = subprocess.run(["nvdisasm", "-hex", "-c", cubin], capture_output=True, text=True, check=True).stdout
    funcs = sass61.parse_listing(listing)
    lines = [f"; imported from {os.path.basename(cubin)} by p106/tools/sm61/import_cubin.py",
             "%include \"sass_sm61_forms.inc\"", ""]
    ref = bytearray()
    tm = tr = 0
    for n, (name, f) in enumerate(funcs.items()):
        ls, m, r = import_function(name, f, models, index, n)
        lines += ls
        tm, tr = tm + m, tr + r
        for w in f["words"]:
            ref += struct.pack("<Q", w)
    open(dst, "w").write("\n".join(lines) + "\n")
    msg = f"{os.path.basename(cubin)}: functions {len(funcs)}, instructions {tm + tr}, as macros {tm}, raw {tr}"
    if test_inc:
        binp = dst + ".bin"
        r = subprocess.run(["nasm", "-f", "bin", "-I", test_inc + "/", "-o", binp, dst], capture_output=True, text=True)
        if r.returncode != 0:
            print(msg + ", NASM FAILED: " + r.stderr[:400])
            sys.exit(1)
        got = open(binp, "rb").read()
        os.remove(binp)
        same = got == bytes(ref)
        diff = next((i for i in range(min(len(got), len(ref))) if got[i] != ref[i]), None) if not same else None
        msg += f", bytes {len(got)} of {len(ref)}, identical: {'yes' if same else 'NO (first difference at %s)' % diff}"
        print(msg)
        sys.exit(0 if same else 1)
    print(msg)


if __name__ == "__main__":
    main()
