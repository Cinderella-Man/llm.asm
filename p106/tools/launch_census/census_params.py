#!/usr/bin/env python3
"""The parameter blocks of a census (launch_log.c with LAUNCH_PARAMS=1) read field by field: per launch of the chosen
pass, the kernel and each parameter's name, type and value (integers and floats decoded, pointers in hex), from the
cubin tables (kernel_named.tsv: per kernel "name type@offset:size; ..."). For building the port's launches (LA32)
with exactly Miner Llama's parameters.

  census_params.py <launches.tsv> <kernel_named.tsv> [--gap 3000] [--pass N] [--limit 60]
"""
import re
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from census_table import norm  # noqa: E402


def fields(cells):
    out = []
    for cell in cells.split("; "):
        m = re.match(r"(?:(\S+) )?(.+)@(\d+):(\d+)$", cell)
        if m:
            out.append((m.group(1) or "?", m.group(2), int(m.group(3)), int(m.group(4))))
    return out


def value(t, raw):
    if "*" in t:
        return hex(struct.unpack("<Q", raw)[0]) if len(raw) == 8 else raw.hex()
    if t in ("float",) and len(raw) == 4:
        return f"{struct.unpack('<f', raw)[0]:g}"
    if len(raw) in (1, 2, 4, 8) and re.match(r"(unsigned |signed )?(int|long|short|char|bool|uint\d+_t|int\d+_t|size_t)", t):
        return str(int.from_bytes(raw, "little", signed=not t.startswith(("unsigned", "uint", "size_t", "bool"))))
    return raw.hex()


def main():
    log, table = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    gap = int(a[a.index("--gap") + 1]) if "--gap" in a else 3000
    want = int(a[a.index("--pass") + 1]) if "--pass" in a else None
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else 60
    lay = {}
    for line in open(table, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 4:
            lay.setdefault(norm(f[1]), (f[0], fields(f[3])))
    k, last, shown = 0, None, 0
    for line in open(log, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        t = int(f[0])
        if last is not None and t - last > gap * 1000:
            k += 1
        last = t
        if want is not None and k != want:
            continue
        raw = bytes.fromhex(f[8])
        cub, flds = lay.get(norm(f[3]), ("?", []))
        name = re.sub(r"^_Z\d+", "", f[3])[:60]
        parts = [f"{n}={value(ty, raw[o:o + sz])}" for n, ty, o, sz in flds if o + sz <= len(raw)]
        print(f"pass {k} card {f[1]} {name} g{f[4]} b{f[5]} s{f[6]} [{len(raw)} B]: " + ", ".join(parts)[:400])
        shown += 1
        if shown >= limit:
            break


if __name__ == "__main__":
    main()
