#!/usr/bin/env python3
"""Which carved cubin holds the kernel of each given launch of a census replay table (LA55): the build script needs the
cubin to load a replayed kernel from, and the census keeps kernel names with the build's hashes taken out.

  find_cubin.py <replay.tsv[.gz]> <cubin dir> <launch index> ...

Prints launch, cubin (its file name without .sm_61.cubin, as build_first_light.sh names them) and the kernel; "-" when
no cubin has it, several names when more than one do.
"""
import gzip
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sm61"))
from census_table import norm  # noqa: E402
from elf_text import sections  # noqa: E402


def main():
    path, cdir = sys.argv[1], sys.argv[2]
    want = [int(a) for a in sys.argv[3:]]
    op = gzip.open if path.endswith(".gz") else open
    names = {}
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0].isdigit() and int(c[0]) in want:
                names[int(c[0])] = norm(c[2])
    where = {}
    for fn in sorted(os.listdir(cdir)):
        if not fn.endswith(".sm_61.cubin"):
            continue
        data = open(os.path.join(cdir, fn), "rb").read()
        for n, _ in sections(data):
            if n.startswith(".text."):
                where.setdefault(norm(n[6:]), []).append(fn[: -len(".sm_61.cubin")])
    for i in want:
        if i not in names:
            print(f"{i}\t-\tno such launch")
            continue
        print(f"{i}\t{','.join(where.get(names[i], ['-']))}\t{names[i]}")


if __name__ == "__main__":
    main()
