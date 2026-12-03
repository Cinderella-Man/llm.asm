#!/usr/bin/env python3
"""The rows pass_inputs.py --plan lists, read from the GGUF shards on the machine that has them, into one file in the
plan's order (only reads: a header parse per shard and the rows themselves).

  fetch_rows.py <shard 1> <shard 2> <shard 3> < plan.tsv > rows.bin

A plan line is: shard (1-based), offset (bytes in the file, or "data+N": N bytes into the shard's data section), bytes.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_tensors import R  # noqa: E402


def data_start(path):
    with open(path, "rb") as f:
        head = f.read(64 << 20)
    r = R(head)
    r.take(4)
    r.u32()
    nt, nkv = r.u64(), r.u64()
    align = 32
    for _ in range(nkv):
        key, t = r.string(), r.u32()
        v = r.value(t)
        if key == "general.alignment":
            align = v
    for _ in range(nt):
        r.string()
        nd = r.u32()
        for _ in range(nd):
            r.u64()
        r.u32()
        r.u64()
    return (r.p + align - 1) // align * align


def main():
    shards = sys.argv[1:4]
    starts = {}
    files = {}
    out = sys.stdout.buffer
    for line in sys.stdin:
        s, off, n = line.rstrip("\n").split("\t")
        k = int(s) - 1
        if k not in files:
            files[k] = open(shards[k], "rb")
        if off.startswith("data+"):
            if k not in starts:
                starts[k] = data_start(shards[k])
            pos = starts[k] + int(off[5:])
        else:
            pos = int(off)
        files[k].seek(pos)
        out.write(files[k].read(int(n)))


if __name__ == "__main__":
    main()
