#!/usr/bin/env python3
"""Every tensor of a GGUF file (or of each shard of a split model), from the start of the file alone: name, type,
dimensions, offset in the shard's data section and bytes, as TSV. The type sizes come from the port's own table
(00-engine/kernels/sm61/ggml_types.inc, generated from Miner Llama's gguf-py), so the fork's types (Q2_0 is 42) size
right. Reads only the header, so the first few tens of MB of a shard are enough (the tokenizer is the bulk).

  gguf_tensors.py <ggml_types.inc> <shard.gguf or its first bytes> [more shards] > tensors.tsv

Columns: shard, index, name, type id, type name, dims (comma-separated, ne0 first), offset, bytes, alignment.
"""
import re
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def types(inc):
    out = {}
    for line in open(inc, encoding="utf-8"):
        m = re.match(r"\s*dw (\d+), (\d+)\s*; (\d+)(?: (\S+))?", line)
        if m:
            out[int(m.group(3))] = (int(m.group(1)), int(m.group(2)), m.group(4) or "")
    return out


class R:
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, n):
        if self.p + n > len(self.d):
            raise EOFError("the header runs past the bytes given: copy more of the shard")
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et in SIZES:
                self.take(SIZES[et] * n)
                return None
            return [self.value(et) for _ in range(n)]
        raw = self.take(SIZES[t])
        return struct.unpack({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                              10: "<Q", 11: "<q", 12: "<d"}[t], raw)[0]


def tensors(path, tt):
    r = R(open(path, "rb").read())
    if r.take(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    r.u32()
    nt, nkv = r.u64(), r.u64()
    align = 32
    for _ in range(nkv):
        key, t = r.string(), r.u32()
        v = r.value(t)
        if key == "general.alignment":
            align = v
    out = []
    for i in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ, off = r.u32(), r.u64()
        blk, bsz, tname = tt[typ]
        n = 1
        for d in dims:
            n *= d
        out.append((i, name, typ, tname, dims, off, n // blk * bsz))
    return out, align


def main():
    tt = types(sys.argv[1])
    print("shard\tindex\tname\ttype\ttype_name\tdims\toffset\tbytes\talign")
    for k, path in enumerate(sys.argv[2:], 1):
        rows, align = tensors(path, tt)
        for i, name, typ, tname, dims, off, nb in rows:
            print(f"{k}\t{i}\t{name}\t{typ}\t{tname}\t{','.join(map(str, dims))}\t{off}\t{nb}\t{align}")


if __name__ == "__main__":
    main()
