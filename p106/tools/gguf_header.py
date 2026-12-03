#!/usr/bin/env python3
"""A GGUF file's metadata alone, byte for byte, as a vocabulary-only GGUF (the same header and key-value section, no
tensors; the split.* keys of a shard dropped, so that it loads on its own), plus a summary: every scalar key, the length of every array, and sha256s of the tokenizer's arrays and the
chat template. Reads only the start of the file; no numpy. For the port's tokenizer and prompt checks with Flash-Next's
own vocabulary and template (LA44, LA42), from a model shard that is too big to copy.

  gguf_header.py <shard.gguf> <out.gguf> > summary.txt
"""
import hashlib
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class R:
    def __init__(self, f):
        self.f, self.raw = f, bytearray()

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        self.raw += b
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64())


def value(r, t):
    if t == 8:
        return r.string()
    if t == 9:
        et, n = r.u32(), r.u64()
        if et == 8:
            return [r.string() for _ in range(n)]
        if et == 9:
            raise ValueError("nested arrays")
        return list(struct.unpack("<" + FMT[et][1] * n, r.take(SIZES[et] * n)))
    return struct.unpack(FMT[t], r.take(SIZES[t]))[0]


def main():
    with open(sys.argv[1], "rb") as f:
        r = R(f)
        if r.take(4) != b"GGUF":
            sys.exit("not a GGUF file")
        version = r.u32()
        n_tensors, n_kv = r.u64(), r.u64()
        kvs, kept, n_kept = {}, bytearray(), 0
        for _ in range(n_kv):
            at = len(r.raw)
            k = r.string().decode()
            t = r.u32()
            kvs[k] = (t, value(r, t))
            if not k.startswith("split."):
                kept += r.raw[at:]
                n_kept += 1
        kv_bytes = bytes(kept)
    with open(sys.argv[2], "wb") as out:              # the same metadata, no tensors
        out.write(b"GGUF" + struct.pack("<IQQ", version, 0, n_kept) + kv_bytes)
    print(f"version {version}, {n_tensors} tensors, {n_kv} keys, metadata {len(kv_bytes)} bytes, "
          f"sha256 {hashlib.sha256(kv_bytes).hexdigest()}")
    for k, (t, v) in sorted(kvs.items()):
        if isinstance(v, list):
            h = hashlib.sha256(b"\0".join(x if isinstance(x, bytes) else str(x).encode() for x in v)).hexdigest()
            print(f"{k}: array of {len(v)}, sha256 {h[:16]}")
        elif isinstance(v, bytes):
            s = v.decode("utf-8", "replace")
            print(f"{k}: " + (f"text of {len(v)} bytes, sha256 {hashlib.sha256(v).hexdigest()[:16]}" if len(v) > 80 else repr(s)))
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
