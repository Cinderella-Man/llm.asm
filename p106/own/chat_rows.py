#!/usr/bin/env python3
"""LA100: what the chat program reads of the first GGUF shard at run time, for own_load --rows (p106/own/, docs
own_program.md "LA100: the chat"). After the switch the chat (gp10x_chat --resume ... --chat) reads, of the first shard:
its header (the vocabulary, the merges, the chat template and the other metadata: chat_vocab_open maps the file and
reads them from the mapping; own.bin's layer copies the range from offset 0 into fresh memory at the mapping), and per
fed token its row of token_embd (pread; any token can come, so all 248,320 rows, about 273 MB). The n-gram table (the
third shard) is read from the SSD by own.bin itself (own_disk.asm), or through Linux in a hosted run (--host-file).

  chat_rows.py <first shard> [--as <path>] [--also <rows manifest>] > rows.txt

Writes "<path> <offset> <bytes>  # what" lines: the header (from 0 to the data's start, the GGUF's alignment), the whole
token_embd. --as names the shard as the program opens it (default: as given). --also appends the lines of another
manifest that are not for the first shard (handover_rows.py's rows of the table: own.bin reads them again from the disk
before the program starts and compares them, the disk's check).
"""
import os
import struct
import sys

GG_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
            11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 20: (32, 18), 30: (1, 2)}
GG_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def die(msg):
    print(f"chat_rows.py: {msg}", file=sys.stderr)
    sys.exit(1)


def gguf_header(path):
    """-> (kv, tensors {name: (dims, type, absolute offset)}, the data's start)"""
    f = open(path, "rb")

    def take(n):
        b = f.read(n)
        if len(b) != n:
            die(f"{path}: the GGUF header ends early")
        return b

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def string():
        return take(u64())

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et, n = u32(), u64()
            if et == 8:
                for _ in range(n):
                    string()
            elif et == 9:
                die(f"{path}: nested arrays")
            else:
                take(struct.calcsize(GG_SCALAR[et]) * n)
            return None
        return struct.unpack(GG_SCALAR[t], take(struct.calcsize(GG_SCALAR[t])))[0]

    if take(4) != b"GGUF":
        die(f"{path}: not a GGUF file")
    if u32() != 3:
        die(f"{path}: not GGUF version 3")
    nt, nkv = u64(), u64()
    kv = {}
    for _ in range(nkv):
        k, t = string().decode("utf-8", "replace"), u32()
        kv[k] = value(t)
    align = kv.get("general.alignment", 32)
    tens = {}
    for _ in range(nt):
        name = string().decode("utf-8", "replace")
        dims = [u64() for _ in range(u32())]
        typ, off = u32(), u64()
        tens[name] = (dims, typ, off)
    data = -(-f.tell() // align) * align
    return kv, {n: (d, t, data + o) for n, (d, t, o) in tens.items()}, data


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        die("usage: chat_rows.py <first shard> [--as <path>] [--also <rows manifest>]")
    shard, as_path, also = a[0], a[0], None
    i = 1
    while i < len(a):
        if a[i] == "--as" and i + 1 < len(a):
            as_path = a[i + 1]
        elif a[i] == "--also" and i + 1 < len(a):
            also = a[i + 1]
        else:
            die(f"unknown argument {a[i]}")
        i += 2
    kv, tens, data = gguf_header(shard)
    if "token_embd.weight" not in tens or "tokenizer.ggml.tokens" not in kv:
        die(f"{shard}: no token_embd.weight or no vocabulary: not the first shard")
    dims, typ, off = tens["token_embd.weight"]
    if typ not in GG_TYPES or len(dims) != 2:
        die(f"token_embd.weight: type {typ}, dims {dims} not understood")
    blk, bsz = GG_TYPES[typ]
    row = dims[0] // blk * bsz
    size = os.path.getsize(shard)
    if off + row * dims[1] > size:
        die("token_embd.weight goes past the file's end")
    print(f"# chat_rows.py: the first shard's header and token_embd for the chat after the switch (LA100)")
    print(f"{as_path} 0 {data}  # the header: metadata (the vocabulary, the merges, the template) and tensor infos")
    print(f"{as_path} {off} {row * dims[1]}  # token_embd: {dims[1]} rows of {row} bytes (type {typ})")
    if also:
        real = os.path.realpath(shard)
        n = 0
        for line in open(also, encoding="utf-8"):
            w = line.split("#")[0].split()
            if len(w) != 3 or os.path.realpath(w[0]) == real or w[0] == as_path:
                continue
            print(line.rstrip("\n"))
            n += 1
        print(f"# {n} lines from {also} (not the first shard's)")


if __name__ == "__main__":
    main()
