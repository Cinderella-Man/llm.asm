#!/usr/bin/env python3
"""LA89: token texts from a GGUF vocabulary (tokenizer.ggml.tokens), and the tokens whose text is a given string.
A minimal GGUF reader, standard library only.
  vocab_pieces.py <vocab.gguf> --ids 14,12767,2653 [--find <text> ...] [--prefix-of <text>] [--suffix <text>]"""
import struct
import sys


def tokens(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    magic, ver = f.read(4), rd("I")[0]
    assert magic == b"GGUF", magic
    _, nkv = rd("QQ")

    def string():
        n = rd("Q")[0]
        return f.read(n)

    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et, n = rd("IQ")
            return [value(et) for _ in range(n)]
        return rd(sizes[t])[0]

    for _ in range(nkv):
        key = string().decode()
        t = rd("I")[0]
        v = value(t)
        if key == "tokenizer.ggml.tokens":
            return [x.decode("utf-8", "replace") for x in v]
    raise SystemExit("no tokenizer.ggml.tokens")


def main():
    toks = tokens(sys.argv[1])
    args = sys.argv[2:]
    print(len(toks), "tokens")
    if "--ids" in args:
        for i in args[args.index("--ids") + 1].split(","):
            print(i, repr(toks[int(i)]))
    if "--find" in args:
        for want in args[args.index("--find") + 1:]:
            if want.startswith("--"):
                break
            print("find", repr(want), [i for i, t in enumerate(toks) if t == want])


if __name__ == "__main__":
    main()
