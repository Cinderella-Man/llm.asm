#!/usr/bin/env python3
"""Token ids as the model's own vocabulary spells them (tokenizer.ggml.tokens of a GGUF file's header): to read what
a replay's sampled ids say. Reads only the header, so the first tens of MB of the first shard are enough.

  gguf_vocab.py <first shard or its first bytes> <id> [id ...]

Prints per id: the id and its token (the byte-level BPE spelling, Ġ for a space), and the ids joined as text.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_tensors import R  # noqa: E402


def vocab(path):
    r = R(open(path, "rb").read())
    if r.take(4) != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    r.u32()
    r.u64()
    nkv = r.u64()
    for _ in range(nkv):
        key, t = r.string(), r.u32()
        v = r.value(t)
        if key == "tokenizer.ggml.tokens":
            return v
    raise SystemExit("no tokenizer.ggml.tokens in the header")


def main():
    toks = vocab(sys.argv[1])
    ids = [int(x, 0) for x in sys.argv[2:]]
    for i in ids:
        print(f"{i}\t{toks[i] if 0 <= i < len(toks) else '(out of the vocabulary)'}")
    print("text:", "".join(toks[i] for i in ids if 0 <= i < len(toks)).replace("Ġ", " ").replace("Ċ", "\n"))


if __name__ == "__main__":
    main()
