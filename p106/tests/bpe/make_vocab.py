#!/usr/bin/env python3
"""A vocabulary-only GGUF for upstream's tokenizer from one of llama.cpp's test vocabularies: the tokens, merges and
token types, plus <think> and </think> at the end if missing (upstream's tokenizer_init looks them up; ids past the
vocabulary's own never take part in a merge).

  GGUFPY=<gguf-py> make_vocab.py <ggml-vocab-*.gguf> <out.gguf>
"""
import os
import struct
import sys
import types

sys.modules.setdefault("yaml", types.ModuleType("yaml"))   # gguf-py imports it for model cards only
sys.path.insert(0, os.environ["GGUFPY"])
import gguf  # noqa: E402


def field(r, name):
    f = r.fields[name]
    return [f.parts[i] for i in f.data]


def main():
    r = gguf.GGUFReader(sys.argv[1])
    toks = [bytes(x) for x in field(r, "tokenizer.ggml.tokens")]
    merges = [bytes(x) for x in field(r, "tokenizer.ggml.merges")]
    types = [int(x[0]) for x in field(r, "tokenizer.ggml.token_type")]
    for extra in (b"<think>", b"</think>"):
        if extra not in toks:
            toks.append(extra)
            types.append(3)                     # control
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 3))

    def key(k):
        out.extend(struct.pack("<Q", len(k)) + k)

    def strings(k, xs):
        key(k)
        out.extend(struct.pack("<IIQ", 9, 8, len(xs)))
        for x in xs:
            out.extend(struct.pack("<Q", len(x)) + x)

    strings(b"tokenizer.ggml.tokens", toks)
    strings(b"tokenizer.ggml.merges", merges)
    key(b"tokenizer.ggml.token_type")
    out.extend(struct.pack("<IIQ", 9, 5, len(types)) + struct.pack(f"<{len(types)}i", *types))
    open(sys.argv[2], "wb").write(out)
    print(f"{len(toks)} tokens, {len(merges)} merges")


if __name__ == "__main__":
    main()
