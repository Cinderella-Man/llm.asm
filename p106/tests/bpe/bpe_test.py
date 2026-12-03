#!/usr/bin/env python3
"""Upstream's BPE merges against llama.cpp's expected ids for one of its test vocabularies (ggml-vocab-*.gguf.inp and
.out: the ids llama.cpp's tokenizer test requires). Each test string is cut into pieces by the fork's own split (the
pretok oracle) and each piece goes through upstream's merge engine (bpe_harness).

  bpe_test.py <harness> <vocab.gguf> <pretok oracle> <.inp> <.out>
"""
import os
import struct
import subprocess
import sys


def split(oracle, texts, qwen2):
    data = b"".join(struct.pack("<I", len(t)) + t for t in texts)
    env = dict(os.environ, PRETOK_QWEN2="1" if qwen2 else "0")
    blob = subprocess.run([oracle], input=data, capture_output=True, check=True, env=env).stdout
    out, at = [], 0
    for t in texts:
        k = struct.unpack_from("<I", blob, at)[0]
        lens = struct.unpack_from(f"<{k}I", blob, at + 4)
        at += 4 + 4 * k
        pieces, p = [], 0
        for L in lens:
            pieces.append(t[p: p + L])
            p += L
        out.append(pieces)
    return out


def encode(harness, gguf, splits):
    data = b""
    for pieces in splits:
        data += struct.pack("<I", len(pieces)) + b"".join(struct.pack("<I", len(p)) + p for p in pieces)
    blob = subprocess.run([harness, gguf], input=data, capture_output=True, check=True).stdout
    out, at = [], 0
    for _ in splits:
        k = struct.unpack_from("<I", blob, at)[0]
        out.append(list(struct.unpack_from(f"<{k}I", blob, at + 4)))
        at += 4 + 4 * k
    return out


def main():
    harness, gguf, oracle, inp, outp = sys.argv[1:6]
    texts = [t.encode("utf-8") for t in open(inp, encoding="utf-8").read().split("\n__ggml_vocab_test__\n")]
    want = [[int(x) for x in line.split()] for line in open(outp).read().split("\n")[: len(texts)]]
    got = encode(harness, gguf, split(oracle, texts, qwen2=True))
    bad = [i for i in range(len(texts)) if got[i] != want[i]]
    n_ids = sum(map(len, want))
    print(f"{len(texts)} test strings of {os.path.basename(inp)}, cut by the fork's Qwen2 split: {len(texts) - len(bad)} "
          f"give llama.cpp's expected ids ({n_ids} ids), {len(bad)} differ")
    for i in bad[:5]:
        print(f"  {texts[i][:40]!r}: port {got[i][:16]} vs expected {want[i][:16]}")
    got35 = encode(harness, gguf, split(oracle, texts, qwen2=False))
    d35 = [i for i in range(len(texts)) if got35[i] != want[i]]
    print(f"for the record, cut by the qwen35 split instead: {len(d35)} differ from the Qwen2 expectations" +
          ("" if not d35 else " (" + ", ".join(repr(texts[i][:24].decode("utf-8", "replace")) for i in d35[:4]) +
           ": the qwen35 split keeps combining marks in letter runs)"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
