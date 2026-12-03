#!/usr/bin/env python3
"""A wider BPE comparison: upstream's merge engine (bpe_harness) against a direct Python transcription of llama.cpp's
merge loop (llm_tokenizer_bpe_session::tokenize in the fork's src/llama-vocab.cpp: one symbol per byte of the
byte-level-encoded piece, a queue of adjacent pairs ordered by merge rank then by left position, stale pairs skipped,
then each symbol's text to its token, or its bytes' tokens). Texts: spec of pretok_test.py (generated) plus any files
given; pieces from the fork's qwen35 split (the pretok oracle). This is a transcription, not Miner Llama's compiled
code: the 47 strings of llama.cpp's own test (bpe_test.py) are the exact reference; this widens the inputs.

  GGUFPY=... bpe_ref.py <harness> <vocab.gguf> <pretok oracle> <records> [text files...]
"""
import heapq
import os
import random
import struct
import subprocess
import sys
import types

sys.modules.setdefault("yaml", types.ModuleType("yaml"))
sys.path.insert(0, os.environ["GGUFPY"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pretok"))
import gguf  # noqa: E402
import pretok_test  # noqa: E402
import bpe_test  # noqa: E402


def byte_map():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_bpe(vocab_path):
    """-> (bpe(raw bytes) -> ids, tokens, token types) for a vocabulary-only GGUF."""
    r = gguf.GGUFReader(vocab_path)
    f = r.fields["tokenizer.ggml.tokens"]
    toks = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    f = r.fields["tokenizer.ggml.merges"]
    ranks = {}
    for k, i in enumerate(f.data):
        a, b = bytes(f.parts[i]).decode("utf-8").split(" ", 1)
        ranks.setdefault((a, b), k)
    tid = {t: i for i, t in enumerate(toks)}
    bm = byte_map()

    def bpe(raw):
        word = "".join(bm[b] for b in raw)
        sym = list(word)                       # one symbol per byte
        n_ = [1] * len(sym)
        text = sym[:]
        nxt = list(range(1, len(sym))) + [-1]
        prv = list(range(-1, len(sym) - 1))
        q = []

        def add(l, rr):
            if l < 0 or rr < 0:
                return
            k = ranks.get((text[l], text[rr]))
            if k is not None:
                heapq.heappush(q, (k, l, rr, text[l] + text[rr]))
        for i in range(1, len(sym)):
            add(i - 1, i)
        while q:
            k, l, rr, t = heapq.heappop(q)
            if not text[l] or not text[rr] or text[l] + text[rr] != t:
                continue
            text[l] = t
            text[rr] = ""
            nxt[l] = nxt[rr]
            if nxt[rr] >= 0:
                prv[nxt[rr]] = l
            add(prv[l], l)
            add(l, nxt[l])
        out = []
        for t in text:
            if t:
                if t in tid:
                    out.append(tid[t])
                else:
                    out += [tid[c] for c in t]
        return out

    f = r.fields["tokenizer.ggml.token_type"]
    types = [int(f.parts[i][0]) for i in f.data]
    return bpe, toks, types


def main():
    harness, vocab_path, oracle, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    bpe, toks, types = load_bpe(vocab_path)
    rng = random.Random(11)
    used = {}
    texts = [pretok_test.text(rng, used).encode("utf-8") for _ in range(n)]
    for path in sys.argv[5:]:
        body = open(path, "rb").read().decode("utf-8", "replace").encode("utf-8")
        texts.append(body)
    splits = bpe_test.split(oracle, texts, qwen2=False)
    got = bpe_test.encode(harness, vocab_path, splits)
    bad = 0
    ids = 0
    for i, pieces in enumerate(splits):
        want = [t for p in pieces for t in bpe(p)]
        ids += len(want)
        if want != got[i]:
            bad += 1
            if bad <= 4:
                print(f"  text {i}: port {got[i][:12]} vs the transcription {want[:12]}")
    print(f"{len(texts)} texts ({sum(map(len, splits))} pieces, {ids} ids; {len(sys.argv) - 5} files): "
          f"{len(texts) - bad} the same through upstream's merge engine and the transcription of llama.cpp's, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
