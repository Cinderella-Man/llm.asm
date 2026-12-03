#!/usr/bin/env python3
"""A rendered prompt's special tokens: upstream's encode_raw (bpe_harness raw) against a transcription of llama.cpp's
tokenize with parse_special (llama_vocab::impl::tokenizer_st_partition: every control, user-defined and unknown
token's text split out wherever it occurs, longest texts first; no strip attributes for Qwen), then the fork's qwen35
split (the pretok oracle) and the merge loop (bpe_ref.py) on what is left.

  GGUFPY=... special_test.py <harness> <vocab.gguf> <pretok oracle> <records> [seed]
"""
import os
import random
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pretok"))
import bpe_ref  # noqa: E402
import bpe_test  # noqa: E402
import pretok_test  # noqa: E402

NEAR = ["<|im_end", "im_end|>", "<tool_call", "tool_call>", "<<think>>", "</think", "<|", "|>", "<", ">", "<>", "< think>",
        "<THINK>", "<div>", "</div>", "<a href=\"x\">", "<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n",
        "<think>\n\n</think>\n\n", "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>",
        "<" + "x" * 300 + ">", "<" * 5, ">" * 5, "<|endoftext|>", "<<|im_start|>>", "<think><think>", "</think></think>"]


def partition(text, specials):
    frags = [("raw", 0, len(text))]
    for st, tid in specials:
        out = []
        for f in frags:
            if f[0] != "raw":
                out.append(f)
                continue
            _, off, n = f
            end = off + n
            while True:
                m = text.find(st, off, end)
                if m < 0:
                    break
                if m > off:
                    out.append(("raw", off, m - off))
                out.append(("tok", tid))
                off = m + len(st)
            if off < end:
                out.append(("raw", off, end - off))
        frags = out
    return frags


def main():
    harness, vocab, oracle, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 3)
    bpe, toks, types = bpe_ref.load_bpe(vocab)
    specials = [(t.encode("utf-8"), i) for i, t in enumerate(toks) if types[i] in (2, 3, 4)]
    specials.sort(key=lambda x: -len(x[0]))
    pool = [t for t, _ in specials] + [x.encode() for x in NEAR]
    used = {}
    texts = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 12)):
            # whole characters only: a rendered prompt is valid UTF-8 (JSON)
            parts.append(rng.choice(pool) if rng.random() < 0.5 else pretok_test.text(rng, used)[:40].encode())
        texts.append(b"".join(parts))
    # the port
    data = b"".join(struct.pack("<I", len(t)) + t for t in texts)
    blob = subprocess.run([harness, vocab, "raw"], input=data, capture_output=True, check=True).stdout
    got, at = [], 0
    for _ in texts:
        k = struct.unpack_from("<I", blob, at)[0]
        got.append(list(struct.unpack_from(f"<{k}I", blob, at + 4)))
        at += 4 + 4 * k
    # the transcription
    parts = [partition(t, specials) for t in texts]
    raws = [t[f[1]: f[1] + f[2]] for t, ps in zip(texts, parts) for f in ps if f[0] == "raw"]
    splits = iter(bpe_test.split(oracle, raws, qwen2=False))
    bad, n_special = 0, 0
    for i, ps in enumerate(parts):
        want = []
        for f in ps:
            if f[0] == "tok":
                want.append(f[1])
                n_special += 1
            else:
                for piece in next(splits):
                    want += bpe(piece)
        if want != got[i]:
            bad += 1
            if bad <= 4:
                j = next((k for k in range(min(len(want), len(got[i]))) if want[k] != got[i][k]), min(len(want), len(got[i])))
                print(f"  text {i}: first difference at id {j}: port {got[i][max(0, j - 2): j + 4]} vs the transcription "
                      f"{want[max(0, j - 2): j + 4]} ({[toks[x] for x in want[j: j + 2]]})")
    print(f"{len(texts)} texts with {len(specials)} special tokens in the vocabulary ({n_special} split out): "
          f"{len(texts) - bad} the same through encode_raw and the transcription of llama.cpp's tokenize, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
