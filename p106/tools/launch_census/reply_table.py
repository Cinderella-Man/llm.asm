#!/usr/bin/env python3
"""The reply test's draws as a table (LA58): per reply token, card 8's results to the host (the token drawn, the
candidates top-p left with their logits and probabilities), the sampler's draw (the k-th of the request's
std::mt19937, pass_bookkeeping.sampler_draws) and Miner Llama's token at the same place, spelled with the model's
vocabulary. Shows where the port's reply parts from Miner Llama's and why: the draw falls in another candidate's
share of the cumulative probability. The margin: how far the draw is from the nearest boundary between candidates
that would change the token (none with one candidate).

  reply_table.py <the test's output> <first GGUF shard or its first bytes> [<seed>: 42]

Card 8's results, in the order the test prints them after the prompt's last pass and each reply pass: 4 bytes (the
token), 80 (20 logits, -inf past the candidates top-p kept), 80 (their probabilities), 80 (their ids).
"""
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pass_bookkeeping as pb  # noqa: E402
from gguf_vocab import vocab  # noqa: E402


def f32(x):
    return struct.unpack("<f", struct.pack("<I", x))[0]


def main():
    out, head = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    res, toks = [], []
    want = 0                                    # words still to come for the last result (the test prints the
    for ln in open(out, encoding="utf-8", errors="replace"):   # token's line inside the first result's)
        m = re.search(r"reply token (\d+): the port (\d+), Miner Llama (\d+)", ln)
        if m:
            toks.append((int(m.group(2)), int(m.group(3))))
        m = re.match(r"card 8's result to the host, (\d+) bytes: (.*)", ln)
        if m:
            res.append((int(m.group(1)), []))
            want = int(m.group(1)) // 4
            ln = m.group(2)
        if want:
            words = [int(x, 16) for x in re.findall(r"0x[0-9a-f]+", ln)][:want]
            res[-1][1].extend(words)
            want -= len(words)
    voc = vocab(head)
    sp = lambda t: voc[t].replace("Ġ", " ").replace("Ċ", "\\n") if 0 <= t < len(voc) else f"<{t}>"
    draws = pb.sampler_draws(seed, len(toks))
    groups = [res[i:i + 4] for i in range(0, len(res), 4)]
    print("| # | Draw | The port's candidates (probability) | The port's token | Margin | Miner Llama's | |")
    print("|---|---|---|---|---|---|---|")
    for n, (g, (port, ml)) in enumerate(zip(groups, toks), 1):
        if [b for b, _ in g] != [4, 80, 80, 80]:
            raise SystemExit(f"reply token {n}: card 8's results are {[b for b, _ in g]} bytes, not 4, 80, 80, 80")
        tok = g[0][1][0]
        probs = [f32(x) for x in g[2][1]]
        ids = g[3][1]
        lg = [f32(x) for x in g[1][1]]
        cands = [(ids[i], probs[i], lg[i]) for i in range(20) if lg[i] != float("-inf")]
        c = ", ".join(f"{i} \"{sp(i)}\" {p:.4f}" for i, p, _ in cands)
        mark = "same" if port == ml else "**differs**"
        cum, edges = 0.0, []
        for _, p, _ in cands[:-1]:
            cum += p
            edges.append(cum)                               # the boundaries between candidates
        d = float(draws[n - 1])
        margin = f"{min(abs(d - e) for e in edges):.4f}" if edges else "none"
        print(f"| {n} | {d:.6f} | {c} | {port} \"{sp(port)}\" | {margin} | {ml} \"{sp(ml)}\" | {mark} |")
        if tok != port:
            raise SystemExit(f"reply token {n}: card 8's first result {tok}, the test's line says {port}")
    agree = next((i for i, (a, b) in enumerate(toks) if a != b), len(toks))
    print(f"\nthe port's reply: {''.join(sp(a) for a, _ in toks)!r}")
    print(f"Miner Llama's:    {''.join(sp(b) for _, b in toks)!r}")
    print(f"the first {agree} of {len(toks)} tokens agree")


if __name__ == "__main__":
    main()
