#!/usr/bin/env python3
"""The port's full-row grammar mask (gbnf_harness --mask) against Miner Llama's grammar sampler (mask_oracle) with a
model's real vocabulary, step by step: the agent check's tool-call grammar on recorded replies (the generation prompt,
the reasoning, the content, the tool calls in the Qwen3-Coder layout, then <|im_end|>), and random grammars on texts
made of their own literals; every text tokenized by Miner Llama's tokenizer (tok_oracle). Each step's mask (how many
of the vocabulary's tokens are refused, and a hash of which) and where a token is refused must be the same.

  mask_test.py <harness> <mask_oracle> <tok_oracle> <vocab.gguf> <pieces.bin> <agent.gbnf> <bodies.gz,...> \\
      <n replies> <max tokens a reply> <n random> <seed>
"""
import concurrent.futures
import gzip
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gbnf_test as T  # noqa: E402

GEN = "<|im_start|>assistant\n<think>\n"
IM_END = 248046


def tokenize(tok, vocab, texts):
    data = b"".join(struct.pack("<I", len(t)) + t for t in texts)
    out = subprocess.run([tok, vocab], input=data, capture_output=True, check=True).stdout
    res, i = [], 0
    for _ in texts:
        n = struct.unpack_from("<I", out, i)[0]
        res.append(list(struct.unpack_from(f"<{n}I", out, i + 4)))
        i += 4 + 4 * n
    return res


def replies(paths, n):
    out = []
    for p in paths:
        for line in gzip.open(p, "rt", encoding="utf-8", errors="replace"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            rep = r.get("reply")
            if not isinstance(rep, dict):
                continue
            msg = rep.get("choices", [{}])[0].get("message") if "choices" in rep else rep
            reasoning, content = msg.get("reasoning_content") or "", msg.get("content") or ""
            raw = (reasoning + "\n</think>\n\n" if reasoning else "") + content
            for c in msg.get("tool_calls") or []:
                fn = c.get("function", c)
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                raw += "\n\n<tool_call>\n<function=" + fn["name"] + ">\n"
                for k, v in args.items():
                    raw += "<parameter=" + k + ">\n" + (v if isinstance(v, str) else json.dumps(v)) + "\n</parameter>\n"
                raw += "</function>\n</tool_call>"
            out.append(raw)
    random.Random(1).shuffle(out)
    return out[:n]


def run(prog, args, files, limit=300):
    try:
        p = subprocess.run([prog] + args + files, capture_output=True, timeout=limit)
        return p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return "timeout"


def run_each(prog, args, files, limit=60):
    """One run per case when a chunk did not finish: a case the program does not finish gives ["died"]."""
    out = []
    for f in files:
        b = blocks(run(prog, args, [f], limit))
        out.append(b[0] if len(b) == 1 else ["died"])
    return out


def blocks(text):
    out, cur = [], None
    for line in text.splitlines():
        if line in ("ok", "error") or line.startswith("capacity"):
            if cur is not None:
                out.append(cur)
            cur = [line]
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        out.append(cur)
    return out


def main():
    harness, oracle, tok, vocab, pieces, agent = sys.argv[1:7]
    bodies = sys.argv[7].split(",")
    n_rep, max_tok, n_rand, seed = int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10]), int(sys.argv[11])
    gtext = open(agent).read()
    cases, names = [], []
    reps = replies(bodies, n_rep)
    for k, ids in enumerate(tokenize(tok, vocab, [(GEN + t).encode() for t in reps])):
        cases.append(gtext + "\n%%%%\n" + "".join(f"{i}\n" for i in ids[:max_tok]) + (f"{IM_END}\n" if len(ids) <= max_tok else ""))
        names.append(f"reply {k}")
    r = random.Random(seed)
    grams, texts = [], []
    for k in range(n_rand):
        g = T.grammar(r)
        grams.append(g)
        texts.append(T.make_input(r, g).replace(b"\x01", b""))
    for k, (g, ids) in enumerate(zip(grams, tokenize(tok, vocab, texts))):
        cases.append(g + "\n%%%%\n" + "".join(f"{i}\n" for i in ids) + (f"{IM_END}\n" if r.random() < 0.5 else ""))
        names.append(f"random {k}")
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for k, c in enumerate(cases):
            p = os.path.join(d, f"{k}.txt")
            open(p, "w", encoding="utf-8", errors="surrogateescape").write(c)
            paths.append(p)
        chunks = [paths[i:i + 25] for i in range(0, len(paths), 25)]

        def both(ch):                                   # a chunk through the fork and the port, each with a time limit
            o, h = blocks(run(oracle, [vocab], ch)), blocks(run(harness, ["--mask", pieces], ch))
            if len(o) != len(ch):
                o = run_each(oracle, [vocab], ch)
            if len(h) != len(ch):
                h = run_each(harness, ["--mask", pieces], ch)
            return o, h
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(both, chunks))
    steps = stops = ok = err = 0
    left = []
    k = 0
    for ch, (bo, bh) in zip(chunks, res):
        for j in range(len(ch)):                    # cases the fork's own sampler does not finish: left out, counted
            if bo[j] == ["died"]:
                left.append(names[k + j])
                bh[j] = ["died"]
        if len(bo) != len(ch) or len(bh) != len(ch):
            print(f"FAIL  output count: fork {len(bo)}, port {len(bh)}, cases {len(ch)} (from {names[k]})")
            sys.exit(1)
        for x, y in zip(bh, bo):
            if x != y:
                for lx, ly in zip(x + ["<none>"] * len(y), y + ["<none>"] * len(x)):
                    if lx != ly:
                        print(f"FAIL  {names[k]}: port {lx!r}, fork {ly!r}")
                        break
                sys.exit(1)
            if y == ["died"]:
                k += 1
                continue
            if y[0] == "ok":
                ok += 1
                steps += sum(1 for l in y if l.startswith("m "))
                stops += sum(1 for l in y if l.startswith("stop"))
            else:
                err += 1
            k += 1
    print(f"ok    {len(cases)} cases ({len(reps)} recorded replies, {n_rand} random grammars), {steps} full-row masks over "
          f"the whole vocabulary the same, step by step; {stops} cases end at a token both refuse; {err} grammars both refuse")
    if left:
        print(f"      left out: {len(left)} cases the fork's own sampler did not finish within the time limit ({left[:5]})")


if __name__ == "__main__":
    main()
