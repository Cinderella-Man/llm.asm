#!/usr/bin/env python3
"""The reply test's own inputs against Miner Llama's (LA58): gp10x_reply_test makes each reply pass's inputs at run
time with the port's input code (assembly) and writes each card's, in the order it uploads them, to
<run>/reply_in/p<pass>_c<card>.bin. While the port's reply has the same tokens as Miner Llama's, those bytes must be
Miner Llama's uploads of the same pass, byte for byte (the census run's UPLOAD_DIR); once the replies part, the
token-dependent inputs (the embedding, the n-gram rows) differ and the rest (positions, cache rows, pool ranges, the
pool tables' update, the sampler's draw, the constants) must still be the same.

  reply_check.py <run> <reply_in dir> <the test's output>

<run>: the census run (uploads/index.tsv, launches.tsv, prompt_tokens.json); the test's output gives the port's reply
("reply token N: the port X, Miner Llama Y" lines). Prints per reply pass and card whether the bytes are Miner Llama's
and, if not, which uploads differ; exit 1 when an input that should agree does not.
"""
import bisect
import json
import os
import re
import sys

import numpy as np


def positions_of(b):
    if len(b) % 16 or not b or len(b) > 4096:
        return None
    v = np.frombuffer(b, dtype=np.int32)
    n = len(b) // 16
    s = int(v[0])
    ref = np.arange(s, s + n, dtype=np.int32)
    if v.any() and all(np.array_equal(v[j * n:(j + 1) * n], ref) for j in range(3)) and not v[3 * n:].any():
        return s, n
    return None


def main():
    run, rin, out = sys.argv[1:4]
    n_prompt = len(json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"])
    port, ml = [], []
    for ln in open(out, encoding="utf-8", errors="replace"):
        m = re.search(r"reply token (\d+): the port (\d+), Miner Llama (\d+)", ln)
        if m:
            port.append(int(m.group(2)))
            ml.append(int(m.group(3)))
    ups = {}
    for ln in open(os.path.join(run, "uploads", "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        ups.setdefault(int(f[2]), []).append((int(f[1]), int(f[3], 16), int(f[4]), f[5]))
    times = {}
    for ln in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = ln.split("\t", 2)
        times.setdefault(int(f[1]), []).append(int(f[0]))
    for k in times:
        times[k].sort()

    def read_up(u):
        return open(os.path.join(run, "uploads", u[3]), "rb").read()

    bad = 0
    checked = {"same": 0, "token-dependent differ": 0}
    for k in sorted(ups):
        groups, cur, last_li = [], [], None
        for u in sorted(ups[k]):
            li = bisect.bisect_left(times.get(k, []), u[0])
            if cur and li != last_li:
                groups.append(cur)
                cur = []
            cur.append(u)
            last_li = li
        if cur:
            groups.append(cur)
        pr = {}
        for grp in groups:
            for u in grp:
                if u[2] == 16:
                    pp = positions_of(read_up(u))
                    if pp and pp[1] == 1 and pp[0] >= n_prompt and pp[0] - n_prompt not in pr:
                        pr[pp[0] - n_prompt] = grp
        for j in sorted(pr):
            fn = os.path.join(rin, f"p{j + 1:02d}_c{k}.bin")
            if not os.path.exists(fn):
                continue
            got = open(fn, "rb").read()
            want = [read_up(u) for u in pr[j]]
            if len(got) != sum(len(w) for w in want):
                print(f"reply pass {j + 1}, card {k}: {len(got)} bytes, Miner Llama uploaded {sum(len(w) for w in want)}")
                bad += 1
                continue
            same_hist = port[:j + 1] == ml[:j + 1]          # the tokens fed so far (the pass feeds token j + 1)
            o, diff = 0, []
            for e, w in enumerate(want):
                if got[o:o + len(w)] != w:
                    diff.append((e, len(w)))
                o += len(w)
            if not diff:
                checked["same"] += 1
                continue
            # once the replies part only the token's embedding and n-gram rows (10,240 bytes each) may differ
            tokdep = all(n == 10240 for _, n in diff)
            if same_hist or not tokdep:
                bad += 1
                print(f"reply pass {j + 1}, card {k}: uploads {diff} (index, bytes) differ from Miner Llama's"
                      f"{' with the same tokens fed' if same_hist else ''}")
            else:
                checked["token-dependent differ"] += 1
    print(f"the port's reply:   {port}")
    print(f"Miner Llama's:      {ml}")
    agree = next((i for i, (a, b) in enumerate(zip(port, ml)) if a != b), len(port))
    print(f"the first {agree} tokens agree; card-passes with every input Miner Llama's: {checked['same']}; "
          f"with only the token's embedding and n-gram rows different (after the replies part): "
          f"{checked['token-dependent differ']}; wrong: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
