#!/usr/bin/env python3
"""gp10x_inputs.asm against the desk reference (p106/tools/pass_inputs.py, pass_bookkeeping.py), whose bytes are
Miner Llama's uploads in census r9 and r10.

  inputs_test.py <harness> [<rows file> <prompt rows count>]

- Q3_K and IQ4_NL rows: 3,000 random blocks of each (random bytes, every half d finite and normal or subnormal),
  and, given a rows file from fetch_rows.py, its real rows (the first <count> rows are token_embd's Q3_K rows of
  1,100 bytes, the rest per_layer_token_embd's IQ4_NL rows of 90 bytes).
- A pass's small inputs over pass sequences: census r9's (the warm-up, prompt passes of 42, 16 and 4 tokens, verify
  passes with rejected drafts), census r10's (the warm-up, 16 4-token prompt passes, 23 1-token passes), and 200
  random sequences (passes of 1 to 64 tokens, each starting from 1 to n positions after the last start: rejected
  drafts overwritten; up to 1,500 positions, so the sentinel grows past 256 and the tables past 64 rows).
Exit 1 on any difference.
"""
import os
import random
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import pass_bookkeeping as pb  # noqa: E402
import pass_inputs as pi  # noqa: E402


def rand_half(rng):
    while True:
        h = rng.getrandbits(16)
        if (h >> 10) & 31 != 31:
            return h


def main():
    harness = sys.argv[1]
    rng = random.Random(20261203)
    recs, want = [], []
    # rows
    q3 = [bytes(rng.getrandbits(8) for _ in range(108)) + struct.pack("<H", rand_half(rng)) for _ in range(3000)]
    iq = [struct.pack("<H", rand_half(rng)) + bytes(rng.getrandbits(8) for _ in range(16)) for _ in range(3000)]
    if len(sys.argv) > 3:
        raw = open(sys.argv[2], "rb").read()
        n_emb = int(sys.argv[3])
        q3 += [raw[i:i + 110] for i in range(0, n_emb * 1100, 110)]
        iq += [raw[i:i + 18] for i in range(n_emb * 1100, len(raw), 18)]
    for i in range(0, len(q3), 10):
        blk = b"".join(q3[i:i + 10])
        recs.append(struct.pack("<II", 1, len(blk) // 110) + blk)
        want.append(pi.q3k_row(blk).tobytes())
    for i in range(0, len(iq), 5):
        blk = b"".join(iq[i:i + 5])
        recs.append(struct.pack("<II", 2, len(blk) // 18) + blk)
        want.append(pi.iq4nl_row(blk).tobytes())
    n_rows = len(recs)
    # pass sequences
    seqs = [
        [(0, 2), (0, 42), (42, 16), (58, 4), (62, 4), (64, 4), (66, 4), (70, 4), (74, 4), (76, 4), (77, 4), (81, 4)],
        [(0, 2)] + [(4 * p, 4) for p in range(16)] + [(64 + i, 1) for i in range(23)],
    ]
    for _ in range(200):
        seq, s, n = [], 0, rng.randint(1, 64)
        seq.append((0, n))
        while s + n < 1500:
            s = s + rng.randint(1, n)
            n = rng.choice([1, 2, 4, 4, 4, 16, rng.randint(1, 64)])
            seq.append((s, n))
        seqs.append(seq)
    n_pass = 0
    for seq in seqs:
        recs.append(struct.pack("<I", 4))
        tab = pb.Tables(cap=pb.kpool_pad(pb.N_POOL_MAX))
        for s, n in seq:
            recs.append(struct.pack("<III", 3, s, n))
            g = pb.pass_inputs(tab, s, n)
            k = g["kpool_upd"]
            want.append(g["positions"] + g["rows"] + g["ranges"] + struct.pack("<I", len(k) // 4) + k)
            n_pass += 1
    got = subprocess.run([harness], input=b"".join(recs), capture_output=True, check=True).stdout
    exp = b"".join(want)
    if got == exp:
        print(f"inputs_test: PASS ({len(q3)} Q3_K and {len(iq)} IQ4_NL blocks, {n_pass} passes in {len(seqs)} "
              f"sequences: {len(exp)} bytes identical to the reference)")
        return 0
    i = next((i for i in range(min(len(got), len(exp))) if got[i] != exp[i]), min(len(got), len(exp)))
    o, r = 0, 0
    while r < len(want) and o + len(want[r]) <= i:
        o += len(want[r])
        r += 1
    what = "rows" if r < n_rows else "a pass"
    print(f"inputs_test: FAIL: first difference at byte {i} (record {r}, {what}, byte {i - o} of it; lengths "
          f"{len(got)}, {len(exp)})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
