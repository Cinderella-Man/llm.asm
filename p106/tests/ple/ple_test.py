#!/usr/bin/env python3
"""gp10x_ple_rows against Miner Llama's token_rows (ple_oracle.cpp).

  ple_test.py <harness> <oracle>

200,000 records: Flash-Next's shape (n-gram 3, 8 heads an n-gram, EOS 248044, head sizes near 20,000,000 at offsets
20,000,003 apart, as the GGUF's keys begin) with random 64-bit multipliers, and random shapes (n-gram 2 to 8, 1 to 8
heads an n-gram, any 32-bit sizes and offsets); tokens across the vocabulary with EOS and missing predecessors (-1) at
every position. Exit 1 on any difference.
"""
import random
import struct
import subprocess
import sys


def record(rng, flash):
    if flash:
        ng, per, eos = 3, 8, 248044
        vocab = [20000003 + rng.randint(0, 100) for _ in range(16)]
        offs = [20000003 * i + rng.randint(0, 50) for i in range(16)]
    else:
        ng, per = rng.randint(2, 8), rng.randint(1, 8)
        eos = rng.randint(0, 300000)
        nh = (ng - 1) * per
        vocab = [rng.choice([rng.randint(1, 2 ** 32 - 1), rng.randint(1, 1000), 2 ** 32 - 5]) for _ in range(nh)]
        offs = [rng.getrandbits(32) for _ in range(nh)]
    mult = [rng.getrandbits(64) for _ in range(8)]
    nh = (ng - 1) * per
    vocab += [1] * (64 - len(vocab))
    offs += [0] * (64 - len(offs))
    hp = struct.pack("<IIII", ng, per, eos, 0) + struct.pack("<8Q", *mult) + struct.pack("<64I", *offs) + struct.pack("<64I", *vocab)
    pick = lambda: rng.choice([rng.randint(0, 248319), eos, -1, rng.randint(0, 248319), rng.randint(0, 2 ** 31 - 1)])
    toks = [pick() for _ in range(ng)]
    return hp + struct.pack(f"<{ng}i", *toks)


def main():
    harness, oracle = sys.argv[1:3]
    rng = random.Random(20261203)
    data = b"".join(record(rng, k % 2 == 0) for k in range(200000))
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    if a == b:
        print(f"ple_test: PASS (200,000 tokens, {len(a) // 4} rows identical to Miner Llama's token_rows)")
        return 0
    i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    print(f"ple_test: FAIL: first difference at row {i // 4} (lengths {len(a)}, {len(b)})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
