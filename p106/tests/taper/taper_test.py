#!/usr/bin/env python3
"""gp10x_taper_plan against Miner Llama's llama_ubatch_taper_plan (taper_oracle.cpp, its code as it is).

  taper_test.py <harness> <oracle>

60,000 calls: the v5 preset's rules (short=600:64, min 9) with -ub 512 over 1 to 20,000 tokens and every head/tail
combination; the 'on' rules (head=256:64, tail=512:128, short=600:64); random rules (each rule on or off, sizes 1 to
1,024, min 1 to 300, cuts=0 or 1) with random n_ubatch (1 to 4,096) and up to 12 cuts (inside, at the edges, repeated,
beyond the call). Exit 1 on any difference.
"""
import random
import struct
import subprocess
import sys


def rec(rules, n, nub, ht, cuts):
    return struct.pack("<8I", *rules) + struct.pack("<4I", n, nub, ht, len(cuts)) + struct.pack(f"<{len(cuts)}I", *cuts)


def main():
    harness, oracle = sys.argv[1:3]
    rng = random.Random(20261203)
    recs = []
    v5 = [0, 0, 0, 0, 600, 64, 9, 0]
    on = [256, 64, 512, 128, 600, 64, 9, 0]
    for k in range(60000):
        kind = k % 3
        if kind == 0:
            rules, nub = v5, 512
        elif kind == 1:
            rules, nub = on[:], rng.choice([512, 256, 1024])
            rules[7] = rng.randint(0, 1)
        else:
            def rule():
                return (0, 0) if rng.random() < 0.3 else (rng.randint(1, 3000), rng.randint(1, 1024))
            (hn, hs), (tn, ts), (sn, ss) = rule(), rule(), rule()
            rules = [hn, hs, tn, ts, sn, ss, rng.choice([9, 1, 2, rng.randint(1, 300)]), rng.randint(0, 1)]
            nub = rng.choice([512, 64, 1, 4096, rng.randint(1, 4096)])
        n = rng.choice([rng.randint(0, 20000), rng.randint(1, 1200), rng.randint(1, 70)])
        cuts = [rng.choice([rng.randint(0, n + 5), 0, n, rng.randint(1, max(1, n - 1))]) for _ in range(rng.randint(0, 12))]
        recs.append(rec(rules, n, nub, rng.randint(0, 3), cuts))
    data = b"".join(recs)
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    if a == b:
        plans = 0
        off = 0
        for _ in recs:
            n = struct.unpack_from("<I", a, off)[0]
            plans += n > 0
            off += 4 + 4 * n
        print(f"taper_test: PASS (60,000 calls, {len(a) // 4} words identical to Miner Llama's plan; {plans} planned, "
              f"{60000 - plans} left to the plain split)")
        return 0
    i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    print(f"taper_test: FAIL: first difference at word {i // 4} (lengths {len(a)}, {len(b)})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
