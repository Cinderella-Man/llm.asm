#!/usr/bin/env python3
"""gp10x_rng.asm against libstdc++ and Miner Llama's position-keyed draws (rng_oracle.cpp).

  rng_test.py <harness> <oracle>

20,000 records: seeds across the 32-bit range (0, 1, 5489, 0xFFFFFFFE, random), positions across int32 (0, 1, -1,
131,071, random); per record 8 raw mt19937 outputs, 1 to 2,000 sequential uniform draws (several twists of the
624-word state), the position seed and the position-keyed draw. Exit 1 on any difference.
"""
import random
import struct
import subprocess
import sys


def main():
    harness, oracle = sys.argv[1:3]
    rng = random.Random(20261203)
    recs = []
    for k in range(20000):
        seed = rng.choice([0, 1, 5489, 0xFFFFFFFE, rng.getrandbits(32), rng.getrandbits(32)])
        pos = rng.choice([0, 1, -1, 131071, rng.randint(-2 ** 31, 2 ** 31 - 1), rng.randint(0, 262143)])
        count = 2000 if k < 20 else rng.randint(1, 40)
        recs.append(struct.pack("<IIi", seed, count, pos))
    data = b"".join(recs)
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    if a == b:
        print(f"rng_test: PASS (20,000 records, {len(a) // 4} values identical to libstdc++ and Miner Llama's code)")
        return 0
    i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    print(f"rng_test: FAIL: first difference at value {i // 4} (lengths {len(a)}, {len(b)})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
