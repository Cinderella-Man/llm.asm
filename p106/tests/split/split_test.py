#!/usr/bin/env python3
"""gp10x_layer_split against llama.cpp's own split code (split_oracle.cpp) and against Miner Llama's logs.

  split_test.py <harness> <oracle>

Records: the v5 preset's split and the other split seen in the rig logs; then 20,000 random cases (1 to 16 cards,
0 to 200 layers, n_gpu_layers from 0 past the layer count, split values that are integers, fractions, zeros, all
zero, or spread over many orders of magnitude). Exit 1 on any difference.
"""
import random
import struct
import subprocess
import sys

# Miner Llama v5 on nine P106 cards (rig logs, load_tensors "layer N assigned to device CUDAk"): 48 trunk layers plus
# the output layer, -ngl 99
LOGS = [([6, 6, 6, 6, 5, 6, 5, 6, 3], 48, 99, [6, 6, 6, 6, 5, 6, 5, 6, 3]),   # -ts of the v5 preset
        ([6, 5, 5, 6, 5, 5, 6, 5, 6], 48, 99, [6, 5, 5, 6, 5, 5, 6, 5, 6])]   # an earlier run's -ts


def rec(ts, n_layer, ngl):
    return struct.pack("<III", len(ts), n_layer, ngl) + struct.pack(f"<{len(ts)}f", *ts)


def main():
    harness, oracle = sys.argv[1:3]
    rng = random.Random(20261203)
    cases = [(ts, nl, ngl) for ts, nl, ngl, _ in LOGS]
    for _ in range(20000):
        n = rng.randint(1, 16)
        kind = rng.random()
        if kind < 0.3:
            ts = [float(rng.randint(0, 10)) for _ in range(n)]
        elif kind < 0.55:
            ts = [rng.random() * 10 for _ in range(n)]
        elif kind < 0.65:
            ts = [0.0] * n
        elif kind < 0.8:
            ts = [10 ** rng.uniform(-6, 6) for _ in range(n)]
        else:
            ts = [round(rng.random(), 2) for _ in range(n)]
        nl = rng.randint(0, 200)
        ngl = rng.choice([rng.randint(0, nl + 5), 99, 999, nl, nl + 1, 0])
        cases.append((ts, nl, ngl))
    data = b"".join(rec(*c) for c in cases)
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    ok = a == b
    # the logs: cards' layer counts (layers 0-47 and the output layer)
    off, logs_ok = 0, True
    for ts, nl, ngl, want in LOGS:
        got = struct.unpack_from(f"<{nl + 1}i", a, off)
        off += 4 * (nl + 1)
        counts = [got.count(k) for k in range(len(ts))]
        print(f"-ts {','.join(map(str, ts))}: layers per card {counts} (the rig log: {want}), output layer on card {got[-1]}")
        logs_ok &= counts == want
    if ok and logs_ok:
        print(f"split_test: PASS ({len(cases)} cases, {len(a)} bytes identical to llama.cpp's split code; both rig logs matched)")
        return 0
    if not ok:
        i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        print(f"split_test: FAIL: first difference at byte {i} (lengths {len(a)}, {len(b)})")
    else:
        print("split_test: FAIL: a rig log's layer counts differ")
    return 1


if __name__ == "__main__":
    sys.exit(main())
