#!/usr/bin/env python3
"""Compare the loader's FP32/FP16 row packers between two builds (for example AVX2+F16C against SSE2).

  pack_rows_test.py <reference binary> <binary under test> [more binaries under test ...]

Rows: random normal, random wide-range, all zero, one huge value, subnormal-sized values, values that make the FP16
scale overflow or underflow, and exact ties of the scale rounding. Prints one line per binary and exits 1 on any
difference.
"""
import struct
import subprocess
import sys

import numpy as np


def rows(width, K, rng):
    out = []
    out.append(rng.normal(0, 1, K))
    out.append(rng.normal(0, 1, K) * 10.0 ** rng.integers(-8, 5, K))
    out.append(np.zeros(K))
    r = rng.normal(0, 1e-3, K); r[7] = 3.0e4; out.append(r)
    out.append(rng.normal(0, 1, K) * 1e-6)               # scales in FP16 subnormal range
    out.append(rng.normal(0, 1, K) * 1e-9)               # scales that round to zero
    out.append(rng.normal(0, 1, K) * 6.0e4)              # scales near the FP16 maximum
    t = np.zeros(K); t[::32] = 127.0 * np.float32(np.float16(0.5) + np.float16(2 ** -11) / 2); out.append(t)   # ties
    for _ in range(24):
        out.append(rng.standard_cauchy(K))
    a = np.array(out)
    if width == 2:
        a = np.clip(a, -65504, 65504).astype(np.float16)
    else:
        a = a.astype(np.float32)
    return a


def run(binary, width, K, a):
    data = struct.pack("<III", width, K, a.shape[0]) + a.tobytes()
    return subprocess.run([binary], input=data, capture_output=True, check=True).stdout


def main():
    ref, tests = sys.argv[1], sys.argv[2:]
    rng = np.random.default_rng(20261202)
    bad = 0
    for width in (4, 2):
        for K in (32, 256, 1024):
            a = rows(width, K, rng)
            want = run(ref, width, K, a)
            for t in tests:
                got = run(t, width, K, a)
                same = got == want
                bad += not same
                print(f"width {width} K {K} rows {a.shape[0]}: {t}: {'identical' if same else 'DIFFERENT'} "
                      f"({len(got)} bytes)")
    print("pack_rows_test: " + ("PASS" if not bad else "FAIL"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
