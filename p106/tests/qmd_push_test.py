#!/usr/bin/env python3
"""Compare gp10x_launch.asm (via qmd_push_harness) with qmd_push_oracle.c (NVIDIA's headers + Mesa's recipe).

  qmd_push_test.py <harness binary> <oracle binary>

Random launch parameters (grids, blocks, shared memory, registers, barriers, local memory, constant buffer and
release addresses across the 40-bit range, QMD versions 0 and 2.1) plus edge values; random init, launch, semaphore and
GPFIFO records. Exit 1 on any difference.
"""
import random
import struct
import subprocess
import sys


def records(rng):
    out = []
    edge = [0, 1, 0xffff, 0x10000, 0xffffffff]
    for k in range(4000):
        r = [rng.choice(edge) if rng.random() < 0.1 else rng.getrandbits(32) for _ in range(12)]
        prog, gx, gy, gz, bx, by, bz, smem, regs, bars, local, ver = r
        if k % 2:
            gy, gz, bx, by, bz = rng.randint(1, 65535), rng.randint(1, 65535), rng.randint(1, 1024), rng.randint(1, 64), 1
            smem, regs, bars, local = rng.randint(0, 49152), rng.randint(16, 255), rng.randint(0, 16), rng.randint(0, 4096)
            ver = rng.choice([0, 0x21])
        cb0 = rng.getrandbits(40) & ~0xff
        rel = 0 if k % 5 == 0 else rng.getrandbits(40) & ~3
        out.append(struct.pack("<I12IQIIQII", 1, prog, gx, gy, gz, bx, by, bz, smem, regs, bars, local, ver,
                               cb0, rng.randint(0, 65536), 0, rel, rng.getrandbits(32), 0))
    for k in range(2000):                       # QMDs with more constant buffers bound (banks 0-7, 1 to 4 of them)
        lp = struct.pack("<12IQIIQII", rng.getrandbits(32), *[rng.randint(1, 65535) for _ in range(3)],
                         rng.randint(1, 1024), 1, 1, rng.randint(0, 49152), rng.randint(16, 255), rng.randint(0, 16),
                         rng.randint(0, 4096), 0x21, rng.getrandbits(40) & ~0xff, rng.randint(0, 65536), 0,
                         0 if k % 3 else rng.getrandbits(40) & ~3, rng.getrandbits(32), 0)
        binds = [struct.pack("<IIQ", rng.randint(0, 7), rng.choice([rng.randint(0, 65536), 0, 0xfffff]),
                             rng.getrandbits(40) & ~0xff) for _ in range(rng.randint(1, 4))]
        out.append(struct.pack("<I", 8) + lp + struct.pack("<I", len(binds)) + b"".join(binds))
    for _ in range(500):
        out.append(struct.pack("<IQQQ", 2, rng.getrandbits(40), rng.getrandbits(40), rng.getrandbits(36)))
        out.append(struct.pack("<IQ", 3, rng.getrandbits(40) & ~0xff))
        out.append(struct.pack("<IQI", 4, rng.getrandbits(40) & ~3, rng.getrandbits(32)))
        out.append(struct.pack("<IQI", 5, rng.getrandbits(40) & ~3, rng.getrandbits(32)))
        out.append(struct.pack("<IQI", 6, rng.getrandbits(40) & ~3, rng.randint(1, (1 << 21) - 1)))
        out.append(struct.pack("<IQQI", 9, rng.getrandbits(49), rng.getrandbits(49), rng.getrandbits(32)))
    return b"".join(out)


def main():
    harness, oracle = sys.argv[1], sys.argv[2]
    data = records(random.Random(20261202))
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    if a == b:
        print(f"qmd_push_test: PASS ({len(a)} bytes identical: 4,000 QMDs, 2,000 QMDs with extra constant buffers, "
              f"500 each of init, launch, release, acquire, GPFIFO and copy records)")
        return 0
    i = next(i for i in range(min(len(a), len(b))) if a[i] != b[i]) if len(a) == len(b) else min(len(a), len(b))
    print(f"qmd_push_test: FAIL: lengths {len(a)} and {len(b)}, first difference at byte {i}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
