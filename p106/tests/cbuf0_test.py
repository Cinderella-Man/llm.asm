#!/usr/bin/env python3
"""Check gp10x_fill_cbuf0 against the offsets NVIDIA's compiler reads on sm_61.

  cbuf0_test.py <qmd_push_harness binary> <cbuf0_probe.ptx>

Compiles the probe kernels with ptxas -arch=sm_61, reads from nvdisasm which c[0x0][offset] each special value comes
from (block and grid sizes, the shared and local windows, dynamic shared memory, the stack pointer), then fills the
reserved area for random launches through the harness (record 7) and checks every probed offset holds the value it
should. Exit 1 on any difference.
"""
import random
import re
import struct
import subprocess
import sys
import tempfile


def probe(ptx):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ptxas", "-arch=sm_61", ptx, "-o", f"{d}/p.cubin"], check=True)
        text = subprocess.run(["nvdisasm", "-c", f"{d}/p.cubin"], capture_output=True, text=True, check=True).stdout
    offs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*\.text\.probe_(\w+):", line)
        if m:
            cur = m[1]
            continue
        for o in re.findall(r"c\[0x0\]\s*\[(0x[0-9a-f]+)\]", line):
            o = int(o, 16)
            if cur and o < 0x140 and o != 0x20:
                offs.setdefault(cur, []).append(o)
        if cur and "MOV R1, c[0x0][0x20]" in line:
            offs.setdefault("stack", [0x20])
    return offs


def main():
    harness, ptx = sys.argv[1], sys.argv[2]
    offs = probe(ptx)
    want = {"ntid_x": ["bx"], "ntid_y": ["by"], "ntid_z": ["bz"], "nctaid_x": ["gx"], "nctaid_y": ["gy"],
            "nctaid_z": ["gz"], "cvta_shared": ["swin", "swin_hi"], "cvta_local": ["lwin", "lwin_hi"],
            "dynamic_smem_size": ["dsmem"], "stack": ["sp"]}
    rng = random.Random(1202)
    recs, params = [], []
    for _ in range(2000):
        gx, gy, gz = rng.getrandbits(31) + 1, rng.randint(1, 65535), rng.randint(1, 65535)
        bx, by, bz = rng.randint(1, 1024), rng.randint(1, 1024), rng.randint(1, 64)
        local = rng.getrandbits(24)
        recs.append(struct.pack("<I12IQIIQII", 7, 0, gx, gy, gz, bx, by, bz, 0, 0, 0, local, 0, 0, 0, 0, 0, 0, 0))
        params.append(dict(gx=gx, gy=gy, gz=gz, bx=bx, by=by, bz=bz, swin=0xfe000000, swin_hi=0, lwin=0xff000000,
                           lwin_hi=0, dsmem=0, sp=local & 0xfffff0))
    out = subprocess.run([harness], input=b"".join(recs), capture_output=True, check=True).stdout
    bad = 0
    for k, p in enumerate(params):
        cb = out[k * 0x140:(k + 1) * 0x140]
        for name, keys in want.items():
            for o, key in zip(offs[name], keys):
                got = struct.unpack_from("<I", cb, o)[0]
                if got != p[key]:
                    bad += 1
                    if bad < 5:
                        print(f"record {k}: {name} at c[0x0][0x{o:x}] = 0x{got:x}, want 0x{p[key]:x}")
    print("probed offsets: " + ", ".join(f"{n} {'/'.join(hex(o) for o in offs[n])}" for n in want))
    print(f"cbuf0_test: {'PASS' if not bad else 'FAIL'} (2,000 launches, {sum(len(v) for v in want.values())} "
          f"values each)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
