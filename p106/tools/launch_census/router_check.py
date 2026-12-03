#!/usr/bin/env python3
"""The router without cuBLAS (QUEUES LA56): the layer replay's router checks (router_<line>.bin: Miner Llama's own
mul_mat_vec_f with the router's 512 rows, gp10x_layer_test) against the logits cuBLAS wrote in the census run
(peek_<line>_<address>.bin, launch_log.c's SNAP_PEEK before each top-k). Per check and token: the largest
difference, relative to the token's largest logit; whether the 10 largest logits (the experts the top-k picks, in
order) are the same; and the smallest gap between the 10th and 11th logit, which bounds what a difference could change.

  router_check.py <snapshot folder> [--experts 512] [--tokens 4] [--used 10]
"""
import glob
import os
import struct
import sys


def main():
    d = sys.argv[1]
    a = sys.argv[2:]
    ne = int(a[a.index("--experts") + 1]) if "--experts" in a else 512
    nt = int(a[a.index("--tokens") + 1]) if "--tokens" in a else 4
    nu = int(a[a.index("--used") + 1]) if "--used" in a else 10
    same_all, worst = True, 0.0
    for rf in sorted(glob.glob(os.path.join(d, "router_*.bin"))):
        line = os.path.basename(rf)[7:-4]
        pf = glob.glob(os.path.join(d, f"peek_{line}_*.bin"))
        if len(pf) != 1:
            print(f"line {line}: {len(pf)} peeks")
            same_all = False
            continue
        r = struct.unpack(f"<{ne * nt}f", open(rf, "rb").read()[: ne * nt * 4])
        p = struct.unpack(f"<{ne * nt}f", open(pf[0], "rb").read()[: ne * nt * 4])
        out = []
        for t in range(nt):
            rt, pt = r[t * ne:(t + 1) * ne], p[t * ne:(t + 1) * ne]
            scale = max(abs(x) for x in pt)
            diff = max(abs(x - y) for x, y in zip(rt, pt)) / scale
            worst = max(worst, diff)
            top_r = sorted(range(ne), key=lambda i: -rt[i])[:nu]
            order = sorted(range(ne), key=lambda i: -pt[i])
            top_p = order[:nu]
            gap = (pt[order[nu - 1]] - pt[order[nu]]) / scale
            same = top_r == top_p
            same_all &= same
            bits = sum(1 for x, y in zip(rt, pt) if x != y)
            out.append(f"token {t}: {bits} of {ne} logits differ, the largest by {diff:.3g} of the largest logit; "
                       f"top {nu} {'the same' if same else 'DIFFERENT'} (10th-11th gap {gap:.3g})")
        print(f"line {line}:")
        for o in out:
            print("   ", o)
    print(f"largest difference {worst:.3g} of a token's largest logit; the experts picked "
          + ("the same everywhere" if same_all else "DIFFER somewhere"))
    sys.exit(0 if same_all else 1)


if __name__ == "__main__":
    main()
