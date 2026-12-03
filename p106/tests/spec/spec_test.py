#!/usr/bin/env python3
"""gp10x_spec.asm against Miner Llama's own functions (spec_oracle.cpp): random draft and verify records, both answers
compared field by field. Prints what the cases covered; exit 1 at the first difference.

  spec_test.py <harness> <oracle> [cases] [seed]
"""
import random
import struct
import subprocess
import sys

NV = 248320
EOG = [248044, 248046]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def probs(n, rng, peaked=False):
    w = [rng.random() ** (6 if peaked else 1) + 1e-6 for _ in range(n)]
    s = sum(w)
    return [f32(x / s) for x in w]


def logits(n, rng):
    mode = rng.choice(["random", "random", "ties", "halves", "equal", "wide", "neg_inf"])
    if mode == "random":
        v = [rng.uniform(-20, 20) for _ in range(n)]
    elif mode == "ties":
        pool = [rng.uniform(-5, 5) for _ in range(rng.randint(1, 4))]
        v = [rng.choice(pool) for _ in range(n)]
    elif mode == "halves":
        v = [round(rng.uniform(-6, 6) * 2) / 2 for _ in range(n)]
    elif mode == "equal":
        v = [rng.uniform(-3, 3)] * n
    elif mode == "wide":
        v = [rng.uniform(-120, 120) for _ in range(n)]
    else:
        v = [rng.uniform(-10, 10) if rng.random() < 0.7 else float("-inf") for _ in range(n)]
    return [f32(x) for x in v], mode


def draft_case(rng, stats):
    n = rng.choice([0, 1, 2, 3, 4, 7, 10, 10, 10, 10, 11, 16, 20, 33, 64, 128, 129, 200])
    k = rng.choice([10] * 6 + [1, 0, -1, 3, 20, 64, 128, 500])
    if n > 128 and k > 128:
        k = 128
    temp = f32(rng.choice([1.0] * 5 + [0.6, 0.7, 1.3, 2.0, 0.05, 0.0, -0.5]))
    ids = rng.sample(range(NV), n)
    lg, mode = logits(n, rng)
    stats[mode] = stats.get(mode, 0) + 1
    rec = struct.pack("<IIifII", 1, n, k, temp, rng.getrandbits(32), rng.choice([0, 0, 1, 623, 624, 625, 2000]))
    for i, l in zip(ids, lg):
        rec += struct.pack("<if", i, l)
    return rec


def verify_case(rng, stats):
    n = rng.choice([0, 1, 2, 3, 3, 3, 4, 6])
    stop = rng.choice([1, 1, 1, 0])
    rows, qs, draft = [], [], []
    for r in range(n + 1):
        nc = rng.choice([20] * 4 + [1, 2, 5, 13, 19])
        ids = rng.sample(range(NV), nc)
        p = probs(nc, rng, peaked=rng.random() < 0.5)
        idt = rng.choices(ids, weights=p)[0]
        mask = None
        if rng.random() < 0.15:
            mask = [1] * nc if rng.random() < 0.1 else [1 if rng.random() < 0.3 else 0 for _ in range(nc)]
            stats["masked rows"] = stats.get("masked rows", 0) + 1
        screen = 1 if rng.random() < 0.05 else 0
        rows.append((ids, p, idt, mask, screen))
    for j in range(n):
        ids_t = rows[j][0]
        nq = rng.choice([10] * 4 + [1, 3, 9])
        qids = []
        for _ in range(nq):
            pool = [t for t in ids_t if t not in qids] if rng.random() < 0.6 else []
            qids.append(rng.choice(pool) if pool else rng.randrange(NV))
        qids = list(dict.fromkeys(qids))
        qp = probs(len(qids), rng, peaked=rng.random() < 0.5)
        u = rng.random()
        if u < 0.8:
            t = rng.choices(qids, weights=qp)[0]
        elif u < 0.9:
            others = [x for x in ids_t if x not in qids]
            t = rng.choice(others) if others else rng.randrange(NV)
            stats["drafted token outside q"] = stats.get("drafted token outside q", 0) + 1
        else:
            t = rng.choice(EOG)
            if t not in qids:
                qids[-1] = t
            stats["drafted end of generation"] = stats.get("drafted end of generation", 0) + 1
        if rng.random() < 0.3 and t in ids_t:            # the target likes it: p >= q more often
            ids, p, idt, mask, screen = rows[j]
            p = list(p)
            p[ids.index(t)] = f32(min(1.0, p[ids.index(t)] + 0.5))
            rows[j] = (ids, p, idt, mask, screen)
        qs.append((qids, qp))
        draft.append(t)
    rec = struct.pack("<IIIIII", 2, n, stop, rng.getrandbits(32), rng.choice([0, 0, 1, 624, 1000]), len(EOG))
    rec += struct.pack(f"<{len(EOG)}i", *EOG)
    rec += struct.pack(f"<{n}i", *draft)
    for ids, p, idt, mask, screen in rows:
        rec += struct.pack("<IiII", len(ids), idt, 1 if mask else 0, screen)
        for i, pp in zip(ids, p):
            rec += struct.pack("<iff", i, f32(rng.uniform(-10, 10)), pp)
        if mask:
            b = bytes(mask)
            rec += b + b"\0" * ((-len(b)) % 4)
    for qids, qp in qs:
        rec += struct.pack("<I", len(qids))
        for i, pp in zip(qids, qp):
            rec += struct.pack("<iff", i, f32(rng.uniform(-10, 10)), pp)
    return rec, n


def main():
    harness, oracle = sys.argv[1], sys.argv[2]
    cases = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 20261203)
    stats = {}
    recs, kinds = [], []
    for c in range(cases):
        if c % 2 == 0:
            recs.append(draft_case(rng, stats))
            kinds.append((1, 0))
        else:
            r, n = verify_case(rng, stats)
            recs.append(r)
            kinds.append((2, n))
    data = b"".join(recs)
    a = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
    b = subprocess.run([oracle], input=data, capture_output=True, check=True).stdout
    ia = ib = 0
    nd = nv = draws = draw_cases = rejected = stopped = full = 0
    for c, (kind, n) in enumerate(kinds):
        if kind == 1:
            ka = struct.unpack_from("<iI", a, ia)[1]
            kb = struct.unpack_from("<iI", b, ib)[1]
            la, lb = 8 + 12 * ka + 4, 8 + 12 * kb + 4
            nd += 1
        else:
            ka = struct.unpack_from("<I", a, ia)[0]
            kb = struct.unpack_from("<I", b, ib)[0]
            la, lb = 4 + 4 * ka + 8, 4 + 4 * kb + 8
            if a[ia: ia + la] == b[ib: ib + lb]:
                d = struct.unpack_from("<I", a, ia + 4 + 4 * ka)[0]
                draws += d
                draw_cases += d > 0
                full += ka == n + 1
                rejected += ka < n + 1
            nv += 1
        if a[ia: ia + la] != b[ib: ib + lb]:
            print(f"case {c} (type {kind}): port {a[ia: ia + la].hex()} vs Miner Llama {b[ib: ib + lb].hex()}")
            sys.exit(1)
        ia += la
        ib += lb
    if ia != len(a) or ib != len(b):
        print(f"trailing output: port {len(a) - ia} bytes, Miner Llama {len(b) - ib}")
        sys.exit(1)
    print(f"{nd} draft samples and {nv} verify steps identical ({len(data)} bytes in, {len(a)} out)")
    print("  draft logits: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items()) if k in
                                       ("random", "ties", "halves", "equal", "wide", "neg_inf")))
    print(f"  verify: {draws} uniform draws in {draw_cases} steps; {full} steps accepted every drafted token, "
          f"{rejected} ended early (a rejection or a stop); " +
          ", ".join(f"{k} {v}" for k, v in sorted(stats.items()) if k not in
                    ("random", "ties", "halves", "equal", "wide", "neg_inf")))


if __name__ == "__main__":
    main()
