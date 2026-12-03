#!/usr/bin/env python3
"""The small inputs of a Flash-Next pass for one sequence fed in order (LA54, toward M3; docs/pass_inputs.md), computed
as Miner Llama computes them, and checked byte for byte against every main-model pass a census run uploaded
(launch_log.c with UPLOAD_DIR). The reference for the port's own host code (desk only).

  pass_bookkeeping.py <uploads dir> [card]

Per pass of n tokens at positions s .. s+n-1 (cells = positions: one sequence, written in order; a verify pass's
rejected drafts are simply overwritten by the next pass, which starts at the first rejected position):
- positions (I32, 4n): the n positions for M-RoPE's 3 sections, then n zeros;
- cache rows (I64, n) twice: the rope that writes the K cache and k_set_rows;
- pool ranges (I32, [2, n]): the key pools each token sees, [0, (p+1)//4) (pools of 4 cells, complete with their
  last cell);
- kpool_upd (F32): the pool tables' update (rows that changed, their rep cells and member cells), then k_idxs,
  tail_idxs, new_pool_idxs, new_pool_rep, new_pool_pos (src/llama-memory-hybrid-idx.cpp kpool_dev_build,
  set_input_kpool, set_input_kpool_upd; src/models/qwen4exp.cpp set_input_small).
The passes are found from the positions uploads of the card (card 0 by default); the other inputs are looked up among
that card's uploads between one pass's positions and the next pass's.
"""
import os
import sys

import numpy as np

KPOOL = 4
N_POOL_MAX = 131072 // KPOOL      # the cache's cells / kpool x sequences (the preset's 131,072-token context, 1 sequence)


def pad(x, n):
    return (x + n - 1) // n * n


def kpool_pad(n_pool):
    """The pool tables' rows for n_pool pools: the last padded row is always unused."""
    return max(64, pad(n_pool + 1, 64))


def n_kv_of(n_cells):
    """The cache's n_kv: the used cells padded to 256 (llama_kv_cache, n_pad 256), the pools' sentinel row."""
    return max(256, pad(n_cells, 256))


class Tables:
    """The host's copy of the device pool tables (kpool_dev_state): per row a rep cell and kpool member cells."""

    def __init__(self, cap):
        # nothing on the devices yet: the first pass (the server's warm-up, or the port's first) sends every row
        self.cap = cap
        self.cells, self.idxs = [], []
        self.n_valid = 0

    def update(self, s, n):
        """-> the changed rows, as kpool_dev_build picks them, for a pass at positions s .. s+n-1."""
        n_pool_real = (s + n) // KPOOL
        n_pool = kpool_pad(n_pool_real)
        sentinel = n_kv_of(s + n)
        while len(self.cells) < n_pool:
            self.cells.append(0)
            self.idxs.append([0] * KPOOL)
        changed = []
        for ip in range(n_pool):
            if ip < n_pool_real:
                cell, row = KPOOL * ip + KPOOL - 1, [KPOOL * ip + k for k in range(KPOOL)]
            else:
                cell, row = s, [sentinel] * KPOOL          # a cell of this pass (its first), and the sentinel
            if ip >= self.n_valid or self.cells[ip] != cell or self.idxs[ip] != row:
                self.cells[ip], self.idxs[ip] = cell, row
                changed.append(ip)
        self.n_valid = max(self.n_valid, n_pool)
        return changed


def pass_inputs(tab, s, n):
    """-> {name: bytes} for a pass of n tokens at positions s .. s+n-1, and the tables updated."""
    pos = np.arange(s, s + n, dtype=np.int32)
    out = {
        "positions": np.concatenate([pos, pos, pos, np.zeros(n, np.int32)]).tobytes(),
        "rows": pos.astype(np.int64).tobytes(),
        "ranges": np.stack([np.zeros(n, np.int32), (pos + 1) // KPOOL], axis=1).astype(np.int32).tobytes(),
    }
    sentinel = n_kv_of(s + n)
    n_pool_real = (s + n) // KPOOL
    changed = tab.update(s, n)
    bound = pad(64 + n // KPOOL + 2 * 1 + 8, 64)        # one sequence in the ubatch; kpool_dev_n_dump never binds here
    n_g = bound if len(changed) <= bound else pad(len(changed), 64)
    rows, cells, idxs = [], [], []
    for ip in changed:
        rows.append(ip)
        cells.append(tab.cells[ip])
        idxs += tab.idxs[ip]
    for i in range(len(changed), n_g):
        rows.append(tab.cap + i - len(changed))
        cells.append(0)
        idxs += [0] * KPOOL
    # the small inputs: k_idxs, tail_idxs, new_pool_idxs, new_pool_rep, new_pool_pos
    k_idxs = list(range(s, s + n))
    tail = []
    for p in range(s, s + n):
        n_tail = (p + 1) % KPOOL
        tail += [p - k if k < n_tail else sentinel for k in range(KPOOL - 1)]
    new = [ip for ip in range(n_pool_real) if KPOOL * ip + KPOOL - 1 >= s]
    n_new_g = max(len(new), 1, min(n // KPOOL + 1, kpool_pad(n_pool_real) - 1, N_POOL_MAX))
    nidx, nrep = [], []
    npos = [[0] * n_new_g for _ in range(4)]
    for i, ip in enumerate(new):
        nidx += [KPOOL * ip + k for k in range(KPOOL)]
        nrep.append(KPOOL * ip + KPOOL - 1)
        for sec in range(4):                            # a pooled key is rotated to its first member's M-RoPE
            npos[sec][i] = KPOOL * ip                   # position: a text token's is its position in all 4
    reps = {KPOOL * ip + KPOOL - 1 for ip in range(n_pool_real)}
    c = 0
    for _ in range(len(new), n_new_g):                  # padded entries: the lowest cells that are no pool's rep
        while c in reps:
            c += 1
        nidx += [c] * KPOOL
        nrep.append(c)
        c += 1
    upd = rows + cells + idxs + k_idxs + tail + nidx + nrep + npos[0] + npos[1] + npos[2] + npos[3]
    out["kpool_upd"] = np.array(upd, dtype=np.float32).tobytes()
    return out


def mt19937(seed):
    """std::mt19937 seeded with seed: -> a function giving its 32-bit outputs."""
    st = [seed & 0xFFFFFFFF] + [0] * 623
    for i in range(1, 624):
        st[i] = (1812433253 * (st[i - 1] ^ (st[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = [624]

    def nxt():
        if idx[0] >= 624:
            for i in range(624):
                y = (st[i] & 0x80000000) | (st[(i + 1) % 624] & 0x7FFFFFFF)
                st[i] = st[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            idx[0] = 0
        y = st[idx[0]]
        idx[0] += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF
    return nxt


def sampler_draws(seed, count):
    """The uniform numbers Miner Llama's on-card sampler gets, one per sampled token (census r10: the first, for seed
    42, 0.796543): float(std::uniform_real_distribution<double>(0, 1)(rng)) from one std::mt19937(seed), i.e.
    libstdc++'s generate_canonical<double, 53>, two outputs g1 + g2 * 2^32 over 2^64 (gp10x_uniform in assembly)."""
    nxt = mt19937(seed)
    out = []
    for _ in range(count):
        g1, g2 = nxt(), nxt()
        r = (float(g1) + float(g2) * 4294967296.0) / 18446744073709551616.0
        if r >= 1.0:
            r = float(np.nextafter(1.0, 0.0))
        out.append(np.float32(r))
    return out


def main():
    up_dir = sys.argv[1]
    card = sys.argv[2] if len(sys.argv) > 2 else "0"
    ups = []
    for ln in open(os.path.join(up_dir, "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        if f[2] == card:
            ups.append((int(f[0]), int(f[4]), f[5]))
    data = {}

    def get(i):
        if i not in data:
            data[i] = open(os.path.join(up_dir, ups[i][2]), "rb").read()
        return data[i]

    # the passes: positions uploads of 16n bytes holding s .. s+n-1 three times, then n zeros
    passes = []
    for i, (_, sz, _) in enumerate(ups):
        if sz % 16 or sz < 16:
            continue
        v = np.frombuffer(get(i), dtype=np.int32)
        n = sz // 16
        s = int(v[0])
        ref = np.arange(s, s + n, dtype=np.int32)
        if not v.any():
            continue                                    # all zeros: a 1-token "pass" at 0 is any zero upload
        if all(np.array_equal(v[k * n:(k + 1) * n], ref) for k in range(3)) and not v[3 * n:].any():
            passes.append((i, s, n))
    print(f"card {card}: {len(passes)} passes found by their positions")
    tab = Tables(cap=kpool_pad(N_POOL_MAX))
    n_ok = 0
    for k, (i, s, n) in enumerate(passes):
        lo = passes[k - 1][0] + 1 if k else 0
        hi = passes[k + 1][0] if k + 1 < len(passes) else len(ups)
        exp = pass_inputs(tab, s, n)
        found = {}
        for name, b in exp.items():
            hits = [j for j in range(lo, hi) if ups[j][1] == len(b) and get(j) == b]
            found[name] = len(hits)
        ok = all(found[x] >= 1 for x in found) and found["rows"] >= 2
        n_ok += ok
        if not ok or k < 3 or k == len(passes) - 1:
            sizes = {x: len(b) for x, b in exp.items()}
            print(f"  pass {k}: positions {s} to {s + n - 1} ({n} tokens): " +
                  ", ".join(f"{x} {sizes[x]} B x{found[x]}" for x in exp) + ("" if ok else "  <-- MISMATCH"))
            if not ok and found["kpool_upd"] == 0:
                cand = [j for j in range(lo, hi) if ups[j][1] == len(exp["kpool_upd"])]
                for j in cand[:1]:
                    got = np.frombuffer(get(j), dtype=np.float32)
                    want = np.frombuffer(exp["kpool_upd"], dtype=np.float32)
                    d = np.nonzero(got != want)[0]
                    print(f"    kpool_upd upload {ups[j][0]}: {len(d)} of {len(want)} floats differ, first at "
                          f"{d[:12].tolist()}: got {got[d[:12]].tolist()} want {want[d[:12]].tolist()}")
                if not cand:
                    print(f"    no upload of {len(exp['kpool_upd'])} B in the window; sizes there: "
                          f"{sorted({ups[j][1] for j in range(lo, hi)})}")
    print(f"{n_ok} of {len(passes)} passes: every input byte for byte")


if __name__ == "__main__":
    main()
