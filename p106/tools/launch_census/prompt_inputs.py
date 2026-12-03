#!/usr/bin/env python3
"""The inputs of gp10x_prompt_test (LA58): for each 4-token pass of a prompt and each card, the host's uploads as the
port's own input code makes them (pass_inputs.py: embeddings and n-gram rows; pass_bookkeeping.py: positions, cache
rows, pool ranges, the pool tables' update), each checked byte for byte against what Miner Llama uploaded in the census
run, written as files, with the include that tells the test where each goes and what the end state is.

  prompt_inputs.py <run> <shard 1 head> <shard 3 head> <rows file> <inputs dir> <include> [<seed>: 42]

<run>: a census run with every upload (UPLOAD_DIR=<run>/uploads), the prompt's token ids (prompt_tokens.json) and a
three-window snapshot in <run>/snap (launch_log.c: windows 1, 2 and 3 the prompt's first, second and last pass), made
with -ub 4, no draft and no context checkpoints, so every prompt pass is a 4-token pass. <rows file>: the prompt's embedding and n-gram rows (fetch_rows.py
on pass_inputs.py's plan). The files go to <inputs dir>; the include names them relative to <run>/snap (the test's
snapshot folder).

Per card, the uploads between two of its launches form one pass's inputs. The test runs the first pass with window 1's
list, the middle passes with window 2's, the last with window 3's (gen_prompt_test.py), so each list's inputs go where
its own pass's went (the server rotates its input copies from pass to pass): the e-th upload of a pass goes to the
address of the e-th upload of the list's pass, inside a buffer of the snapshot. An upload no input code of the port
makes yet is copied from the census and reported.
"""
import bisect
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pass_bookkeeping as pb  # noqa: E402
import pass_inputs as pi  # noqa: E402


def main():
    run, head1, head3, rows_file, in_dir, inc = sys.argv[1:7]
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else 42  # the request's sampling seed (run_census.sh SEED)
    snap = os.path.join(run, "snap")
    tokens = [t["id"] if isinstance(t, dict) else t for t in json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"]]
    n_prompt = len(tokens)
    if n_prompt % 4:
        raise SystemExit(f"{n_prompt} prompt tokens: not a multiple of 4")
    n_pass = n_prompt // 4
    # the port's own inputs: embeddings and n-gram rows per token
    kv, tens, _ = pi.meta(head1)
    _, tens3, _ = pi.meta(head3)
    emb_dims = tens["token_embd.weight"][1]
    ple_dims = tens3["per_layer_token_embd.weight"][1]
    emb_row, ple_row = emb_dims[0] // 256 * 110, ple_dims[0] // 32 * 18
    raw = open(rows_file, "rb").read()
    o = 0
    emb = []
    for _ in tokens:
        emb.append(pi.q3k_row(raw[o:o + emb_row]))
        o += emb_row
    ple = []
    for rs in pi.ngram_rows(tokens, kv):
        parts = []
        for _ in rs:
            parts.append(pi.iq4nl_row(raw[o:o + ple_row]))
            o += ple_row
        ple.append(np.concatenate(parts))
    if o != len(raw):
        raise SystemExit(f"the rows file has {len(raw)} bytes, the prompt needs {o}")
    emb, ple = np.stack(emb), np.stack(ple)

    # the census: uploads and launches per card, in time
    ups = {}
    for ln in open(os.path.join(run, "uploads", "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        ups.setdefault(int(f[2]), []).append((int(f[1]), int(f[3], 16), int(f[4]), f[5]))
    times, line_t = {}, [0]
    for ln in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = ln.split("\t", 2)
        times.setdefault(int(f[1]), []).append(int(f[0]))
        line_t.append(int(f[0]))                          # the time of each launch log line (from 1)
    for k in times:
        times[k].sort()

    def read_up(u):
        return open(os.path.join(run, "uploads", u[3]), "rb").read()

    # the snapshot's buffers per card (window 1, as layer_list.py orders them) and window 2's after dumps
    regs, other, wline = {}, {}, {}
    for ln in open(os.path.join(snap, "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        what, addr, n, dev = f[0], int(f[2], 16), int(f[3]), int(f[6])
        if what in ("before", "before2", "before3"):
            wline.setdefault((dev, "123".index(what[-1]) if what != "before" else 0), int(f[1]))
        if what == "before":
            regs.setdefault(dev, []).append((addr, n))
        elif what in ("before2", "before3"):
            other.setdefault((dev, what), []).append((addr, n))
    for k in regs:
        regs[k].sort()
        for w in ("before2", "before3"):
            if sorted(other.get((k, w), [])) != regs[k]:
                raise SystemExit(f"card {k}: window {w[-1]} dumps other buffers than window 1")

    # the bookkeeping, emulated from the server's warm-up (the passes before the prompt) on
    tab = pb.Tables(cap=pb.kpool_pad(pb.N_POOL_MAX))
    gen = {}

    def positions_of(b):
        if len(b) % 16 or not b:
            return None
        v = np.frombuffer(b, dtype=np.int32)
        n = len(b) // 16
        s = int(v[0])
        ref = np.arange(s, s + n, dtype=np.int32)
        if v.any() and all(np.array_equal(v[j * n:(j + 1) * n], ref) for j in range(3)) and not v[3 * n:].any():
            return s, n
        return None

    # the passes in order, from card 0's positions uploads (the warm-up's first)
    order = []
    for u in ups[0]:
        p = positions_of(read_up(u)) if u[2] % 16 == 0 and u[2] <= 4096 else None
        if p:
            order.append(p)
    first = order.index((0, 4))
    for s, n in order[:first]:
        tab.update(s, n)                                  # the warm-up's update, as the devices hold it
    for p in range(n_pass):
        g = pb.pass_inputs(tab, 4 * p, 4)
        g["embeddings"] = emb[4 * p:4 * p + 4].tobytes()
        g["n-gram rows"] = ple[4 * p:4 * p + 4].tobytes()
        g["state slot"] = b"\0" * 4
        if p == n_pass - 1:                               # the last pass: card 8 samples its last row
            g["the sampler's integer (3)"] = struct.pack("<i", 3)     # its role not yet read from the source
            g["sampler's draw"] = pb.sampler_draws(seed, 1)[0].tobytes()
        gen[p] = g
    if order[first:first + n_pass] != [(4 * p, 4) for p in range(n_pass)]:
        raise SystemExit(f"the prompt's passes are not 4-token passes in order: {order[first:first + n_pass + 1]}")

    os.makedirs(in_dir, exist_ok=True)
    rel_in = os.path.relpath(in_dir, snap)
    L = ["; the prompt test's inputs and end table: GENERATED by p106/tools/launch_census/prompt_inputs.py, do not edit",
         f"%define N_PASS {n_pass}", "section .rodata", "align 8"]
    report = {}
    for k in sorted(regs):
        starts = [a for a, _ in regs[k]]
        # the card's upload groups: no launch of the card between two uploads of a group
        groups, cur, last_li = [], [], None
        for u in sorted(ups.get(k, [])):
            li = bisect.bisect_left(times.get(k, []), u[0])
            if cur and li != last_li:
                groups.append(cur)
                cur = []
            cur.append(u)
            last_li = li
        if cur:
            groups.append(cur)
        pg = {}
        for grp in groups:
            for u in grp:
                if u[2] % 16 == 0 and u[2] <= 4096:
                    pp = positions_of(read_up(u))
                    if pp and pp[1] == 4 and pp[0] % 4 == 0 and pp[0] < n_prompt and pp[0] // 4 not in pg:
                        pg[pp[0] // 4] = grp
        if sorted(pg) != list(range(n_pass)):
            raise SystemExit(f"card {k}: upload groups for passes {sorted(pg)}, not 0 to {n_pass - 1}")
        # each window inside its own pass: after that pass's uploads on the card, before the next pass's
        for w, p_w in enumerate((0, 1, n_pass - 1)):
            t = line_t[wline[(k, w)]]
            t_lo = max(u[0] for u in pg[p_w])
            t_hi = min(u[0] for u in pg[p_w + 1]) if p_w + 1 < n_pass else float("inf")
            if not t_lo < t < t_hi:
                raise SystemExit(f"card {k}: window {w + 1} starts at launch log line {wline[(k, w)]}, not in pass {p_w}")
        for w, px in enumerate(("c", "m", "l")):
            p_w = (0, 1, n_pass - 1)[w]
            uses = [0] if w == 0 else (list(range(1, n_pass - 1)) if w == 1 else [n_pass - 1])
            ents = [(u[1], u[2]) for u in pg[p_w]]
            sym = f"{px}{k}"
            L.append(f"{sym}_pin:                                  ; region, delta, bytes")
            for dst, n in ents:
                j = bisect.bisect_right(starts, dst) - 1
                if j < 0 or dst + n > regs[k][j][0] + regs[k][j][1]:
                    raise SystemExit(f"card {k}: an upload to {dst:#x} ({n} B) outside the snapshot's buffers")
                L.append(f"    dq {j}, {dst - regs[k][j][0]}, {n}")
            L.append(f"%define {sym.upper()}_NIN {len(ents)}")
            names = []
            for p in range(n_pass):
                if p not in uses:
                    names += [""] * len(ents)
                    continue
                if [u[2] for u in pg[p]] != [n for _, n in ents]:
                    raise SystemExit(f"card {k}: pass {p}'s uploads are not pass {p_w}'s sizes in order")
                for e, u in enumerate(pg[p]):
                    want = read_up(u)
                    kind = next((x for x, b in gen[p].items() if b == want), None)
                    report.setdefault((k, kind if kind else f"from the census, {u[2]} B"), set()).add(p)
                    fn = f"pin_p{p:02d}_c{k}_{e}.bin"
                    with open(os.path.join(in_dir, fn), "wb") as fo:
                        fo.write(gen[p][kind] if kind else want)
                    names.append(os.path.join(rel_in, fn))
            L.append(f"{sym}_pinnames:")
            L += [f"    dq {sym}_pinname{i}" for i in range(len(names))]
            L += [f'{sym}_pinname{i}: db "{nm}", 0' for i, nm in enumerate(names)]
            L.append("align 8")
    with open(inc, "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")
    print(f"{n_prompt} prompt tokens, {n_pass} passes of 4")
    for (k, kind), ps in sorted(report.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        ok = "the port's bytes = Miner Llama's" if not kind.startswith("from the census") else "NOT made by the port"
        print(f"  card {k}: {kind}: {len(ps)} passes ({ok})")


if __name__ == "__main__":
    main()
