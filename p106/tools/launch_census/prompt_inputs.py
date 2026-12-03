#!/usr/bin/env python3
"""The inputs of gp10x_prompt_test (LA58): for each 4-token pass of a prompt and each card, the host's uploads as the
port's own input code makes them (pass_inputs.py: embeddings and n-gram rows; pass_bookkeeping.py: positions, cache
rows, pool ranges, the pool tables' update), each checked byte for byte against what Miner Llama uploaded in the census
run, written as files, with the include that tells the test where each goes and what the end state is.

  prompt_inputs.py <run> <shard 1 head> <shard 3 head> <rows file> <inputs dir> <include> [<seed>: 42]
                   [--reply <reply ids json>]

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

With --reply (LA58, the reply; gen_reply_test.py): the census also has windows 4 and 5 on the reply's first and third
1-token pass, and <reply ids json> ({"tokens": [...]}) holds Miner Llama's reply, its token ids (the first is the
prompt's last pass's draw); the rows file then holds the rows of the prompt and of the reply's tokens but its last
(pass_inputs.py --plan on both). The reply's inputs cannot be files: the test makes them at run time from the tokens
it draws. So for windows 4 and 5 the include gives each upload's place and its kind (the embedding, the n-gram rows,
the positions, the cache rows, the pool ranges, the pool tables' update, the sampler's draw, or bytes the same in
every reply pass), each kind checked byte for byte in all the reply's passes against what the port's input code makes
for Miner Llama's tokens; and the constants the test's input code needs: the rows' places in the shards, the n-gram
parameters, the warm-up's passes, the prompt's tokens and Miner Llama's reply.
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


# the reply's input kinds (gen_reply_test.py's codes); 7: bytes the same in every reply pass
KINDS = ["embeddings", "n-gram rows", "positions", "rows", "ranges", "kpool_upd", "sampler's draw"]
K_CONST = 7


def main():
    args = sys.argv[1:]
    reply = None
    if "--reply" in args:
        i = args.index("--reply")
        reply = [t["id"] if isinstance(t, dict) else t for t in json.load(open(args[i + 1]))["tokens"]]
        del args[i:i + 2]
    run, head1, head3, rows_file, in_dir, inc = args[:6]
    seed = int(args[6]) if len(args) > 6 else 42          # the request's sampling seed (run_census.sh SEED)
    snap = os.path.join(run, "snap")
    tokens = [t["id"] if isinstance(t, dict) else t for t in json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"]]
    n_prompt = len(tokens)
    if n_prompt % 4:
        raise SystemExit(f"{n_prompt} prompt tokens: not a multiple of 4")
    n_pass = n_prompt // 4
    n_reply = len(reply) - 1 if reply else 0              # the reply's 1-token passes: every reply token but the last
    seq = tokens + (reply[:n_reply] if reply else [])     # the tokens fed, the prompt's and the reply's
    # the port's own inputs: embeddings and n-gram rows per token
    kv, tens, data1 = pi.meta(head1)
    _, tens3, data3 = pi.meta(head3)
    emb_dims = tens["token_embd.weight"][1]
    ple_dims = tens3["per_layer_token_embd.weight"][1]
    emb_row, ple_row = emb_dims[0] // 256 * 110, ple_dims[0] // 32 * 18
    raw = open(rows_file, "rb").read()
    o = 0
    emb = []
    for _ in seq:
        emb.append(pi.q3k_row(raw[o:o + emb_row]))
        o += emb_row
    ple = []
    for rs in pi.ngram_rows(seq, kv):
        parts = []
        for _ in rs:
            parts.append(pi.iq4nl_row(raw[o:o + ple_row]))
            o += ple_row
        ple.append(np.concatenate(parts))
    if o != len(raw):
        raise SystemExit(f"the rows file has {len(raw)} bytes, the tokens fed need {o}")
    emb, ple = np.stack(emb), np.stack(ple)

    # the census: uploads and launches per card, in time
    ups = {}
    for ln in open(os.path.join(run, "uploads", "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        ups.setdefault(int(f[2]), []).append((int(f[1]), int(f[3], 16), int(f[4]), f[5]))
    times, line_t, recvs = {}, [0], {}
    for ln in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = ln.split("\t", 2)
        times.setdefault(int(f[1]), []).append(int(f[0]))
        line_t.append(int(f[0]))                          # the time of each launch log line (from 1)
        if reply and "k_hop_mb_recv" in f[2]:             # the hop's receive: its slot (hop_mb_args, at 40) and bytes
            g = f[2].rstrip("\n").split("\t")
            raw = bytes.fromhex(g[6]) if len(g) > 6 else b""
            if len(raw) >= 56:
                recvs.setdefault(int(f[1]), []).append((int(f[0]), struct.unpack("<Q", raw[40:48])[0],
                                                         struct.unpack("<Q", raw[48:56])[0]))
    for k in times:
        times[k].sort()

    def read_up(u):
        return open(os.path.join(run, "uploads", u[3]), "rb").read()

    # the snapshot's buffers per card (window 1, as layer_list.py orders them) and window 2's after dumps
    regs, other, wline = {}, {}, {}
    for ln in open(os.path.join(snap, "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        what, addr, n, dev = f[0], int(f[2], 16), int(f[3]), int(f[6])
        wins = ("before2", "before3") + (("before4", "before5") if reply else ())
        if what == "before" or what in wins:
            wline.setdefault((dev, int(what[6:]) - 1 if what != "before" else 0), int(f[1]))
        if what == "before":
            regs.setdefault(dev, []).append((addr, n))
        elif what in wins:
            other.setdefault((dev, what), []).append((addr, n))
    for k in regs:
        regs[k].sort()
        for w in wins:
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
    # the reply's 1-token passes: the token drawn before fed at the next position (the tables go on from the prompt's)
    gen_r = {}
    if reply:
        want = [(n_prompt + j, 1) for j in range(n_reply)]
        if order[first + n_pass:first + n_pass + n_reply] != want:
            raise SystemExit(f"the reply's passes are not 1-token passes in order: {order[first + n_pass:][:n_reply + 1]}")
        draws = pb.sampler_draws(seed, n_reply + 1)       # the first is the prompt's last pass's
        for j in range(n_reply):
            s = n_prompt + j
            g = pb.pass_inputs(tab, s, 1)
            g["embeddings"] = emb[s:s + 1].tobytes()
            g["n-gram rows"] = ple[s:s + 1].tobytes()
            g["sampler's draw"] = draws[j + 1].tobytes()
            gen_r[j] = g

    os.makedirs(in_dir, exist_ok=True)
    rel_in = os.path.relpath(in_dir, snap)
    L = ["; the prompt test's inputs and end table: GENERATED by p106/tools/launch_census/prompt_inputs.py, do not edit",
         f"%define N_PASS {n_pass}", "section .rodata", "align 8"]
    if reply:
        typ1, typ3 = tens["token_embd.weight"][0], tens3["per_layer_token_embd.weight"][0]
        if (typ1, typ3) != (11, 20):
            raise SystemExit(f"token_embd type {typ1}, per_layer_token_embd type {typ3}: not Q3_K and IQ4_NL")
        mult = kv["qwen4exp.ple.layer_multipliers"]
        offs = kv["qwen4exp.ple.head_offsets"]
        voc = kv["qwen4exp.ple.head_vocab_sizes"]
        if len(mult) > 8 or len(offs) > 64 or len(voc) > 64:
            raise SystemExit("the n-gram parameters do not fit gp10x_ple_rows' record")
        warm = order[:first]
        L += ["; the reply (gen_reply_test.py): the input code's constants",
              f"%define N_REPLY {n_reply}", f"%define N_PROMPT {n_prompt}", f"%define RP_SEED {seed}",
              f"%define EMB_OFF {data1 + tens['token_embd.weight'][2]}           ; token_embd's data in shard 1",
              f"%define EMB_ROW {emb_row}", f"%define EMB_BLOCKS {emb_row // 110}",
              f"%define PLE_OFF {data3 + tens3['per_layer_token_embd.weight'][2]}           ; per_layer_token_embd's in shard 3",
              f"%define PLE_ROW {ple_row}", f"%define PLE_BLOCKS {ple_row // 18}",
              f"%define PLE_NGRAM_N {kv['qwen4exp.ple.ngram_size']}",
              f"%define PLE_NROWS {(kv['qwen4exp.ple.ngram_size'] - 1) * kv['qwen4exp.ple.heads_per_ngram']}",
              f"%define N_WARM {len(warm)}",
              "warm_passes:                            ; the server's warm-up passes: first position, tokens",
              "    dd " + (", ".join(f"{a}, {b}" for a, b in warm) or "0, 0"),
              "seq_prompt:                             ; the prompt's tokens",
              "    dd " + ", ".join(str(t) for t in tokens),
              "ml_reply:                               ; Miner Llama's reply (census), its token ids",
              "    dd " + ", ".join(str(t) for t in reply),
              "align 8",
              "ple_rec:                                ; gp10x_ple_rows' record (the GGUF's qwen4exp.ple.* keys)",
              f"    dd {kv['qwen4exp.ple.ngram_size']}, {kv['qwen4exp.ple.heads_per_ngram']}, "
              f"{kv['qwen4exp.ple.eos_token_id']}, 0",
              "    dq " + ", ".join(str(x) for x in list(mult) + [0] * (8 - len(mult))),
              "    dd " + ", ".join(str(x) for x in list(offs) + [0] * (64 - len(offs))),
              "    dd " + ", ".join(str(x) for x in list(voc) + [0] * (64 - len(voc))),
              "align 8"]
    report = {}
    shifted = {}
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
        pr = {}                                           # the reply's passes: 0 the first 1-token pass
        for grp in groups if reply else []:
            for u in grp:
                if u[2] == 16:
                    pp = positions_of(read_up(u))
                    if pp and pp[1] == 1 and n_prompt <= pp[0] < n_prompt + n_reply and pp[0] - n_prompt not in pr:
                        pr[pp[0] - n_prompt] = grp
        if reply and sorted(pr) != list(range(n_reply)):
            raise SystemExit(f"card {k}: upload groups for reply passes {sorted(pr)}, not 0 to {n_reply - 1}")
        # LA76: the server's rotating input copies and hop slots. Miner Llama uploads a prompt pass's inputs into one
        # of four copies in turn and receives its hop into one of four slots; the test runs a pass with its list's
        # (the first's, the second's or the last's), so per pass and card the ranges of the list's copies and slot
        # and how far this pass's lie from them (reg_addr in gp10x_reply_test moves every address in a range).
        # The reply's passes do not rotate (census r15).
        if reply:
            def region_of(a):
                j = bisect.bisect_right(starts, a) - 1
                return j if j >= 0 and a < regs[k][j][0] + regs[k][j][1] else None
            rv = sorted(recvs.get(k, []))
            i0 = sum(1 for r in rv if r[0] < line_t[wline[(k, 0)]]) - 1    # the first pass's receive: window 1's
            for p in range(n_pass):
                q = 0 if p == 0 else (1 if p < n_pass - 1 else n_pass - 1)
                ents = []
                for uq, up in zip(pg[q], pg[p]):
                    j = region_of(uq[1])
                    if uq[2] != up[2] or j is None or region_of(up[1]) != j:
                        raise SystemExit(f"card {k}: pass {p}'s upload at {up[1]:#x} is not a copy of pass {q}'s")
                    if up[1] != uq[1]:
                        lo = uq[1] - regs[k][j][0]
                        ents.append((j, lo, lo + uq[2], up[1] - uq[1]))
                if rv and i0 >= 0 and len(rv) >= i0 + n_pass:
                    (_, aq, nq), (_, ap, _) = rv[i0 + q], rv[i0 + p]
                    j = region_of(aq)
                    if j is None or region_of(ap) != j:
                        raise SystemExit(f"card {k}: pass {p}'s hop slot {ap:#x} is not in the list's slot's buffer")
                    if ap != aq:
                        lo = aq - regs[k][j][0]
                        ents.append((j, lo, lo + nq, ap - aq))
                L.append(f"sh_p{p}_c{k}:                            ; LA76: count, then region, from, to, shift")
                L.append(f"    dq {len(ents)}" + "".join(f", {a}, {b}, {c}, {d}" for a, b, c, d in ents))
                shifted[(p, k)] = len(ents)
        for w, p_w in ((3, 0), (4, 2)) if reply else ():
            t = line_t[wline[(k, w)]]
            if not max(u[0] for u in pr[p_w]) < t < min(u[0] for u in pr[p_w + 1]):
                raise SystemExit(f"card {k}: window {w + 1} starts at launch log line {wline[(k, w)]}, "
                                 f"not in reply pass {p_w + 1}")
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
        # the reply's records: each upload's place and kind (the list of window 4 runs the reply's first pass, window
        # 5's the others), every kind checked in all the reply's passes
        for w, px, p_w in ((3, "r", 0), (4, "s", 2)) if reply else ():
            ents = [(u[1], u[2]) for u in pr[p_w]]
            sym = f"{px}{k}"
            L.append(f"{sym}_pin:                                  ; region, delta, bytes")
            for dst, n in ents:
                j = bisect.bisect_right(starts, dst) - 1
                if j < 0 or dst + n > regs[k][j][0] + regs[k][j][1]:
                    raise SystemExit(f"card {k}: an upload to {dst:#x} ({n} B) outside the snapshot's buffers")
                L.append(f"    dq {j}, {dst - regs[k][j][0]}, {n}")
            L.append(f"%define {sym.upper()}_NIN {len(ents)}")
            kinds = []
            for e in range(len(ents)):
                vals = []
                for j in range(n_reply):
                    if [u[2] for u in pr[j]] != [n for _, n in ents]:
                        raise SystemExit(f"card {k}: reply pass {j + 1}'s uploads are not reply pass {p_w + 1}'s sizes")
                    vals.append(read_up(pr[j][e]))
                if all(v == vals[0] for v in vals):
                    kind = K_CONST
                else:
                    ks = [x for x in KINDS if gen_r[0].get(x) == vals[0]]
                    if not ks:
                        raise SystemExit(f"card {k}: reply input {e} ({ents[e][1]} B) is none the port makes")
                    bad = [j + 1 for j in range(n_reply) if gen_r[j][ks[0]] != vals[j]]
                    if bad:
                        raise SystemExit(f"card {k}: reply input {e} ({ks[0]}) differs from Miner Llama's in reply "
                                         f"passes {bad}")
                    kind = KINDS.index(ks[0])
                kinds.append((kind, vals[0]))
                report.setdefault((k, f"reply, {KINDS[kind] if kind < K_CONST else f'constant, {ents[e][1]} B'}"),
                                  set()).update(range(n_reply))
            L.append(f"{sym}_pinnames:                             ; per input: its kind, its bytes if constant")
            for e, (kind, b) in enumerate(kinds):
                L.append(f"    dq {kind}, {sym}_k{e}" if kind == K_CONST else f"    dq {kind}, 0")
            for e, (kind, b) in enumerate(kinds):
                if kind == K_CONST:
                    L.append(f"{sym}_k{e}: db " + ", ".join(str(x) for x in b))
            L.append("align 8")
    if reply:
        L.append("align 8")
        L.append("shift_tabs:                             ; LA76: per prompt pass and card, its ranges (sh_p<p>_c<k>)")
        for p in range(n_pass):
            L.append("    dq " + ", ".join(f"sh_p{p}_c{k}" for k in sorted(regs)))
    with open(inc, "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")
    print(f"{n_prompt} prompt tokens, {n_pass} passes of 4" + (f"; {n_reply} reply passes of 1" if reply else ""))
    if reply:
        print(f"LA76: {sum(shifted.values())} copy and slot ranges moved in the prompt's passes; per card in pass 2: "
              + ", ".join(str(shifted.get((2, k), 0)) for k in sorted(regs)))
    for (k, kind), ps in sorted(report.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        ok = "the port's bytes = Miner Llama's" if not kind.startswith("from the census") else "NOT made by the port"
        if kind.startswith("reply, constant"):
            ok = "the same bytes in every reply pass"
        print(f"  card {k}: {kind}: {len(ps)} passes ({ok})")


if __name__ == "__main__":
    main()
