#!/usr/bin/env python3
"""The input kinds of every launch-list template (LA87, with LA85 and LA80): for each kind of list the chat program
runs (the prompt's first, middle and last 4-token pass, its last pass of 3 or 2 tokens, any 1-token pass) and each
card, which of the port's input kinds makes each input the template's pass uploads, so gp10x_chat makes every pass's
inputs itself for any prompt and position.

Each input of a pass goes to one of the server's input slots (p106/lists/copies.tsv: per card the slots in its upload
order, each with four copies side by side), the same slot in every kind of pass. The slots' kinds come from the lists
census r15 checked byte for byte (chat_inputs.inc for the prompt's three lists, prompt_inputs.py --reply's for the
reply's two): the embeddings, the n-gram rows, positions, cache rows, pool ranges, the pool tables' update, the
sampler's draw, or constant bytes (the recurrent state slot's two zero words; on card 8 the sampler's integer). The
constants' bytes depend on the pass's shape, so they come from the censuses: every pass of the kind within the lists'
reach on that card must upload the same bytes there. And every other input of every such pass is checked against what
the port's input code makes for it (pass_bookkeeping.py: positions, cache rows, pool ranges, the pool tables' update
carried from the server's warm-up; the sampler's draws from seed 42, one per sampling pass), the embeddings and
n-gram rows by their size (10,240 bytes a token each; their bytes need the shards).

  lists_kinds.py <work> <gp10x_lists_tpl.inc> <copies.tsv> <prompt_inputs.inc> <chat_inputs.inc> <out .inc>
                 [runs: r15w1 la58r/r15 r18a r18b r18c r19]

<work>: the censuses as list_rules.py takes them (the first gives the buffers' numbering, census r15's window-1 copy;
la58r/r15 is census r15 whole, with its uploads; a run without uploads/index.tsv is left out of the checks),
kernel_named.tsv and kernel_structs.tsv. Writes the include (lk_kinds: kind * 9 + card -> the
template's kinds, as gp10x_chat's records hold them: per input dq kind, then 0 or a pointer to its constant bytes).
"""
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import chat_inputs as ci  # noqa: E402
import list_rules as lr  # noqa: E402
import pass_bookkeeping as pb  # noqa: E402

KINDS = ci.KINDS + ["constant"]
K_CONST = 7
TPL = ["W0", "W1", "F", "M", "L4", "L3", "L2", "D"]
R15 = {"c": "F", "m": "M", "l": "L4", "r": "D", "s": "D"}
NCARD = 9
SEED = 42
ROW_BYTES = 10240                                   # an embedding's and a token's n-gram rows' bytes (float32)


def slots(copies):
    out = collections.defaultdict(list)             # card -> [(region, base, stride)]
    for ln in open(copies, encoding="utf-8"):
        f = ln.split()
        if f and f[0] != "card":
            out[int(f[0])].append((int(f[1]), int(f[2]), int(f[3])))
    return out


def slot_of(sl, card, region, delta):
    hit = [(i, (delta - b) // st) for i, (r, b, st) in enumerate(sl[card])
           if r == region and delta >= b and (delta - b) % st == 0 and (delta - b) // st < 4]
    if len(hit) != 1:
        raise SystemExit(f"card {card}: input at region {region} +{delta} is in {len(hit)} slots")
    return hit[0]


def pins(labels, sym, nin):
    v = ci.dq(labels[f"{sym}_pin"])
    return [(int(v[3 * e]), int(v[3 * e + 1]), int(v[3 * e + 2])) for e in range(nin)]


def const_bytes(labels, sym):
    out = []
    for ln in labels[sym]:
        if ln.startswith("db "):
            out += [int(x) for x in ln[3:].split(",")]
    return bytes(out)


def reread(runs):
    """list_rules.py's runs keep only their lists once read (LA95): their allocation log and buffer tables read again,
    numbered as the first run's, for the uploads' places."""
    for i, r in enumerate(runs):
        r.read_allocs()
        r.number_regions(None if i == 0 else runs[0].order)
    return runs


def pass_windows(run_dir):
    """card -> [(the previous pass's last launch, this pass's last launch but Miner Llama's keep-alive)]: each card's
    passes as list_rules.py cuts the launch log (a card's launches between the other cards'), the window its uploads
    for that pass fall in."""
    out, prev, cur, cur_card = collections.defaultdict(list), {}, [], None

    def close(c, rows):
        last = [r for r in rows if lr.KEEPALIVE not in r[3]]
        out[c].append((prev.get(c, -1), int(last[-1][0]) if last else int(rows[-1][0])))
        prev[c] = int(rows[-1][0])

    with open(os.path.join(run_dir, "launches.tsv"), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t", 4)
            if len(f) < 4:
                continue
            c = int(f[1])
            if c != cur_card:
                if cur:
                    close(cur_card, cur)
                cur, cur_card = [], c
            cur.append(f)
    if cur:
        close(cur_card, cur)
    return out


def pass_uploads(run, win, c, k, idx):
    """-> [((region, delta, bytes), upload file or None)]: card c's uploads for pass k, in order (list_rules.py's
    input places, with the census's files)."""
    t_prev, t_last = win[c][k]
    ups = []
    lo, hi = lr.bisect.bisect_right(run.op_t, t_prev), lr.bisect.bisect_left(run.op_t, t_last)
    for f in run.ops[lo:hi]:
        if f[2] == "cudaMemcpyAsync" and f[7] == "1":
            d = run.where(int(f[3], 16), int(f[0]), c)
            if d is not None and 0 <= d[0] < lr.FOREIGN:
                ups.append(((d[0], d[1], int(f[4])), idx.get((int(f[0]), int(f[3], 16)))))
    return ups


def main():
    a = sys.argv[1:]
    work, tpl, copies, pinc, cinc, out = a[:6]
    names = a[6:] or ["r15w1", "la58r/r15", "r18a", "r18b", "r18c", "r19"]
    sl = slots(copies)
    pdefs, plab = ci.parse_inc(pinc)
    _, clab = ci.parse_inc(cinc)
    _, tlab = ci.parse_inc(tpl)
    # the slots' kinds, and the r15 constants per template kind, from census r15's checked records
    skind, r15c = {}, {}
    for k in range(NCARD):
        for px, tk in R15.items():
            sym = f"{px}{k}"
            nin = int(pdefs[f"{sym.upper()}_NIN"])
            kl = ci.dq(clab[f"{sym}_kinds"]) if px in "cml" else ci.dq(plab[f"{sym}_pinnames"])
            lab = clab if px in "cml" else plab
            for e, (r, d, nb) in enumerate(pins(plab, sym, nin)):
                s, _ = slot_of(sl, k, r, d)
                kind = int(kl[2 * e])
                if skind.setdefault((k, s), kind) != kind:
                    raise SystemExit(f"card {k} slot {s}: kind {kind} in {sym}, {skind[(k, s)]} before")
                if kind == K_CONST:
                    b = const_bytes(lab, kl[2 * e + 1])
                    if r15c.setdefault((tk, k, s), b) != b:
                        raise SystemExit(f"card {k} slot {s}: {sym}'s constant differs from the other {tk} record's")
    # the templates' inputs, slot by slot
    tins = {}
    for ti in range(2, len(TPL)):
        for k in range(NCARD):
            rec = ci.dq(tlab[f"lt_{TPL[ti]}_c{k}_rec"])
            nin = int(rec[17])                  # CR_NIN (+136)
            tins[(ti, k)] = [(e, *slot_of(sl, k, r, d), nb) for e, (r, d, nb) in
                             enumerate(pins(tlab, f"lt_{TPL[ti]}_c{k}", nin))]
            for e, s, cp, nb in tins[(ti, k)]:
                if (k, s) not in skind:
                    raise SystemExit(f"{TPL[ti]} card {k}: input {e} in slot {s}, whose kind census r15 does not give")
    # the censuses: every pass within the lists' reach, each input against its kind
    named, structs = os.path.join(work, "kernel_named.tsv"), os.path.join(work, "kernel_structs.tsv")
    lay = lr.Layouts(named, structs)
    runs = reread(lr.load_runs(work, lay, names))
    seen = collections.defaultdict(dict)            # (kind, card, slot) -> {bytes: count}
    npass = collections.Counter()
    checked = collections.Counter()
    bad = []
    draws = pb.sampler_draws(SEED, 8192)
    for run in runs:
        idx = {}
        ip = os.path.join(run.dir, "uploads", "index.tsv")
        if not os.path.exists(ip):
            print(f"{run.name}: no uploads kept, left out")
            continue
        for ln in open(ip, encoding="utf-8"):
            f = ln.rstrip("\n").split("\t")
            idx[(int(f[1]), int(f[3], 16))] = os.path.join(run.dir, "uploads", f[5])
        win = pass_windows(run.dir)
        tab = pb.Tables(cap=pb.kpool_pad(pb.N_POOL_MAX))
        nsample = 0
        for kk, (n, s, what) in enumerate(run.info):
            if what == "warm":
                tab.update(s, n)
                continue
            g = pb.pass_inputs(tab, s, n)
            samples = what == "reply" or s + n == run.n_prompt
            if samples:
                g["sampler's draw"] = draws[nsample].tobytes()
                nsample += 1
            tk = lr.kind_of(n, what, s)
            if tk not in TPL or s + n >= 2048:
                continue
            ti = TPL.index(tk)
            npass[(run.name, tk)] += 1
            for c in range(NCARD):
                files = pass_uploads(run, win, c, kk, idx)
                tin = tins[(ti, c)]
                if len(files) != len(tin):
                    bad.append(f"{run.name} pass {kk} ({tk}) card {c}: {len(files)} uploads, the template {len(tin)}")
                    continue
                for (e, s_, cp, nb), ((r, d, b), fn) in zip(tin, files):
                    if slot_of(sl, c, r, d)[0] != s_ or b != nb:
                        bad.append(f"{run.name} pass {kk} ({tk}) card {c} input {e}: slot or size not the template's")
                        continue
                    kind = skind[(c, s_)]
                    if fn is None:
                        bad.append(f"{run.name} pass {kk} card {c} input {e}: no upload file")
                        continue
                    v = open(fn, "rb").read()
                    if kind == K_CONST:
                        seen[(tk, c, s_)][v] = seen[(tk, c, s_)].get(v, 0) + 1
                    elif kind in (0, 1):
                        if len(v) != ROW_BYTES * n:
                            bad.append(f"{run.name} pass {kk} card {c} input {e}: {len(v)} bytes, not {n} rows")
                    elif g.get(KINDS[kind]) != v:
                        bad.append(f"{run.name} pass {kk} ({tk}, {n} at {s}) card {c} input {e}: not the port's "
                                   f"{KINDS[kind]}")
                    checked[KINDS[kind]] += 1
    # the constants: one value per kind, card and slot; F, M, L4 and D's as census r15's checked records
    const = {}
    for (tk, c, s_), vals in sorted(seen.items()):
        if len(vals) != 1:
            bad.append(f"{tk} card {c} slot {s_}: {len(vals)} different constants over its passes")
            continue
        v = next(iter(vals))
        if (tk, c, s_) in r15c and r15c[(tk, c, s_)] != v:
            bad.append(f"{tk} card {c} slot {s_}: the censuses' constant is not census r15's checked one")
        const[(tk, c, s_)] = v
    for (ti, k), tin in tins.items():
        for e, s_, cp, nb in tin:
            if skind[(k, s_)] == K_CONST and (TPL[ti], k, s_) not in const:
                bad.append(f"{TPL[ti]} card {k} input {e}: a constant no census pass shows")
    for (run, tk), n in sorted(npass.items()):
        print(f"  {run}: {n} passes of kind {tk}")
    print("inputs checked: " + ", ".join(f"{k} {v}" for k, v in sorted(checked.items())))
    if bad:
        print("\n".join(bad[:40]))
        raise SystemExit(f"{len(bad)} problems")
    L = ["; gp10x_chat's input kinds per launch-list template: GENERATED by p106/tools/launch_census/lists_kinds.py, "
         "do not edit", "section .rodata", "align 8",
         "lk_kinds:                               ; kind * 9 + card (lt_recs's order) -> the template's input kinds",
         "    dq " + ", ".join(["0"] * (2 * NCARD))]
    for ti in range(2, len(TPL)):
        L.append("    dq " + ", ".join(f"lk_{TPL[ti]}_c{k}" for k in range(NCARD)))
    consts = collections.Counter()
    for ti in range(2, len(TPL)):
        for k in range(NCARD):
            sym = f"lk_{TPL[ti]}_c{k}"
            L.append(f"{sym}:                             ; per input: its kind, its bytes if constant")
            tail = []
            for e, s_, cp, nb in tins[(ti, k)]:
                kind = skind[(k, s_)]
                if kind == K_CONST:
                    v = const[(TPL[ti], k, s_)]
                    L.append(f"    dq {kind}, {sym}_q{e}")
                    tail.append(f"{sym}_q{e}: db " + ", ".join(str(x) for x in v))
                    consts[(TPL[ti], int.from_bytes(v[:4], "little"), len(v))] += 1
                else:
                    L.append(f"    dq {kind}, 0")
            L += tail + ["align 8"]
    with open(out, "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")
    print(f"{len(tins)} templates (6 kinds x 9 cards): every input has a kind; constants: " +
          ", ".join(f"{tk} {v} ({nb} B) x{n}" for (tk, v, nb), n in sorted(consts.items())))


if __name__ == "__main__":
    main()
