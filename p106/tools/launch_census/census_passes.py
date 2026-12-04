#!/usr/bin/env python3
"""Where a census's launch lists change (LA84): the launch log (launch_log.c with LAUNCH_PARAMS=1) cut into passes
per card, and per pass the facts the port's launch lists for any position (LA85) are built from.

A card's pass is a run of its launches with no other card's launch between them (the host launches each card's share
of a pass in one go, card 0 to card 8), so the k-th run of each card is the k-th pass. Per pass:
- the tokens (the grid's z of card 0's first op_repeat launch: 10,4,n) and the first position (card 0's positions
  upload before the pass: n positions for each of M-RoPE's three sections, then n zeros; uploads/index.tsv);
- per card: the launch count, a signature of the list without the parameter blocks (each launch's kernel, grid,
  block and dynamic shared memory) and one with them, and the list's shape: a letter per distinct list on that card;
- against the card's previous pass of the same shape: the launches whose parameter block differs and the fields
  that differ (from the cubin tables: kernel_named.tsv for the parameters, kernel_structs.tsv for the argument
  structs; a struct with no layout there by 4-byte word, "+<offset>"; bytes no parameter covers as "pad@<offset>");
- where the shape changes: what changed in the list (kernels added or removed, grids, blocks, shared memory), and
  which fields differ in the launches the two lists share.
Writes to <out>: passes.tsv (one line a pass and card), shapes.tsv (each card's shapes and where they change),
fields.tsv (each field that changes within a shape: on how many launches, how often, its values at each change with
the pass's position) and summary.md. Standard library only.

  census_passes.py <run folder> <kernel_named.tsv> <kernel_structs.tsv> <out folder>

<run folder>: launches.tsv, uploads/ (UPLOAD_DIR), prompt_tokens.json (run_census.sh).
"""
import bisect
import collections
import difflib
import hashlib
import json
import os
import re
import struct
import sys


def norm(name):
    """A mangled name without the per-build hashes of file-local names (as census_table.norm)."""
    name = re.sub(r"_GLOBAL__N__[0-9a-f]{8}_", "_GLOBAL__N__H_", name)
    return re.sub(r"_cu_[0-9a-f]{8}", "_cu_H", re.sub(r"_INTERNAL_[0-9a-f]{8}_", "_INTERNAL_H_", name))


def short(name):
    """The function's own name from a mangled one, with the op of a templated element-wise kernel (op_repeat ...)."""
    name = re.sub(r"\d+_GLOBAL__N__H_\d+_[A-Za-z0-9_]*?_cu_H", "", name)   # the anonymous namespace (its length
    s = name[2:] if name.startswith("_Z") else name                       # prefix no longer fits after norm)
    nested = s.startswith("N")
    s = s[1:] if nested else s
    parts = []
    while True:
        m = re.match(r"\d+", s)
        if not m:
            break
        n, d = int(m.group(0)), len(m.group(0))
        parts.append(s[d:d + n])
        s = s[d + n:]
        if not nested:
            break
    base = parts[-1] if parts else name
    for m in re.finditer(r"(\d{1,2})(op_)", name):
        op = name[m.start(2):m.start(2) + int(m.group(1))]
        return f"{base}:{op}"
    return base


def parse_fields(cells):
    out = []
    for cell in cells.split("; "):
        m = re.match(r"(?:(\S+) )?(.+)@(\d+):(\d+)$", cell.strip())
        if m:
            out.append((m.group(1) or "?", m.group(2).strip(), int(m.group(3)), int(m.group(4))))
    return out


def parse_members(cells):
    out = []
    for cell in cells.split("; "):
        m = re.match(r"(\S+) (.+)@(\d+):(\d+)$", cell.strip())
        if m:
            out.append((m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4))))
    return out


def decode(t, raw):
    if "*" in t and len(raw) == 8:
        return hex(struct.unpack("<Q", raw)[0])
    if t == "float" and len(raw) == 4:
        return f"{struct.unpack('<f', raw)[0]:g}"
    if t == "bool" and len(raw) == 1:
        return str(raw[0])
    if len(raw) in (1, 2, 4, 8):
        signed = not t.startswith(("unsigned", "uint", "size_t"))
        return str(int.from_bytes(raw, "little", signed=signed))
    return raw.hex()


class Layouts:
    def __init__(self, named, structs):
        self.k = {}
        for line in open(named, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 4:
                self.k.setdefault(norm(f[1]), parse_fields(f[3]))
        self.s = {}
        for line in open(structs, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3:
                self.s.setdefault(f[0].split("::")[-1], parse_members(f[2]))

    def diff(self, name, a, b):
        """-> [(label, type, old, new)] for the bytes that differ between two parameter blocks of one kernel."""
        out, covered = [], set()
        for fn, ft, off, size in self.k.get(name, []):
            covered.update(range(off, off + size))
            ra, rb = a[off:off + size], b[off:off + size]
            if ra == rb:
                continue
            mem = self.s.get(ft.split("::")[-1].strip())
            if mem:
                inner = set()
                for mn, mt, mo, ms in mem:
                    inner.update(range(mo, mo + ms))
                    xa, xb = ra[mo:mo + ms], rb[mo:mo + ms]
                    if xa != xb:
                        out.append((f"{fn}.{mn}", mt, decode(mt, xa), decode(mt, xb)))
                for o in range(0, size, 4):
                    if any(o + j not in inner for j in range(4)) and ra[o:o + 4] != rb[o:o + 4]:
                        out.append((f"{fn}+{o}", "pad", ra[o:o + 4].hex(), rb[o:o + 4].hex()))
            elif size > 8:
                for o in range(0, size, 4):
                    if ra[o:o + 4] != rb[o:o + 4]:
                        w = "int"
                        out.append((f"{fn}+{o}", w, decode(w, ra[o:o + 4]), decode(w, rb[o:o + 4])))
            else:
                out.append((fn, ft, decode(ft, ra), decode(ft, rb)))
        n = max(len(a), len(b))
        for o in range(0, n, 4):
            if any(o + j not in covered for j in range(4)) and a[o:o + 4] != b[o:o + 4]:
                out.append((f"pad@{o}", "pad", a[o:o + 4].hex(), b[o:o + 4].hex()))
        return out


KEEPALIVE = "ggml_cuda_keepalive_kernel"   # the clock keep-alive (GGML_CUDA_KEEPALIVE), on its own stream when a card
                                        # has been idle: counted apart, not part of a list's shape


def letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def main():
    run, named, structs, outdir = sys.argv[1:5]
    os.makedirs(outdir, exist_ok=True)
    lay = Layouts(named, structs)

    # the uploads of card 0, for the positions
    ups = []
    idx = os.path.join(run, "uploads", "index.tsv")
    if os.path.exists(idx):
        for line in open(idx):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 6 and f[2] == "0":
                ups.append((int(f[1]), int(f[4]), f[5]))
    ups.sort()
    up_t = [u[0] for u in ups]
    try:
        n_prompt = len(json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"])
    except Exception:
        n_prompt = None

    # the card passes, in log order
    passes = collections.defaultdict(list)       # card -> [pass: [(t, key, params)]]
    cur, cur_card = [], None
    for line in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        c = int(f[1])
        if c != cur_card:
            if cur:
                passes[cur_card].append(cur)
            cur, cur_card = [], c
        cur.append((int(f[0]), (norm(f[3]), f[4], f[5], f[6]), f[8] if len(f) > 8 else ""))
    if cur:
        passes[cur_card].append(cur)
    cards = sorted(passes)
    npass = max(len(passes[c]) for c in cards)
    uneven = {c: len(passes[c]) for c in cards if len(passes[c]) != npass}

    # tokens and positions from card 0
    info = []
    prev_end = -1
    for k, p in enumerate(passes[cards[0]]):
        ntok = None
        for t, key, _ in p:
            if "op_repeat" in key[0]:
                ntok = int(key[1].split(",")[2])
                break
        pos = None
        lo, hi = bisect.bisect_right(up_t, prev_end), bisect.bisect_left(up_t, p[0][0])
        for t, nb, fn in ups[lo:hi]:
            if ntok and nb == 16 * ntok:
                try:
                    v = struct.unpack(f"<{4 * ntok}i", open(os.path.join(run, "uploads", fn), "rb").read())
                except Exception:
                    continue
                s = v[0]
                rng = list(range(s, s + ntok))
                if list(v[:ntok]) == rng and list(v[ntok:2 * ntok]) == rng and list(v[2 * ntok:3 * ntok]) == rng \
                        and not any(v[3 * ntok:]):
                    pos = s
        info.append([ntok, pos, ""])
        prev_end = p[-1][0]
    first_prompt = max((k for k, (n, s, _) in enumerate(info) if s == 0), default=None)
    for k, it in enumerate(info):
        n, s = it[0], it[1]
        if first_prompt is None or k < first_prompt:
            it[2] = "warm-up"
        elif n_prompt is not None and s is not None and s + (n or 0) <= n_prompt:
            it[2] = "prompt"
        else:
            it[2] = "reply"

    def sig(items):
        return hashlib.sha1("\n".join(items).encode()).hexdigest()[:10]

    rows, shape_rows = [], []
    field_hist = {}                              # (card, shape, i, label) -> [(pass, value)]
    field_meta = {}                              # (card, kernel, label) -> [type, set(i), changes]
    shape_changes = collections.defaultdict(list)
    shape_info = {}
    for c in cards:
        shapes, last_of, prev = {}, {}, None
        for k, p in enumerate(passes[c]):
            nall = len(p)
            p = [x for x in p if KEEPALIVE not in x[1][0]]
            nka = nall - len(p)
            keys = [x[1] for x in p]
            s0 = sig("\t".join(key) for key in keys)
            s1 = sig("\t".join(key) + "\t" + prm for (_, key, prm) in p)
            if s0 not in shapes:
                shapes[s0] = letter(len(shapes))
            sh = shapes[s0]
            ntok, pos, kind = info[k] if k < len(info) else (None, None, "?")
            ndiff, flds = "-", ""
            if s0 in last_of:
                kp, pp = last_of[s0]
                cnt = collections.Counter()
                nd = 0
                for i, ((_, key, a), (_, _, b)) in enumerate(zip(pp, p)):
                    if a == b:
                        continue
                    nd += 1
                    for lab, ty, old, new in lay.diff(key[0], bytes.fromhex(a), bytes.fromhex(b)):
                        kn = short(key[0])
                        cnt[f"{kn}.{lab}"] += 1
                        h = field_hist.setdefault((c, sh, i, lab), [(kp, old)])
                        h.append((k, new))
                        m = field_meta.setdefault((c, kn, lab), [ty, set(), 0, {}])
                        m[1].add(i)
                        m[2] += 1
                        per = m[3].setdefault(sh, collections.Counter())
                        per[i] += 1
                ndiff = str(nd)
                flds = ", ".join(f"{n}x{v}" if v > 1 else n for n, v in sorted(cnt.items()))
            if prev is not None and prev[0] != s0:
                shape_changes[c].append((k, prev[1], sh, list_diff(lay, prev[2], p)))
            if s0 not in shape_info.setdefault(c, {}):
                shape_info[c][s0] = [sh, len(p), [], keys]
            shape_info[c][s0][2].append(k)
            rows.append([k, kind, ntok, pos, c, len(p), nka, sh, s0, s1, ndiff, flds])
            last_of[s0] = (k, p)
            prev = (s0, sh, p)

    with open(os.path.join(outdir, "passes.tsv"), "w") as fo:
        fo.write("pass\tkind\ttokens\tposition\tcard\tlaunches\tkeepalive\tshape\tsig_list\tsig_params\t"
                 "params_differing\tfields_differing\n")
        for r in rows:
            fo.write("\t".join("" if x is None else str(x) for x in r) + "\n")

    def where(ks):
        spans, a = [], None
        for k in ks:
            if a is None:
                a = b = k
            elif k == b + 1:
                b = k
            else:
                spans.append((a, b))
                a = b = k
        if a is not None:
            spans.append((a, b))
        return ", ".join(f"{x}" if x == y else f"{x}-{y}" for x, y in spans)

    def ptxt(k):
        n, s, kind = info[k]
        return f"pass {k} ({kind}, {n} tok at {s})"

    with open(os.path.join(outdir, "shapes.tsv"), "w") as fo:
        fo.write("card\tshape\tlaunches\tpasses\tpass_list\ttokens\tpositions\n")
        for c in cards:
            for s0, (sh, nl, ks, _) in sorted(shape_info[c].items(), key=lambda x: x[1][2][0]):
                toks = sorted({info[k][0] for k in ks if info[k][0] is not None})
                poss = [info[k][1] for k in ks if info[k][1] is not None]
                fo.write(f"{c}\t{sh}\t{nl}\t{len(ks)}\t{where(ks)}\t{','.join(map(str, toks))}\t"
                         f"{min(poss) if poss else ''}-{max(poss) if poss else ''}\n")
        fo.write("\ncard\tpass\tposition\ttokens\tfrom\tto\tchange\n")
        for c in cards:
            for k, a, b, d in shape_changes[c]:
                fo.write(f"{c}\t{k}\t{info[k][1]}\t{info[k][0]}\t{a}\t{b}\t{d}\n")

    with open(os.path.join(outdir, "fields.tsv"), "w") as fo:
        fo.write("card\tkernel\tfield\ttype\tlaunches_in_list\tchanges\tdistinct_values\t"
                 "first_launch_index\tchanges_by_shape (the shape's first such launch: changes/passes of the shape)\t"
                 "values (pass@position=value, at each change)\n")
        for (c, kn, lab), (ty, idxs, ch, bysh) in sorted(field_meta.items()):
            i0 = min(idxs)
            hs = [h for (cc, sh, i, l), h in field_hist.items() if cc == c and i == i0 and l == lab]
            h = hs[0] if hs else []
            vals = {v for (cc, sh, i, l), hh in field_hist.items() if cc == c and l == lab and i in idxs
                    for _, v in hh}
            seq = ", ".join(f"{k}@{info[k][1]}={v}" for k, v in h[:40]) + (" ..." if len(h) > 40 else "")
            npas = {sh: len(ks) for sh, _, ks, _ in shape_info[c].values()}
            bs = " ".join(f"{sh}:{bysh[sh][min(bysh[sh])] if sh in bysh else 0}/{npas[sh]}"
                          for sh in sorted(npas, key=lambda x: (len(x), x)) if npas[sh] > 1)
            fo.write(f"{c}\t{kn}\t{lab}\t{ty}\t{len(idxs)}\t{ch}\t{len(vals)}\t{i0}\t{bs}\t{seq}\n")

    with open(os.path.join(outdir, "summary.md"), "w") as fo:
        kinds = collections.Counter(it[2] for it in info)
        fo.write(f"# {os.path.basename(os.path.normpath(run))}: {npass} passes on {len(cards)} cards\n\n")
        fo.write(f"- prompt tokens: {n_prompt}; passes: " + ", ".join(f"{v} {k}" for k, v in kinds.items()) + "\n")
        bytok = collections.Counter((it[2], it[0]) for it in info)
        fo.write("- tokens a pass: " + ", ".join(f"{k} {n}-token: {v}" for (k, n), v in sorted(bytok.items(),
                 key=lambda x: (x[0][0], x[0][1] or 0))) + "\n")
        if uneven:
            fo.write(f"- **cards with another pass count:** {uneven}\n")
        nopos = [k for k, it in enumerate(info) if it[1] is None]
        fo.write(f"- passes without a positions upload found on card 0: {where(nopos) or 'none'}\n\n")
        fo.write("## Shapes per card (a letter per distinct list: kernels, grids, blocks, shared memory)\n\n")
        fo.write("| card | shape | launches | passes | which passes |\n|---|---|---|---|---|\n")
        for c in cards:
            for s0, (sh, nl, ks, _) in sorted(shape_info[c].items(), key=lambda x: x[1][2][0]):
                fo.write(f"| {c} | {sh} | {nl} | {len(ks)} | {where(ks)} |\n")
        fo.write("\n## Where a card's list changes\n\n")
        for c in cards:
            fo.write(f"### card {c}\n\n")
            for k, a, b, d in shape_changes[c]:
                fo.write(f"- {ptxt(k)}: {a} -> {b}: {d}\n")
            fo.write("\n")
        fo.write("## Fields that change within a shape (against the card's previous pass of that shape)\n\n")
        fo.write("| card | kernel | field | type | launches | changes | distinct values |\n"
                 "|---|---|---|---|---|---|---|\n")
        for (c, kn, lab), (ty, idxs, ch, _) in sorted(field_meta.items()):
            vals = {v for (cc, sh, i, l), hh in field_hist.items() if cc == c and l == lab and i in idxs
                    for _, v in hh}
            fo.write(f"| {c} | {kn} | {lab} | {ty} | {len(idxs)} | {ch} | {len(vals)} |\n")
    print(f"{run}: {npass} passes, cards {cards}, uneven {uneven or 'none'}; written to {outdir}")


def list_diff(lay, pa, pb):
    """What changed between two lists of one card, matched by kernel: launches added or removed, grids, blocks or
    shared memory changed, and the scalar fields that differ in the launches both lists have."""
    a = [x[1] for x in pa]
    b = [x[1] for x in pb]
    sm = difflib.SequenceMatcher(a=[k[0] for k in a], b=[k[0] for k in b], autojunk=False)
    ch = collections.Counter()
    fl = collections.Counter()

    def pair(i, j):
        what = [f"{lab} {a[i][n]}->{b[j][n]}" for n, lab in ((1, "grid"), (2, "block"), (3, "smem"))
                if a[i][n] != b[j][n]]
        if what:
            ch[f"{short(a[i][0])} " + ", ".join(what)] += 1
        if pa[i][2] != pb[j][2]:
            for lab, ty, old, new in lay.diff(a[i][0], bytes.fromhex(pa[i][2]), bytes.fromhex(pb[j][2])):
                if ty == "pad" or "*" in ty:
                    continue
                fl[f"{short(a[i][0])}.{lab} {old}->{new}"] += 1

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                pair(i, j)
        elif op == "replace" and i2 - i1 == j2 - j1:
            for i, j in zip(range(i1, i2), range(j1, j2)):
                x, y = a[i][0], b[j][0]
                cp = len(os.path.commonprefix([x, y]))
                ch[f"{short(x)} g{a[i][1]} -> g{b[j][1]}, instance ..{x[cp:cp + 14]}.. -> ..{y[cp:cp + 14]}.."
                   if short(x) == short(y) else f"{short(x)} g{a[i][1]} -> {short(y)} g{b[j][1]}"] += 1
        else:
            for i in range(i1, i2):
                ch[f"-{short(a[i][0])} g{a[i][1]} b{a[i][2]} s{a[i][3]}"] += 1
            for j in range(j1, j2):
                ch[f"+{short(b[j][0])} g{b[j][1]} b{b[j][2]} s{b[j][3]}"] += 1
    parts = [f"{k} x{v}" if v > 1 else k for k, v in ch.most_common()]
    fparts = [f"{k} x{v}" if v > 1 else k for k, v in fl.most_common(80)]
    txt = f"{len(a)}->{len(b)} launches; " + "; ".join(parts[:24])
    txt += f"; ... ({len(parts)} kinds)" if len(parts) > 24 else ""
    if fparts:
        txt += " | scalar fields of matched launches: " + "; ".join(fparts)
        txt += f" ... ({len(fl)} kinds)" if len(fl) > 80 else ""
    return txt


if __name__ == "__main__":
    main()
