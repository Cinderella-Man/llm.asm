#!/usr/bin/env python3
"""Learn the sm_61 instruction encoding from a corpus, form by form, and test it.

Model: within one form (opcode, modifiers and operand shapes; sass61.form_of), every bit of the 64-bit word is either
constant or equal to one bit of one operand value. Operand values are read from the text: the guard predicate and its
negation, register and predicate numbers, constant-bank bank and offset, memory offsets, integer immediates (two's
complement), float immediates (their FP32 or FP64 bits) and branch targets (as an offset from the next instruction,
from the instruction, or absolute). For each non-constant word bit the learner finds a value bit whose pattern across
the samples is identical. A form is learned when every non-constant bit is explained.

Encoding refuses rather than guesses: a value bit that never changed in the samples has no known position, so a new
value that sets it is refused, and a value bit that only ever copied another (a sign extension) must still copy it.

  learn.py <corpus dir> <out dir> [jobs]
    model.json.gz   the learned forms
    report.txt      coverage on the whole corpus and on held-out samples
"""
import collections
import gzip
import hashlib
import json
import multiprocessing
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass61  # noqa: E402

M64 = (1 << 64) - 1


def candidates(value, addr):
    """One operand value -> {candidate name: 64-bit integer}."""
    if isinstance(value, tuple) and value[0] == "label":
        t = value[1]
        # A target that is the first instruction of a 32-byte bundle is encoded as the bundle's start (its control
        # word), 8 bytes earlier; the offset counts from the next 8-byte slot (found on this corpus: BRA, SSY, PRET).
        tb = t - 8 if t % 32 == 8 else t
        return {"relb": (tb - addr - 8) & M64, "rel8": (t - addr - 8) & M64, "abs": t & M64}
    if isinstance(value, tuple) and value[0] == "float":
        x = value[1]
        try:
            f32 = struct.unpack("<I", struct.pack("<f", x))[0]
        except OverflowError:
            f32 = 0
        f64 = struct.unpack("<Q", struct.pack("<d", x))[0]
        return {"f32": f32, "f64": f64}
    if isinstance(value, int):
        # nvdisasm prints whole-number float immediates as integers (FMUL R0, R1, 8), so an integer also offers
        # the bits of the same number as FP32 and FP64
        f32 = struct.unpack("<I", struct.pack("<f", float(value)))[0] if abs(value) < 3.4e38 else 0
        f64 = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
        return {"v": value & M64, "f32": f32, "f64": f64}
    return {}


def features(text, addr):
    key, g, vals = sass61.form_of(text)
    feats = [{"v": g[0]}, {"v": g[1]}]
    for v in vals:
        feats.append(candidates(v, addr))
    return key, feats


def learn_form(samples):
    """samples: [(feats, word)] of one form -> model dict, or None if some bit is unexplained."""
    n = len(samples)
    full = (1 << n) - 1
    def bitsets(values):
        arr = [0] * 64
        for s, v in enumerate(values):
            bit = 1 << s
            while v:
                low = v & -v
                arr[low.bit_length() - 1] |= bit
                v ^= low
        return arr

    cols = bitsets([w for _, w in samples])
    nfeat = len(samples[0][0])
    if any(len(f) != nfeat for f, _ in samples):
        return None
    vcol = {}                      # (feature, candidate, bit) -> bitset over samples
    for i in range(nfeat):
        names = set(samples[0][0][i])
        if any(set(f[i]) != names for f, _ in samples):
            return None
        for c in names:
            for j, bs in enumerate(bitsets([f[i][c] for f, _ in samples])):
                vcol[(i, c, j)] = bs
    lookup = {}
    for k, bs in vcol.items():
        if bs not in (0, full):
            lookup.setdefault(bs, []).append(k)
    pref = {"v": 3, "relb": 3, "f32": 1, "rel8": 1, "f64": 0, "abs": 0}

    cands = [set(lookup.get(cols[b], ())) if cols[b] not in (0, full) else set() for b in range(64)]

    def run(k, b):
        """How many neighbouring word bits continue the same value field as k at b (down and up)."""
        i, c, j = k
        n, t = 0, 1
        while b - t >= 0 and (i, c, j - t) in cands[b - t]:
            n, t = n + 1, t + 1
        t = 1
        while b + t < 64 and (i, c, j + t) in cands[b + t]:
            n, t = n + 1, t + 1
        return n

    base, maps = 0, []
    taken = set()
    for b in range(64):
        if cols[b] == full:
            base |= 1 << b
        elif cols[b] == 0:
            pass
        elif cands[b]:
            def score(k):
                i, c, j = k
                r = run(k, b)
                s = r * 100 + pref.get(c, 0) * 10
                if r == 0:                  # an isolated bit is most often a sign: the value's top bits,
                    s += j * 0.01           # and not a bit already placed elsewhere
                    s -= 50 if k in taken else 0
                else:
                    s -= j * 0.01
                return s
            k = max(cands[b], key=score)
            maps.append((b, *k))
            taken.add(k)
        else:
            return None
    mapped = {(i, c, j) for _, i, c, j in maps}
    used = {(i, c) for _, i, c, _ in maps}
    # every feature is checked on one candidate: the one its mapped bits use, else its first (v, rel8, f32)
    primary = {}
    for i in range(nfeat):
        names = list(samples[0][0][i])
        primary[i] = next((c for c in names if (i, c) in used), names[0] if names else None)
    # Checks: what the samples cannot tell apart must stay as it was in the samples.
    #  - an unplaced value bit that never changed must keep its value;
    #  - value bits whose patterns were identical in every sample (a sign extension, a register that always equalled
    #    another, guard bits that only ever moved together) must stay equal, because which word bit each belongs to
    #    is not known from the samples.
    checks = []
    groups = {}
    for (i, c, j), bs in sorted(vcol.items()):
        if c != primary[i] and (i, c) not in used:
            continue
        if bs == 0 or bs == full:
            if (i, c, j) not in mapped:
                checks.append((i, c, j, "const", 1 if bs == full else 0))
            continue
        groups.setdefault(bs, []).append((i, c, j))
    place = {(i, c, j): b for b, i, c, j in maps}
    for bs, keys in groups.items():
        mk = [k for k in keys if k in mapped]
        if not mk:
            continue               # the word does not depend on these bits in any sample
        if len(keys) < 2:
            continue
        # Mapped bits of one operand reading that all sit at the same shift (value bit j at word bit j + d) belong to
        # one field, so their order is known; anything else that shared a pattern stays tied together.
        same = len({(i, c) for i, c, _ in mk}) == 1
        one_field = same and len({place[k] - k[2] for k in mk}) == 1
        if not one_field:
            ref = mk[0]
            for k in mk[1:]:
                checks.append((*k, "copy", list(ref)))
        for k in keys:
            if k in mapped:
                continue
            # an unplaced bit (a sign extension) copies the top placed bit of its own reading, else any placed bit
            own = [m for m in mk if m[:2] == k[:2]]
            ref = max(own, key=lambda m: m[2]) if own else mk[-1]
            checks.append((*k, "copy", list(ref)))
    return {"base": base, "maps": maps, "checks": checks, "nfeat": nfeat, "n": n}


MIN_GENERAL = 16   # a form learned from fewer distinct samples only reproduces what it has seen (see encode_new)


def encode_new(model, feats, seen=None):
    """Encode an instruction that may not be in the corpus: refuse forms learned from too few samples."""
    if model["n"] < MIN_GENERAL:
        return None
    return encode(model, feats)


def encode(model, feats):
    if len(feats) != model["nfeat"]:
        return None
    for i, c, j, kind, ref in model["checks"]:
        if c not in feats[i]:
            return None
        bit = (feats[i][c] >> j) & 1
        if kind == "const" and bit != ref:
            return None
        if kind == "copy" and bit != (feats[ref[0]][ref[1]] >> ref[2]) & 1:
            return None
    w = model["base"]
    for b, i, c, j in model["maps"]:
        if c not in feats[i]:
            return None
        if (feats[i][c] >> j) & 1:
            w |= 1 << b
    return w


def held_out(text):
    return hashlib.md5(text.encode()).digest()[0] < 51          # ~20 %


def work(item):
    key, rows = item
    samples = []
    for text, word, addr in rows:
        k, f = features(text, addr)
        samples.append((f, word, text))
    full_model = learn_form([(f, w) for f, w, _ in samples])
    res = {"key": key, "n": len(samples), "model": full_model, "exact": 0, "refused": 0, "wrong": 0}
    if full_model:
        for f, w, _ in samples:
            e = encode(full_model, f)
            res["exact" if e == w else ("refused" if e is None else "wrong")] += 1
    # held-out test: learn on ~80 %, encode the rest
    train = [(f, w) for f, w, t in samples if not held_out(t)]
    test = [(f, w) for f, w, t in samples if held_out(t)]
    res["ho"] = {"n": len(test), "exact": 0, "refused": 0, "wrong": 0, "nomodel": 0}
    if test and train:
        m = learn_form(train)
        for f, w in test:
            if m is None:
                res["ho"]["nomodel"] += 1
                continue
            e = encode_new(m, f)
            res["ho"]["exact" if e == w else ("refused" if e is None else "wrong")] += 1
            if e is not None and e != w and len(res.setdefault("wrong_ex", [])) < 2:
                res["wrong_ex"].append((next(t for f2, w2, t in samples if w2 == w), f"0x{w:016x}", f"0x{e:016x}", f"0x{w ^ e:016x}", len(train)))
    return res


def main():
    src, dst = sys.argv[1], sys.argv[2]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    os.makedirs(dst, exist_ok=True)
    counts = {}
    for line in open(os.path.join(src, "forms.tsv")):
        k, n, _ = line.rstrip("\n").split("\t")
        counts[k] = int(n)
    groups = collections.defaultdict(list)
    with gzip.open(os.path.join(src, "samples.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            groups[r["form"]].append((r["text"], int(r["word"], 16), r["addr"]))
    items = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    tot = collections.Counter()
    ho = collections.Counter()
    occ_learned = occ_total = 0
    models = {}
    unlearned = []
    wrong_forms = []
    with multiprocessing.Pool(jobs) as pool:
        for r in pool.imap_unordered(work, items, chunksize=8):
            occ_total += counts.get(r["key"], 0)
            if r["model"] and r["exact"] == r["n"]:
                occ_learned += counts.get(r["key"], 0)
                models[r["key"]] = r["model"]
            else:
                unlearned.append((counts.get(r["key"], 0), r["key"], r["n"]))
            tot["samples"] += r["n"]
            for k in ("exact", "refused", "wrong"):
                tot[k] += r[k]
            for k, v in r["ho"].items():
                ho[k] += v
            if r["ho"]["wrong"]:
                wrong_forms.append((r["ho"]["wrong"], r["key"], r.get("wrong_ex", [])))
    with gzip.open(os.path.join(dst, "model.json.gz"), "wt") as f:
        json.dump(models, f)
    unlearned.sort(reverse=True)
    lines = [
        f"forms: {len(items)}, learned (every sample reproduced): {len(models)}",
        f"occurrences in learned forms: {occ_learned} of {occ_total} ({100 * occ_learned / max(occ_total, 1):.4f} %)",
        f"distinct samples: {tot['samples']}; re-encoded exactly: {tot['exact']}, refused: {tot['refused']}, "
        f"WRONG: {tot['wrong']}",
        f"held-out samples: {ho['n']}; exact: {ho['exact']}, refused: {ho['refused']}, no model: {ho['nomodel']}, "
        f"WRONG: {ho['wrong']}",
        "largest unlearned forms (occurrences, form, distinct samples):",
    ] + [f"  {n}\t{k}\t{s}" for n, k, s in unlearned[:40]]
    wrong_forms.sort(reverse=True)
    lines.append(f"held-out WRONG by form ({len(wrong_forms)} forms; wrong, form, examples: text, word, got, xor, training size):")
    lines += [f"  {n}\t{k}\t{ex}" for n, k, ex in wrong_forms[:30]]
    open(os.path.join(dst, "report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
