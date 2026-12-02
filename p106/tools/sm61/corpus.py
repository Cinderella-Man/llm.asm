#!/usr/bin/env python3
"""Build an sm_61 corpus from cubins: every instruction's text paired with its 64-bit word, grouped by form.

  corpus.py <cubin dir> <out dir> [jobs]

Writes to <out dir>:
  kernels.tsv        cubin, function, instructions
  forms.tsv          form key, occurrences, distinct samples kept
  samples.jsonl.gz   distinct (text, word) per form: the first CAP, plus each one that shows an operand bit in a state
                     no kept sample had (so every bit that ever varies is seen varying): form, text, word, addr
  stats.txt          totals and the control-word checks
Needs nvdisasm on PATH (the p106 build image).
"""
import collections
import gzip
import json
import multiprocessing
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn   # noqa: E402
import sass61  # noqa: E402

CAP = 3000          # samples kept per form, plus every sample that shows an operand bit in a state not seen yet
M64 = (1 << 64) - 1


def novel(state, feats):
    """True if some operand reading has a bit set or clear that no kept sample of this form had; updates state."""
    new = False
    for i, cands in enumerate(feats):
        for c, v in cands.items():
            ones, zeros = state.get((i, c), (0, 0))
            if v & ~ones or (~v & M64) & ~zeros:
                new = True
                state[(i, c)] = (ones | v, zeros | (~v & M64))
    return new


def one(path):
    out = subprocess.run(["nvdisasm", "-hex", "-c", path], capture_output=True, text=True)
    if out.returncode != 0:
        return {"path": path, "error": out.stderr[:500]}
    funcs = sass61.parse_listing(out.stdout)
    kernels, forms, samples = [], collections.Counter(), collections.defaultdict(dict)
    states = collections.defaultdict(dict)
    n_ctrl = top_bit = ctrl_bad = missing = 0
    for name, f in funcs.items():
        n = 0
        words = f["words"]
        for i in range(0, len(words), 4):
            n_ctrl += 1
            fields, top = sass61.ctrl_split(words[i])
            top_bit += top
            for fld in fields:
                if sass61.ctrl_encode(sass61.ctrl_decode(fld)) != fld:
                    ctrl_bad += 1
            if sass61.ctrl_join(fields, top) != words[i]:
                ctrl_bad += 1
        for addr, text, word, ctrl in sass61.instructions(f):
            n += 1
            if text is None:
                missing += 1
                continue
            key, feats = learn.features(text, addr)
            forms[key] += 1
            s = samples[key]
            if (text, word) not in s and (novel(states[key], feats) or len(s) < CAP):
                s[(text, word)] = addr
        kernels.append((os.path.basename(path), name, n))
    return {"path": path, "kernels": kernels, "forms": forms,
            "samples": {k: [(t, w, a) for (t, w), a in v.items()] for k, v in samples.items()},
            "n_ctrl": n_ctrl, "top_bit": top_bit, "ctrl_bad": ctrl_bad, "missing": missing}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    os.makedirs(dst, exist_ok=True)
    paths = sorted(os.path.join(src, p) for p in os.listdir(src) if p.endswith(".cubin"))
    paths.sort(key=os.path.getsize, reverse=True)
    forms, samples = collections.Counter(), collections.defaultdict(dict)
    states = collections.defaultdict(dict)
    kernels, errors = [], []
    tot = collections.Counter()
    with multiprocessing.Pool(jobs) as pool:
        for r in pool.imap_unordered(one, paths):
            if "error" in r:
                errors.append((r["path"], r["error"]))
                continue
            kernels += r["kernels"]
            forms.update(r["forms"])
            for k, v in r["samples"].items():
                s = samples[k]
                for t, w, a in v:
                    if (t, w) not in s and (novel(states[k], learn.features(t, a)[1]) or len(s) < CAP):
                        s[(t, w)] = a
            for k in ("n_ctrl", "top_bit", "ctrl_bad", "missing"):
                tot[k] += r[k]
    with open(os.path.join(dst, "kernels.tsv"), "w") as f:
        for c, n, k in sorted(kernels):
            f.write(f"{c}\t{n}\t{k}\n")
    with open(os.path.join(dst, "forms.tsv"), "w") as f:
        for k, n in forms.most_common():
            f.write(f"{k}\t{n}\t{len(samples[k])}\n")
    with gzip.open(os.path.join(dst, "samples.jsonl.gz"), "wt") as f:
        for k, s in samples.items():
            for (t, w), a in s.items():
                f.write(json.dumps({"form": k, "text": t, "word": f"0x{w:016x}", "addr": a}) + "\n")
    n_ins = sum(forms.values())
    opcodes = collections.Counter()
    for k, n in forms.items():
        opcodes[k.split()[0].split(".")[0]] += n
    with open(os.path.join(dst, "stats.txt"), "w") as f:
        f.write(f"cubins: {len(paths)} (errors: {len(errors)})\n")
        f.write(f"functions: {len(kernels)}\n")
        f.write(f"instructions: {n_ins} (+{tot['missing']} without text)\n")
        f.write(f"forms: {len(forms)}\n")
        f.write(f"base opcodes: {len(opcodes)}\n")
        f.write(f"control words: {tot['n_ctrl']}, top bit set: {tot['top_bit']}, "
                f"decode/encode mismatches: {tot['ctrl_bad']}\n")
        f.write("top opcodes: " + ", ".join(f"{o} {n}" for o, n in opcodes.most_common(40)) + "\n")
        for p, e in errors:
            f.write(f"error {p}: {e}\n")
    print(open(os.path.join(dst, "stats.txt")).read())


if __name__ == "__main__":
    main()
