#!/usr/bin/env python3
"""LA89: a census reply's token ids read off the embedding rows the server uploaded, for a reply whose text does not
tokenize back to the tokens the model drew (census r20b: one place where the tokenizer's split differs from the
model's; census.md, "The steps r19 did not reach").
Card 0's token-embedding upload of each pass (upload 0 of the pass's uploads of 10,240 x n bytes, as reply_tokens.py
finds it) gives one row a fed token; rows are hashed. Known runs give row -> id from their prompt ids and their checked
reply ids; the target run's own prompt too. Each reply token the target fed is then looked up; the last reply token is
drawn, never fed, so it comes from the candidate. Prints, per reply index, the candidate's id and the row's id where
they differ or where the row is unknown.

  reply_rows.py <target run> <candidate ids file (tok_oracle output, candidate 0 used)> <out json>
                 <known run>=<reply_tokens.json> ...
"""
import bisect
import hashlib
import json
import os
import struct
import sys


def fed_rows(run):
    starts, ends, ntoks = [], [], []
    cur = None
    for line in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = line.split("\t", 6)
        if len(f) < 6:
            continue
        c, t = int(f[1]), int(f[0])
        if c == 0:
            if cur != 0:
                starts.append(t)
                ends.append(t)
                ntoks.append(None)
            ends[-1] = t
            if ntoks[-1] is None and "op_repeat" in f[3]:
                ntoks[-1] = int(f[4].split(",")[2])
        cur = c
    ups = []
    for line in open(os.path.join(run, "uploads", "index.tsv")):
        f = line.rstrip("\n").split("\t")
        if f[2] == "0":
            ups.append((int(f[1]), int(f[4]), f[5]))
    ups.sort()
    ut = [u[0] for u in ups]
    out = []                                             # per pass from the prompt's first: [row hashes]
    for k in range(2, len(starts)):
        lo = bisect.bisect_right(ut, ends[k - 1])
        m = ntoks[k]
        cand = [u for u in ups[lo:bisect.bisect_left(ut, starts[k])] if u[1] == 10240 * m]
        b = open(os.path.join(run, "uploads", cand[0][2]), "rb").read()
        out.append([hashlib.sha1(b[i * 10240:(i + 1) * 10240]).hexdigest() for i in range(m)])
    return out


def run_ids(run):
    pt = json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"]
    return [t["id"] if isinstance(t, dict) else t for t in pt]


def add(row_id, rows, ids, name):
    bad = 0
    for r, t in zip(rows, ids):
        if row_id.setdefault(r, (t, name))[0] != t:
            bad += 1
    return bad


def main():
    target, cand_file, out = sys.argv[1:4]
    raw = open(cand_file, "rb").read()
    n = struct.unpack_from("<I", raw, 0)[0]
    cand = list(struct.unpack_from(f"<{n}i", raw, 4))
    row_id = {}
    for spec in sys.argv[4:]:
        run, toks = spec.split("=")
        rows = [r for p in fed_rows(run) for r in p]
        ids = run_ids(run) + json.load(open(toks))["tokens"][:-1]
        assert len(rows) == len(ids), (run, len(rows), len(ids))
        bad = add(row_id, rows, ids, os.path.basename(run))
        print(f"{run}: {len(rows)} fed tokens, {bad} inconsistent; {len(row_id)} rows known")
    passes = fed_rows(target)
    prompt = run_ids(target)
    rows = [r for p in passes for r in p]
    prows, rrows = rows[:len(prompt)], rows[len(prompt):]
    bad = add(row_id, prows, prompt, os.path.basename(target) + " prompt")
    print(f"{target}: prompt {len(prompt)} tokens, {bad} inconsistent; reply rows fed {len(rrows)}; {len(row_id)} rows known")
    reply, unknown, diff = [], [], []
    for j, r in enumerate(rrows):
        hit = row_id.get(r)
        if hit is None:
            unknown.append(j)
            reply.append(cand[j] if j < len(cand) else None)
        else:
            reply.append(hit[0])
            if j >= len(cand) or hit[0] != cand[j]:
                diff.append((j, cand[j] if j < len(cand) else None, hit[0], hit[1]))
    reply.append(cand[len(rrows)] if len(cand) > len(rrows) else None)    # the last token, drawn and not fed
    print(f"reply: {len(reply)} tokens; rows known {len(rrows) - len(unknown)} of {len(rrows)}; unknown at {unknown}")
    print("differs from the candidate (index, candidate id, row id, where the row was seen):", diff)
    json.dump({"tokens": reply, "unknown_rows_at": unknown, "candidate_differs": diff}, open(out, "w"))


if __name__ == "__main__":
    main()
