#!/usr/bin/env python3
"""A census reply's token ids, checked against what Miner Llama fed (LA84): the reply's text tokenized by Miner Llama's
own tokenizer (tok_oracle's ids, given; one or more candidates, for the joint the server strips between the reasoning
and the answer, and the end-of-turn token of a reply that stopped) must be as many tokens as the server generated, and
each token the server fed
back must have the embedding row the server uploaded for it. The rows are card 0's token-embedding uploads (one
2,560-float row a token; of the pass's uploads of 10,240 x n bytes, the one in which equal prompt tokens always have
equal rows and different tokens different rows), so a reply token's row is checked against the same token's row in
the prompt when the prompt has it, and every token against every other (one row a token, one token a row).
Standard library only.

  reply_tokens.py <run folder> <reply ids file (tok_oracle's output: per candidate u32 count, then the ids)>
                  [--write <json>]

<run folder>: launches.tsv, uploads/, prompt_tokens.json and reply.json of run_census.sh. The first candidate that
passes is the reply; with --write its ids go to <json> as {"tokens": [...]} (the form gen_reply_test.py and
reply_check.py read).
"""
import bisect
import hashlib
import json
import os
import struct
import sys


def main():
    run, ids_file = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--write") + 1] if "--write" in sys.argv else None
    raw = open(ids_file, "rb").read()
    cands, off = [], 0
    while off < len(raw):
        n = struct.unpack_from("<I", raw, off)[0]
        cands.append(list(struct.unpack_from(f"<{n}i", raw, off + 4)))
        off += 4 + 4 * n
    pt = json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"]
    prompt = [t["id"] if isinstance(t, dict) else t for t in pt]
    usage = json.load(open(os.path.join(run, "reply.json"))).get("usage", {})
    gen = usage.get("completion_tokens")

    # card 0's passes (its runs of launches between other cards' launches) and its uploads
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

    def pass_uploads(k):
        lo = bisect.bisect_right(ut, ends[k - 1]) if k else 0
        return ups[lo:bisect.bisect_left(ut, starts[k])]

    def rows_of(fn, m):
        b = open(os.path.join(run, "uploads", fn), "rb").read()
        return [hashlib.sha1(b[i * 10240:(i + 1) * 10240]).hexdigest() for i in range(m)]

    for ci, reply in enumerate(cands):
        print(f"candidate {ci}: {len(reply)} tokens")
        if gen != len(reply):
            print(f"  not {gen}, the count the server generated")
            continue
        if check(reply, prompt, gen, starts, ntoks, pass_uploads, rows_of):
            if out:
                json.dump({"tokens": reply}, open(out, "w"))
                print(f"written {out}")
            sys.exit(0)
    print("checked: NO candidate")
    sys.exit(1)


def check(reply, prompt, gen, starts, ntoks, pass_uploads, rows_of):
    # walking back from the end: the reply's 1-token passes, then the prompt's passes (as many tokens as it has)
    k_end = len(starts)
    n_reply_passes = sum(1 for _ in reply) - 1          # the last reply token is drawn, never fed
    k_first_reply = k_end - n_reply_passes
    acc, k = 0, k_first_reply
    while acc < len(prompt) and k > 0:
        k -= 1
        acc += ntoks[k] or 0
    if acc != len(prompt):
        print(f"  the passes before the reply's do not add up to the prompt's {len(prompt)} tokens ({acc})")
        return False
    k_prompt = k
    fed = []                                            # (pass, [token ids fed])
    pos = 0
    for kk in range(k_prompt, k_first_reply):
        fed.append((kk, prompt[pos:pos + ntoks[kk]]))
        pos += ntoks[kk]
    for j, kk in enumerate(range(k_first_reply, k_end)):
        if ntoks[kk] != 1:
            print(f"  pass {kk}: {ntoks[kk]} tokens, a reply pass has 1")
            return False
        fed.append((kk, [reply[j]]))

    # which of a pass's 10,240 x n uploads is the token embedding: the one consistent over the prompt
    def candidates(kk, m):
        return [u for u in pass_uploads(kk) if u[1] == 10240 * m]

    nslot = min(len(candidates(kk, len(toks))) for kk, toks in fed)
    best = None
    for slot in range(nslot):
        tok_row, row_tok, bad = {}, {}, 0
        for kk, toks in fed[:k_first_reply - k_prompt]:
            rows = rows_of(candidates(kk, len(toks))[slot][2], len(toks))
            for t, r in zip(toks, rows):
                bad += tok_row.setdefault(t, r) != r or row_tok.setdefault(r, t) != t
        if bad == 0:
            best = slot
            break
    if best is None:
        print("  no upload of 10,240 bytes a token is consistent with the prompt's tokens")
        return False
    tok_row, row_tok, bad, seen = {}, {}, [], 0
    for kk, toks in fed:
        rows = rows_of(candidates(kk, len(toks))[best][2], len(toks))
        for t, r in zip(toks, rows):
            if t in tok_row:
                seen += kk >= k_first_reply
            if tok_row.setdefault(t, r) != r or row_tok.setdefault(r, t) != t:
                bad.append((kk, t))
    print(f"  prompt {len(prompt)} tokens in passes {k_prompt}-{k_first_reply - 1}; reply {len(reply)} tokens "
          f"(the server generated {gen}), fed in passes {k_first_reply}-{k_end - 1}")
    print(f"  token embedding: upload {best} of each pass's 10,240-bytes-a-token uploads; reply tokens whose row was "
          f"also seen earlier: {seen} of {len(reply) - 1}; inconsistent: {len(bad)} {bad[:10]}")
    print("  checked: " + ("yes" if not bad else "NO"))
    return not bad


if __name__ == "__main__":
    main()
