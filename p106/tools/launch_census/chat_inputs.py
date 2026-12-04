#!/usr/bin/env python3
"""chat_inputs.inc for gp10x_chat (LA87, with LA80: the prompt's inputs made at run time): for every record of the
program (each card's five lists: the prompt's first, middle and last pass, the reply's first and later pass) the kind
of each input it uploads, so the program makes every pass's inputs itself from the prompt's tokens and its own draws,
as gp10x_reply_test makes the reply's. prompt_inputs.py --reply already gives the kinds of the reply's records (each
checked in all the census's reply passes); for the prompt's records it gives files. This tool reads those files (the
census's bytes, each already checked byte for byte against Miner Llama's upload) and finds, for each upload of the
first, middle and last pass's lists, which of the port's input kinds makes it in every pass that runs the list:
the embeddings, the n-gram rows, positions, cache rows, pool ranges, the pool tables' update, the sampler's draw, or
the same bytes in each (a constant: the state slot's zeros, the sampler's integer 3 of a 4-token pass).

  chat_inputs.py <prompt_inputs.inc> <run> <shard 1 head> <shard 3 head> <rows file> <out chat_inputs.inc> [<seed>: 42]

<prompt_inputs.inc>: prompt_inputs.py --reply's include for <run> (its files under <run>/inputs, named relative to
<run>/snap); <rows file>: the prompt's and the reply's embedding and n-gram rows (fetch_rows.py), as prompt_inputs.py
took them. Writes, per record, <sym>_kinds (per input: kind, then a pointer to its bytes if constant; the codes of
gen_reply_test.py: 0 the embeddings, 1 the n-gram rows, 2 positions, 3 cache rows, 4 pool ranges, 5 the pool tables'
update, 6 the sampler's draw, 7 constant bytes). An upload that no kind makes and that is not the same in every pass
is an error; so is one that two kinds make (ambiguous).
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pass_bookkeeping as pb  # noqa: E402
import pass_inputs as pi  # noqa: E402

KINDS = ["embeddings", "n-gram rows", "positions", "rows", "ranges", "kpool_upd", "sampler's draw"]
K_CONST = 7
PX = ["c", "m", "l", "r", "s"]


def parse_inc(path):
    """-> (defines, {label: [the dq/dd/db lines after it, its own line's rest]})"""
    defs, labels, cur = {}, {}, None
    for ln in open(path, encoding="utf-8"):
        ln = ln.split(";", 1)[0].rstrip() if '"' not in ln else ln.rstrip("\n")
        m = re.match(r"%define (\w+) (\S+)", ln)
        if m:
            defs[m.group(1)] = m.group(2)
            continue
        m = re.match(r"(\w+):\s*(.*)", ln)
        if m:
            cur = m.group(1)
            labels[cur] = [m.group(2)] if m.group(2) else []
            continue
        if cur and ln.strip():
            labels[cur].append(ln.strip())
    return defs, labels


def dq(lines):
    out = []
    for ln in lines:
        if ln.startswith("dq "):
            out += [x.strip() for x in ln[3:].split(",")]
    return out


def main():
    a = sys.argv[1:]
    inc, run, head1, head3, rows_file, out = a[:6]
    seed = int(a[6]) if len(a) > 6 else 42
    defs, labels = parse_inc(inc)
    n_pass, n_prompt = int(defs["N_PASS"]), int(defs["N_PROMPT"])
    snap = os.path.join(run, "snap")
    tokens = [t["id"] if isinstance(t, dict) else t for t in json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"]]
    if len(tokens) != n_prompt or n_prompt != 4 * n_pass:
        raise SystemExit(f"{len(tokens)} prompt tokens, the include has {n_prompt} in {n_pass} passes")
    # the prompt's embeddings and n-gram rows, from the rows file (the prompt's first, then the reply's)
    kv, tens, _ = pi.meta(head1)
    _, tens3, _ = pi.meta(head3)
    emb_row = tens["token_embd.weight"][1][0] // 256 * 110
    ple_row = tens3["per_layer_token_embd.weight"][1][0] // 32 * 18
    raw = open(rows_file, "rb").read()
    per_tok = emb_row + 16 * ple_row
    if len(raw) % per_tok:
        raise SystemExit(f"the rows file's {len(raw)} bytes are not whole tokens of {per_tok}")
    n_seq = len(raw) // per_tok
    emb = np.stack([pi.q3k_row(raw[i * emb_row:(i + 1) * emb_row]) for i in range(n_prompt)])
    o = n_seq * emb_row
    ple = np.stack([np.concatenate([pi.iq4nl_row(raw[o + (16 * i + h) * ple_row:o + (16 * i + h + 1) * ple_row])
                                    for h in range(16)]) for i in range(n_prompt)])
    warm = [int(x) for x in labels["warm_passes"][0][3:].split(",")] if labels.get("warm_passes") else []
    warm = list(zip(warm[0::2], warm[1::2]))
    tab = pb.Tables(cap=pb.kpool_pad(pb.N_POOL_MAX))
    for s, n in warm:
        tab.update(s, n)
    gen = {}
    for p in range(n_pass):
        g = pb.pass_inputs(tab, 4 * p, 4)
        g["embeddings"] = emb[4 * p:4 * p + 4].tobytes()
        g["n-gram rows"] = ple[4 * p:4 * p + 4].tobytes()
        if p == n_pass - 1:
            g["sampler's draw"] = pb.sampler_draws(seed, 1)[0].tobytes()
        gen[p] = g
    L = ["; gp10x_chat's input kinds per record: GENERATED by p106/tools/launch_census/chat_inputs.py, do not edit",
         "section .rodata", "align 8"]
    report = {}
    cards = sorted({int(m.group(1)) for x in labels for m in [re.match(r"c(\d+)_pin$", x)] if m})
    for k in cards:
        for px in PX:
            sym = f"{px}{k}"
            if px in "rs":
                if f"{sym}_pinnames" not in labels:
                    raise SystemExit(f"{inc}: no {sym}_pinnames (made by prompt_inputs.py --reply?)")
                L.append(f"%define {sym}_kinds {sym}_pinnames")
                continue
            nin = int(defs[f"{sym.upper()}_NIN"])
            pin = dq(labels[f"{sym}_pin"])
            sizes = [int(pin[3 * e + 2]) for e in range(nin)]
            uses = [0] if px == "c" else (list(range(1, n_pass - 1)) if px == "m" else [n_pass - 1])
            kinds = []
            for e in range(nin):
                vals = []
                for p in uses:
                    nm = labels[f"{sym}_pinname{p * nin + e}"][0]
                    path = re.match(r'db "([^"]*)"', nm).group(1)
                    vals.append(open(os.path.join(snap, path), "rb").read())
                    if len(vals[-1]) != sizes[e]:
                        raise SystemExit(f"{sym}: input {e} of pass {p}: {len(vals[-1])} bytes, the list uploads {sizes[e]}")
                ks = [x for x in KINDS if all(gen[p].get(x) == v for p, v in zip(uses, vals))]
                if len(ks) > 1:
                    raise SystemExit(f"{sym}: input {e} ({sizes[e]} B) is made by {ks}: ambiguous")
                if ks:
                    kinds.append((KINDS.index(ks[0]), None))
                elif all(v == vals[0] for v in vals):
                    kinds.append((K_CONST, vals[0]))
                else:
                    raise SystemExit(f"{sym}: input {e} ({sizes[e]} B) is none the port makes and not the same in "
                                     f"passes {uses}")
                kind = kinds[-1][0]
                name = KINDS[kind] if kind < K_CONST else f"constant {sizes[e]} B ({int.from_bytes(vals[0][:4], 'little')})"
                report.setdefault((px, name), set()).add(k)
            L.append(f"{sym}_kinds:                             ; per input: its kind, its bytes if constant")
            for e, (kind, b) in enumerate(kinds):
                L.append(f"    dq {kind}, {sym}_q{e}" if kind == K_CONST else f"    dq {kind}, 0")
            for e, (kind, b) in enumerate(kinds):
                if kind == K_CONST:
                    L.append(f"{sym}_q{e}: db " + ", ".join(str(x) for x in b))
            L.append("align 8")
    with open(out, "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")
    print(f"{len(cards)} cards, {n_pass} prompt passes of 4: every input of the first, middle and last pass's lists "
          f"has a kind (seed {seed})")
    for (px, name), ks in sorted(report.items()):
        print(f"  {'first middle last'.split()['cml'.index(px)]} pass: {name}: cards {sorted(ks)}")


if __name__ == "__main__":
    main()
