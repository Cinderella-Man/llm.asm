#!/usr/bin/env python3
"""A census of Miner Llama with the MTP draft (LA40), cut into its passes: the target's passes over the nine cards and
the draft's passes on its card, each step's drafts and acceptances joined to them (LLAMA_SPEC_DUMP).

With the draft, card 8 runs two contexts on two streams besides the clock keep-alive's: the target's (its part of every
target pass, with the hop's receive) and the draft's (mtp-Qwen3.8-Flash-Next-draft.gguf). The draft's passes are told
apart by their first launch, the gather of their token rows (k_get_rows with grid n,5,1: LLAMA_MTP_EMBD_FIRST): a
catch-up writes the draft layer's caches for a target pass's tokens and samples nothing (LLAMA_MTP_KV_ONLY), a
drafting pass is one token through the draft layer and its output head (the shortlisted head, or the full head when the
step's last target token is outside the shortlist) and samples ten candidates. A step of the server: its drafting
passes (3 a step in the preset), the target's verify pass over the last token and the drafts (4 tokens), then the
draft's catch-up over those 4 tokens; the server cuts the rejected positions off and starts the next step at the first
of them.

Per target pass: its tokens (the grid's z of card 0's first k_bin_bcast or op_repeat launch, 10,4,n), its first
position (card 0's positions upload before it), its kind (warm-up, prompt, verify: a pass of the reply) and each card's
list signature (kernel, grid, block, dynamic shared memory of every launch, in order). Per draft pass: its tokens, its
first position (card 8's 16n-byte positions upload before it, on the draft's stream), its kind (warm-up, catch-up,
draft-short, draft-full) and its signature. Per kind and card: the distinct signatures and the parameter fields that
differ between the passes of a signature (census_passes.Layouts), with their values at each pass's position.

  census_draft.py <run folder> <kernel_named.tsv> <kernel_structs.tsv> <out folder>

<run folder>: launches.tsv (LAUNCH_PARAMS=1), uploads/index.tsv (UPLOAD_DIR), prompt_tokens.json, spec_dump.jsonl
(LLAMA_SPEC_DUMP), reply.json. Writes events.tsv (one line a pass), steps.tsv (one line a verify step), fields.tsv
and summary.md. Standard library only.
"""
import bisect
import collections
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from census_passes import Layouts, norm, short  # noqa: E402

KEEPALIVE = "ggml_cuda_keepalive_kernel"


def sig(keys):
    return hashlib.sha1("\n".join("|".join(k) for k in keys).encode()).hexdigest()[:10]


def load(run):
    L = []
    for line in open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        L.append((int(f[0]), int(f[1]), norm(f[3]), f[4], f[5], f[6], f[7], f[8] if len(f) > 8 else ""))
    return L


def uploads(run):
    ups = collections.defaultdict(list)          # card -> [(t, bytes, file)]
    idx = os.path.join(run, "uploads", "index.tsv")
    if os.path.exists(idx):
        for line in open(idx):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 6:
                ups[int(f[2])].append((int(f[1]), int(f[4]), f[5]))
    for c in ups:
        ups[c].sort()
    return ups


def position(run, ups, card, t_lo, t_hi, n):
    """The first position of an n-token pass: the last 16n-byte upload to the card in (t_lo, t_hi) holding the n
    positions for M-RoPE's three sections, then n zeros."""
    u = ups.get(card, [])
    ts = [x[0] for x in u]
    pos = None
    for t, nb, fn in u[bisect.bisect_right(ts, t_lo):bisect.bisect_left(ts, t_hi)]:
        if nb != 16 * n:
            continue
        try:
            v = struct.unpack(f"<{4 * n}i", open(os.path.join(run, "uploads", fn), "rb").read())
        except Exception:
            continue
        rng = list(range(v[0], v[0] + n))
        if list(v[:n]) == rng and list(v[n:2 * n]) == rng and list(v[2 * n:3 * n]) == rng and not any(v[3 * n:]):
            pos = v[0]
    return pos


def main():
    run, named, structs, outdir = sys.argv[1:5]
    os.makedirs(outdir, exist_ok=True)
    lay = Layouts(named, structs)
    L = load(run)
    ups = uploads(run)

    # streams: the keep-alive's (only its kernel), the target's (cards 0-7 and card 8's with the hop's receive), the
    # draft's (card 8's other)
    names = collections.defaultdict(set)
    for l in L:
        names[(l[1], l[6])].add(short(l[2]))
    role = {}
    for k, ns in names.items():
        if ns == {KEEPALIVE}:
            role[k] = "K"
        elif k[0] < 8 or "k_hop_mb_recv" in ns:
            role[k] = "T"
        else:
            role[k] = "D"
    # runs of one stream with no other non-keep-alive launch between
    segs = []
    for i, l in enumerate(L):
        k = (l[1], l[6])
        if role[k] == "K":
            continue
        if segs and segs[-1][0] == k:
            segs[-1][1].append(i)
        else:
            segs.append([k, [i]])

    # target passes: card 0's segment starts one; draft passes: the draft's segments cut at each token-row gather
    events = []                                  # dicts
    cur = None
    for k, idxs in segs:
        card, r = k[0], role[k]
        if r == "T":
            if card == 0 or cur is None:
                n = None
                for i in idxs[:60]:
                    s = short(L[i][2])
                    if s.startswith(("k_bin_bcast", "op_repeat")) and L[i][3].startswith("10,4,"):
                        n = int(L[i][3].split(",")[2])
                        break
                cur = {"who": "T", "n": n, "cards": collections.defaultdict(list), "t": L[idxs[0]][0]}
                events.append(cur)
            cur["cards"][card] += idxs
        else:
            starts = [j for j, i in enumerate(idxs) if short(L[i][2]) == "k_get_rows" and L[i][3].endswith(",5,1")]
            if not starts or starts[0] != 0:
                starts = [0] + starts
            for a, b in zip(starts, starts[1:] + [len(idxs)]):
                part = idxs[a:b]
                n = int(L[part[0]][3].split(",")[0]) if short(L[part[0]][2]) == "k_get_rows" else None
                events.append({"who": "D", "n": n, "cards": {8: part}, "t": L[part[0]][0]})

    # positions and kinds
    try:
        n_prompt = len(json.load(open(os.path.join(run, "prompt_tokens.json")))["tokens"])
    except Exception:
        n_prompt = None
    prev_end = {}
    for e in events:
        c0 = 0 if e["who"] == "T" else 8
        first = L[e["cards"][c0][0]][0] if e["cards"].get(c0) else e["t"]
        lo = prev_end.get((e["who"], c0), -1)
        e["s"] = position(run, ups, c0, lo, first, e["n"]) if e["n"] else None
        prev_end[(e["who"], c0)] = L[e["cards"][c0][-1]][0] if e["cards"].get(c0) else first
        names_ = [short(L[i][2]) for i in e["cards"].get(8, [])]
        if e["who"] == "D":
            if "top_k_radix_init" in names_ or "k_argsort_f32_i32" in names_ and e["n"] == 1 and len(names_) > 100:
                e["kind"] = "draft"
            else:
                e["kind"] = "catch-up"
        e["sig"] = {c: sig([L[i][2:6] for i in idxs]) for c, idxs in e["cards"].items()}
    # the prompt's first pass: the last target pass at position 0 (the server's warm-up passes are at 0 too)
    first_prompt = max((k for k, e in enumerate(events) if e["who"] == "T" and e["s"] == 0), default=None)
    for k, e in enumerate(events):
        if e["who"] == "T":
            if first_prompt is None or k < first_prompt:
                e["kind"] = "warm-up"
            elif n_prompt is not None and e["s"] is not None and e["s"] + (e["n"] or 0) <= n_prompt:
                e["kind"] = "prompt"
            else:
                e["kind"] = "verify" if e["n"] and e["n"] > 1 else "reply1"
        elif first_prompt is None or k < first_prompt:
            e["kind"] = "warm-up"
    # draft passes: the drafting passes' head: the shortlisted or the full head, by their launch count's mode
    dl = collections.Counter(len(e["cards"][8]) for e in events if e.get("kind") == "draft")
    if dl:
        common = dl.most_common(1)[0][0]
        for e in events:
            if e.get("kind") == "draft":
                e["kind"] = "draft-short" if len(e["cards"][8]) == common else "draft-other"
    # prompt passes: the first, the last of each call (the server's -b cut shows as the next pass's position), others
    for k, e in enumerate(events):
        if e.get("kind") == "prompt":
            e["kind"] = "prompt-first" if e["s"] == 0 else ("prompt-last" if e["s"] + e["n"] == n_prompt else "prompt")

    # the steps (LLAMA_SPEC_DUMP) joined to the verify passes (by position) and the draft passes around them
    steps = []
    p = os.path.join(run, "spec_dump.jsonl")
    if os.path.exists(p):
        for line in open(p):
            steps.append(json.loads(line))
    verify = {e["s"]: k for k, e in enumerate(events) if e.get("kind") == "verify"}

    with open(os.path.join(outdir, "events.tsv"), "w") as f:
        f.write("event\tt_ms\twho\tkind\ttokens\tfirst_pos\tlaunches_by_card\tsignature_by_card\n")
        for k, e in enumerate(events):
            cards = sorted(e["cards"])
            f.write(f"{k}\t{e['t'] / 1e6:.3f}\t{e['who']}\t{e['kind']}\t{e['n']}\t{e['s']}\t"
                    + ",".join(f"{c}:{len(e['cards'][c])}" for c in cards) + "\t"
                    + ",".join(f"{c}:{e['sig'][c]}" for c in cards) + "\n")
    with open(os.path.join(outdir, "steps.tsv"), "w") as f:
        f.write("step\tpos\tverify\tlast\tdraft\tsampled\tn_acc\tverify_event\tdraft_events\tcatchup_event\thead\n")
        for st in steps:
            v = verify.get(st["pos"])
            de, ce = [], None
            if v is not None:
                j = v - 1
                while j >= 0 and events[j]["who"] == "D" and events[j]["kind"].startswith("draft"):
                    de.insert(0, j)
                    j -= 1
                if v + 1 < len(events) and events[v + 1]["who"] == "D" and events[v + 1]["kind"] == "catch-up":
                    ce = v + 1
            heads = ",".join(events[j]["kind"].split("-")[1] for j in de)
            f.write(f"{st['step']}\t{st['pos']}\t{st['verify']}\t{st['last']}\t{json.dumps(st['draft'])}\t"
                    f"{json.dumps(st['sampled'])}\t{st['n_acc']}\t{v}\t{','.join(map(str, de))}\t{ce}\t{heads}\n")

    # per kind and card: the signatures, and the fields that move between the passes of a signature
    groups = collections.defaultdict(list)       # (who, kind, n, card, sig) -> [event]
    for k, e in enumerate(events):
        for c in e["cards"]:
            groups[(e["who"], e["kind"], e["n"], c, e["sig"][c])].append(k)
    fields = collections.defaultdict(lambda: collections.defaultdict(list))   # group -> label -> [(pos, value)]
    for g, ks in groups.items():
        _, _, _, c, _ = g
        base = events[ks[0]]["cards"][c]
        for k in ks[1:]:
            other = events[k]["cards"][c]
            for i0, i1 in zip(base, other):
                a, b = L[i0][7], L[i1][7]
                if a == b:
                    continue
                for lab, typ, _, new in lay.diff(L[i1][2], bytes.fromhex(a), bytes.fromhex(b)):
                    fields[g][f"{short(L[i1][2])}.{lab}"].append((events[k]["s"], new))
    with open(os.path.join(outdir, "fields.tsv"), "w") as f:
        f.write("who\tkind\ttokens\tcard\tsignature\tpasses\tfield\tdiffers_in\tfirst_values\n")
        for g in sorted(groups, key=lambda g: (g[0], g[1], str(g[2]), g[3], g[4])):
            for lab, vals in sorted(fields[g].items()):
                f.write("\t".join(map(str, g)) + f"\t{len(groups[g])}\t{lab}\t{len(vals)}\t"
                        + " ".join(f"{s}:{v}" for s, v in vals[:6]) + "\n")
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        kinds = collections.Counter((e["who"], e["kind"], e["n"]) for e in events)
        f.write(f"# {os.path.basename(run.rstrip('/'))}: {len(L)} launches, {len(events)} passes, {len(steps)} steps\n\n")
        f.write("| who | kind | tokens | passes | launches a pass by card | signatures by card |\n|---|---|---|---|---|---|\n")
        for (who, kind, n), cnt in sorted(kinds.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]))):
            evs = [e for e in events if (e["who"], e["kind"], e["n"]) == (who, kind, n)]
            cards = sorted({c for e in evs for c in e["cards"]})
            launches = " ".join(f"{c}:" + "/".join(sorted({str(len(e["cards"][c])) for e in evs if c in e["cards"]}))
                                for c in cards)
            sigs = " ".join(f"{c}:{len({e['sig'][c] for e in evs if c in e['sig']})}" for c in cards)
            f.write(f"| {who} | {kind} | {n} | {cnt} | {launches} | {sigs} |\n")
        if steps:
            acc = sum(s["n_acc"] for s in steps)
            nd = sum(len(s["draft"]) for s in steps)
            f.write(f"\nSteps: {len(steps)}, drafted {nd}, accepted {acc} ({acc / max(nd, 1):.4f}); "
                    f"accepted per step: {dict(sorted(collections.Counter(s['n_acc'] for s in steps).items()))}\n")
        f.write("\nFields that move inside one signature (kind, card: field, passes where it differs):\n\n")
        for g in sorted(groups, key=lambda g: (g[0], g[1], str(g[2]), g[3], g[4])):
            if fields[g]:
                labs = ", ".join(f"{lab} ({len(v)})" for lab, v in sorted(fields[g].items()))
                f.write(f"- {g[0]} {g[1]} n={g[2]} card {g[3]} sig {g[4]} ({len(groups[g])} passes): {labs}\n")
    print(open(os.path.join(outdir, "summary.md")).read()[:6000])


if __name__ == "__main__":
    main()
