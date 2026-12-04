#!/usr/bin/env python3
"""LA90 step 2: the rows of the GGUF shards the reply test reads at run time, for own_load --rows (p106/own/, docs
own_program.md "Step 2"). After the switch there is no disk driver yet (LA91), so what the reply reads must be in RAM:
for each reply pass the fed token's row of token_embd (shard 1) and its 16 n-gram rows of per_layer_token_embd
(shard 3), from the token and its two predecessors (gp10x_ple_rows, gp10x_ple.asm). The reply passes feed Miner
Llama's reply tokens 1 to N_REPLY (the last token is drawn, never fed); if the port drew another token, its rows would
not be in RAM and the reply test would stop with "the reply's input code failed" (the layer answers -EIO).

  handover_rows.py <prompt_inputs.inc> <shard 1 path> <shard 3 path> [--check <ple harness>] [--draft <file>] > rows.txt

Reads the build's prompt_inputs.inc (EMB_OFF, EMB_ROW, PLE_OFF, PLE_ROW, PLE_NGRAM_N, N_REPLY, seq_prompt, ml_reply,
ple_rec). Writes "<path> <offset> <bytes>  # what" lines. --check runs p106/tests/ple/ple_harness (built by
check_ple.sh's commands) on the same tokens and stops if a row id differs from this script's. --draft <file> (LA91)
also writes own_load's --disk-draft file: "context" (the prompt's last n_gram - 1 tokens) and "feed" (the tokens the
reply passes feed, Miner Llama's reply 1 to N_REPLY), so own.bin asks for each next token's n-gram rows ahead.
"""
import re
import struct
import subprocess
import sys

MASK = (1 << 64) - 1


def parse_inc(path):
    text = open(path, encoding="utf-8").read()
    defs = {m.group(1): int(m.group(2)) for m in re.finditer(r"^%define (\w+) (-?\d+)", text, re.M)}

    def block(label):
        m = re.search(r"^" + label + r":[^\n]*\n((?:\s+d[dq] [^\n]*\n)+)", text, re.M)
        if not m:
            raise SystemExit(f"{path}: no {label}")
        rows = []
        for line in m.group(1).splitlines():
            kind, vals = line.split(None, 1)
            rows.append((kind, [int(v) for v in vals.split(";")[0].split(",")]))
        return rows

    seq = [v for _, vs in block("seq_prompt") for v in vs]
    ml = [v for _, vs in block("ml_reply") for v in vs]
    rec = block("ple_rec")
    head, mult, offs, voc = rec[0][1], rec[1][1], rec[2][1], rec[3][1]
    return defs, seq, ml, (head[0], head[1], head[2], mult, offs, voc)


def ple_rows(tok, preds, rec):
    """gp10x_ple_rows: preds oldest first; a missing predecessor or EOS cuts the context there."""
    ng, per, eos, mult, offs, voc = rec
    ctx, cut = [tok], False
    for s in range(1, ng):
        v = -1 if cut else preds[ng - 1 - s]
        if v < 0 or v == eos:
            cut = True
        ctx.append(eos if cut else v)
    out = []
    for n in range(2, ng + 1):
        mixed = 0
        for i in range(n):
            mixed ^= (ctx[i] * mult[i]) & MASK
        for g in range(per):
            h = (n - 2) * per + g
            out.append(((mixed % voc[h]) + offs[h]) & 0xffffffff)
    return out


def main():
    args = sys.argv[1:]
    harness = None
    draft = None
    if "--draft" in args:
        i = args.index("--draft")
        draft = args[i + 1]
        del args[i:i + 2]
    if "--check" in args:
        i = args.index("--check")
        harness = args[i + 1]
        del args[i:i + 2]
    if len(args) != 3:
        raise SystemExit(__doc__)
    inc, shard1, shard3 = args
    d, seq, ml, rec = parse_inc(inc)
    ng = d["PLE_NGRAM_N"]
    if ng != rec[0] or d["PLE_NROWS"] != (ng - 1) * rec[1]:
        raise SystemExit("the n-gram record does not match PLE_NGRAM_N / PLE_NROWS")
    tseq = seq + ml
    n_prompt, n_reply = d["N_PROMPT"], d["N_REPLY"]
    if len(seq) != n_prompt or len(ml) < n_reply:
        raise SystemExit("seq_prompt / ml_reply sizes")
    lines, feeds = [], []
    for k in range(1, n_reply + 1):
        pos = n_prompt - 1 + k
        tok, preds = tseq[pos], tseq[pos - (ng - 1):pos]
        feeds.append((tok, preds))
        lines.append(f"{shard1} {d['EMB_OFF'] + tok * d['EMB_ROW']} {d['EMB_ROW']}  # reply pass {k}: token {tok}'s "
                     "row of token_embd")
        for j, r in enumerate(ple_rows(tok, preds, rec)):
            lines.append(f"{shard3} {d['PLE_OFF'] + r * d['PLE_ROW']} {d['PLE_ROW']}  # reply pass {k}: n-gram row "
                         f"{j} ({r}) of per_layer_token_embd")
    if harness:
        mult = rec[3] + [0] * (8 - len(rec[3]))
        hp = struct.pack("<IIII", rec[0], rec[1], rec[2], 0) + struct.pack("<8Q", *mult) + \
            struct.pack("<64I", *rec[4]) + struct.pack("<64I", *rec[5])
        data = b"".join(hp + struct.pack(f"<i{ng - 1}i", tok, *preds) for tok, preds in feeds)
        got = subprocess.run([harness], input=data, capture_output=True, check=True).stdout
        want = b"".join(struct.pack(f"<{(ng - 1) * rec[1]}I", *ple_rows(t, p, rec)) for t, p in feeds)
        if got != want:
            raise SystemExit("handover_rows: the harness's rows differ from this script's")
        print(f"handover_rows: {len(feeds)} tokens' n-gram rows as gp10x_ple_rows gives them", file=sys.stderr)
    if draft:
        ctx = tseq[n_prompt - (ng - 1):n_prompt]
        with open(draft, "w") as f:
            f.write("context " + " ".join(map(str, ctx)) + "\nfeed " + " ".join(str(t) for t, _ in feeds) + "\n")
    print(f"# handover_rows.py {inc}: {n_reply} reply passes, {len(lines)} rows")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
