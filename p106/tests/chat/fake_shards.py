#!/usr/bin/env python3
"""Shards 1 and 3 of Flash-Next for the desk (LA87): sparse files with only the bytes gp10x_chat reads for one census
run's tokens, at the offsets of the real files. Shard 1: its header (the first bytes of the real shard, which hold
the tokenizer and the chat template) and the rows of token_embd for the prompt's and the reply's tokens; shard 3:
its first bytes and the rows of per_layer_token_embd those tokens' n-gram rows name. The rows come from the rows file
fetch_rows.py made on the rig from the real shards (prompt_inputs.py reads the same file). Everything else reads as
zeros, so a row the port fetches for another id comes back zero and the inputs check fails.

  fake_shards.py <shard 1 head> <shard 3 head> <rows file> <prompt_tokens.json> <reply ids json> <out dir>

Writes <out dir>/flashnext-00001-of-00003.gguf and flashnext-00003-of-00003.gguf (gp10x_chat names the third from the
first).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import pass_inputs as pi  # noqa: E402


def main():
    head1, head3, rows_file, ptok, rids, out = sys.argv[1:7]
    ids = lambda p: [t["id"] if isinstance(t, dict) else t for t in json.load(open(p))["tokens"]]  # noqa: E731
    kv, tens, data1 = pi.meta(head1)
    _, tens3, data3 = pi.meta(head3)
    emb_off = data1 + tens["token_embd.weight"][2]
    ple_off = data3 + tens3["per_layer_token_embd.weight"][2]
    emb_row = tens["token_embd.weight"][1][0] // 256 * 110
    ple_row = tens3["per_layer_token_embd.weight"][1][0] // 32 * 18
    raw = open(rows_file, "rb").read()
    n_seq = len(raw) // (emb_row + 16 * ple_row)
    seq = (ids(ptok) + ids(rids))[:n_seq]
    if len(seq) != n_seq or len(raw) != n_seq * (emb_row + 16 * ple_row):
        raise SystemExit(f"the rows file holds {n_seq} tokens' rows, the run has {len(seq)} tokens")
    os.makedirs(out, exist_ok=True)
    s1, s3 = os.path.join(out, "flashnext-00001-of-00003.gguf"), os.path.join(out, "flashnext-00003-of-00003.gguf")
    with open(s1, "wb") as f:
        f.write(open(head1, "rb").read())
        for i, t in enumerate(seq):
            f.seek(emb_off + t * emb_row)
            f.write(raw[i * emb_row:(i + 1) * emb_row])
    o = n_seq * emb_row
    with open(s3, "wb") as f:
        f.write(open(head3, "rb").read())
        for rs in pi.ngram_rows(seq, kv):
            for r in rs:
                f.seek(ple_off + r * ple_row)
                f.write(raw[o:o + ple_row])
                o += ple_row
    print(f"{n_seq} tokens' rows placed: token_embd at {emb_off} + id * {emb_row} in shard 1, per_layer_token_embd at "
          f"{ple_off} + row * {ple_row} in shard 3 (sparse files)")


if __name__ == "__main__":
    main()
