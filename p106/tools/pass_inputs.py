#!/usr/bin/env python3
"""The host's inputs to a Flash-Next pass, computed as Miner Llama computes them (LA54, toward M3; docs/pass_inputs.md),
and checked byte for byte against the uploads a census run saved (launch_log.c with UPLOAD_DIR). A reference for the
port's own host code (desk only: numpy in float32, so every dequantized value rounds as ggml's CPU code rounds it).

  pass_inputs.py <shard 1's first 48 MB> <shard 3's first 8 MB> <prompt_tokens.json> <uploads dir> <rows file>

<rows file>: the raw bytes of the rows the check needs, fetched from the shards by --plan's list:
  pass_inputs.py <head 1> <head 3> <prompt_tokens.json> --plan > plan.tsv     (shard, file offset, bytes per row)
  fetch_rows.py <shard 1> <shard 2> <shard 3> < plan.tsv > rows.bin           (on the machine with the shards)

The model's metadata and token_embd are in shard 1; per_layer_token_embd is shard 3's only tensor.

Computed per prompt token: the token's embedding (token_embd, Q3_K, 2,560 values) and its n-gram rows (16 rows of
per_layer_token_embd, IQ4_NL, 160 values each, by the hash in src/llama-ngram-prefetch.cpp). Each upload of
n_tokens x 10,240 bytes is compared with every slice of the prompt's tokens of that length.
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_tensors import R  # noqa: E402

FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def meta(path):
    """-> (kv dict with numeric arrays, {tensor: (type, dims, offset in its shard's data)}, data start)."""
    r = R(open(path, "rb").read())
    r.take(4)
    r.u32()
    nt, nkv = r.u64(), r.u64()
    kv = {}
    for _ in range(nkv):
        key, t = r.string(), r.u32()
        if t == 9:
            et, n = r.u32(), r.u64()
            if et in SZ:
                kv[key] = [struct.unpack(FMT[et], r.take(SZ[et]))[0] for _ in range(n)]
            else:
                kv[key] = [r.value(et) for _ in range(n)]
        else:
            kv[key] = r.value(t)
    tens = {}
    for _ in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ, off = r.u32(), r.u64()
        tens[name] = (typ, dims, off)
    align = kv.get("general.alignment", 32)
    return kv, tens, (r.p + align - 1) // align * align


def ngram_rows(tokens, kv):
    """-> [16 row ids] per token: the token and its 2 predecessors (an EOS or a missing one cuts the window)."""
    mult = kv["qwen4exp.ple.layer_multipliers"]
    offs = kv["qwen4exp.ple.head_offsets"]
    vocab = kv["qwen4exp.ple.head_vocab_sizes"]
    eos = kv["qwen4exp.ple.eos_token_id"]
    n_gram, per = kv["qwen4exp.ple.ngram_size"], kv["qwen4exp.ple.heads_per_ngram"]
    out = []
    for i, tok in enumerate(tokens):
        ctx, cut = [tok], False
        for s in range(1, n_gram):
            t = tokens[i - s] if (not cut and i - s >= 0) else -1
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        rows = []
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF
            for g in range(per):
                h = (n - 2) * per + g
                rows.append(mixed % vocab[h] + offs[h])
        out.append(rows)
    return out


def f16(b):
    return np.frombuffer(b, dtype="<f2").astype(np.float32)


def q3k_row(raw):
    """ggml's dequantize_row_q3_K for one row (blocks of 110 bytes: hmask 32, qs 64, scales 12, d)."""
    y = []
    for i in range(0, len(raw), 110):
        blk = raw[i:i + 110]
        hm, qs, sc, d = blk[0:32], blk[32:96], blk[96:108], f16(blk[108:110])[0]
        aux = list(struct.unpack("<3I", sc)) + [0]
        tmp = aux[2]
        k1, k2 = 0x03030303, 0x0f0f0f0f
        aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
        aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
        aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4)
        aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
        scales = np.frombuffer(struct.pack("<4I", *[a & 0xFFFFFFFF for a in aux]), dtype=np.int8)
        isc, m, qoff = 0, 1, 0
        for _n in range(2):
            shift = 0
            for _j in range(4):
                for half in (0, 16):
                    dl = np.float32(d * np.float32(int(scales[isc]) - 32))
                    isc += 1
                    for l in range(16):
                        q = (qs[qoff + half + l] >> shift) & 3
                        h = 0 if (hm[half + l] & m) else 4
                        y.append(np.float32(dl * np.float32(q - h)))
                shift += 2
                m <<= 1
            qoff += 32
    return np.array(y, dtype=np.float32)


def iq4nl_row(raw):
    """ggml's dequantize_row_iq4_nl for one row (blocks of 18 bytes: d, then 16 bytes of 4-bit indices)."""
    y = []
    for i in range(0, len(raw), 18):
        d = f16(raw[i:i + 2])[0]
        qs = np.frombuffer(raw[i + 2:i + 18], dtype=np.uint8)
        y.append(d * KV_IQ4NL[qs & 0xF])
        y.append(d * KV_IQ4NL[qs >> 4])
    return np.concatenate(y).astype(np.float32)


def main():
    head1, head3, tok_json = sys.argv[1], sys.argv[2], sys.argv[3]
    kv, tens, data0 = meta(head1)
    _, tens3, data3 = meta(head3)
    tokens = json.load(open(tok_json))["tokens"]
    tokens = [t["id"] if isinstance(t, dict) else t for t in tokens]
    emb_t, emb_dims, emb_off = tens["token_embd.weight"]
    ple_t, ple_dims, ple_off = tens3["per_layer_token_embd.weight"]
    emb_row, ple_row = emb_dims[0] // 256 * 110, ple_dims[0] // 32 * 18
    rows = ngram_rows(tokens, kv)
    if sys.argv[4] == "--plan":
        for t in tokens:
            print(f"1\t{data0 + emb_off + t * emb_row}\t{emb_row}")
        for rs in rows:
            for r in rs:
                print(f"3\t{data3 + ple_off + r * ple_row}\t{ple_row}")
        return
    up_dir, rows_file = sys.argv[4], sys.argv[5]
    raw = open(rows_file, "rb").read()
    o = 0
    emb = []
    for _ in tokens:
        emb.append(q3k_row(raw[o:o + emb_row]))
        o += emb_row
    ple = []
    for rs in rows:
        parts = []
        for _ in rs:
            parts.append(iq4nl_row(raw[o:o + ple_row]))
            o += ple_row
        ple.append(np.concatenate(parts))
    emb, ple = np.stack(emb), np.stack(ple)
    print(f"{len(tokens)} prompt tokens; embeddings {emb.shape}, n-gram rows {ple.shape}")
    width = emb.shape[1] * 4
    for ln in open(os.path.join(up_dir, "index.tsv")):
        f = ln.rstrip("\n").split("\t")
        n = int(f[4])
        if n % width or n // width > len(tokens):
            continue
        k = n // width
        got = np.frombuffer(open(os.path.join(up_dir, f[5]), "rb").read(), dtype=np.float32).reshape(k, -1)
        for name, ref in (("embeddings", emb), ("n-gram rows", ple)):
            for s in range(len(tokens) - k + 1):
                if np.array_equal(got.view(np.uint32), ref[s:s + k].view(np.uint32)):
                    print(f"upload {f[0]} (card {f[2]}, {n} B): {name} of prompt tokens {s} to {s + k - 1}, byte for byte")
                    break


if __name__ == "__main__":
    main()
