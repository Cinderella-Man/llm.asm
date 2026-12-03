#!/usr/bin/env python3
"""gp10x_load_model on nine fake cards against llama.cpp's placement, with every byte read back.

  load_test.py <gguf-py folder> <fakerm> <gp10x_load_test> <work folder>

The model, written by Miner Llama's gguf-py in three shards: 48 layers of Flash-Next-named tensors in several types
(some larger than the 256 KiB staging half, so they go in chunks), token_embd and per_layer_token_embd (input layer:
left on the host), output, output_hc_norm and output_screen (output layer). Expected cards: llama.cpp's rule for
-ts 6,6,6,6,5,6,5,6,3 and 48 layers (the output layer on card 8). Exit 1 on any difference.
"""
import os
import random
import re
import subprocess
import sys
import types

sys.path.insert(0, sys.argv[1])
sys.modules.setdefault("yaml", types.ModuleType("yaml"))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402

TS = [6, 6, 6, 6, 5, 6, 5, 6, 3]


def add(w, rng, name, qtype, ne):
    blk, tsz = gguf.GGML_QUANT_SIZES[qtype]
    shape = list(reversed(ne[1:])) + [ne[0] // blk * tsz]
    w.add_tensor(name, np.frombuffer(rng.randbytes(int(np.prod(shape))), dtype=np.uint8).reshape(shape), raw_dtype=qtype)


def build(path, rng):
    w = gguf.GGUFWriter(path, "qwen4exp", split_max_tensors=60)
    w.add_uint32("qwen4exp.block_count", 48)
    # the n-gram table's hash constants (Flash-Next's shape, small heads: every row inside the 64-row table), so the
    # kit's table_reads step can run on this model too
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 8)
    w.add_uint32("qwen4exp.ple.eos_token_id", 248044)
    w.add_key_value("qwen4exp.ple.layer_multipliers", [rng.getrandbits(64) for _ in range(3)],
                    gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", [4 * h for h in range(16)],
                    gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", [3] * 16,
                    gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    add(w, rng, "token_embd.weight", Q.Q3_K, [2560, 32])
    add(w, rng, "per_layer_token_embd.weight", Q.IQ4_NL, [160, 64])
    for il in range(48):
        add(w, rng, f"blk.{il}.attn_norm.weight", Q.F32, [2560])
        add(w, rng, f"blk.{il}.ffn_gate_up_exps.weight", Q.Q2_0, [2560, 1280, 1 + il % 3])   # 0.7-2.2 MB: chunks
        add(w, rng, f"blk.{il}.hc_attn_up.weight", Q.BF16, [320, 64 + il])
    add(w, rng, "output_hc_norm.weight", Q.F32, [10240])
    add(w, rng, "output_screen.weight", Q.F16, [2560, 4])
    add(w, rng, "output.weight", Q.Q6_K, [2560, 96])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def expected_card(name):
    cum = np.cumsum(np.array(TS, dtype=np.float32), dtype=np.float32)
    pts = (cum / np.float32(cum[-1])).astype(np.float32)

    def layer_card(il):
        x = np.float32(il) / np.float32(49)
        return int(np.searchsorted(pts, x, side="right"))
    m = re.match(r"blk\.(\d+)\.", name)
    if m:
        return layer_card(int(m.group(1)))
    if name.startswith("output"):
        return layer_card(48)
    return -1


def main():
    if sys.argv[2] == "--build-only":           # load_test.py <gguf-py> --build-only <folder>: just write the model
        os.makedirs(sys.argv[3], exist_ok=True)
        build(os.path.join(sys.argv[3], "m.gguf"), random.Random(5106))
        print(sorted(f for f in os.listdir(sys.argv[3]) if f.endswith(".gguf"))[0])
        return 0
    gpy, fakerm, prog, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    build(os.path.join(work, "m.gguf"), random.Random(5106))
    shards = sorted(f for f in os.listdir(work) if f.startswith("m-") and f.endswith(".gguf"))
    env = dict(os.environ, FAKERM_CARDS="9")
    p = subprocess.run([fakerm, os.path.join(work, "log.jsonl"), prog, os.path.join(work, shards[0])],
                       capture_output=True, text=True, env=env)
    lines = p.stdout.splitlines()
    rows = [l.split() for l in lines if l.startswith("T ")]
    bad = [r for r in rows if r[3] != "ok" or int(r[2]) != expected_card(r[1])]
    per = {}
    for r in rows:
        per[int(r[2])] = per.get(int(r[2]), 0) + 1
    summary = [l for l in lines if l.startswith("loaded ")]
    viol = sum(1 for l in open(os.path.join(work, "log.jsonl")) if '"violation"' in l)
    ok = p.returncode == 0 and len(rows) == 149 and not bad and summary and viol == 0
    print(f"{len(shards)} shards; {len(rows)} tensors; per card (-1 = host): {dict(sorted(per.items()))}")
    print(summary[0] if summary else "no summary: " + p.stdout[-300:] + p.stderr[-300:])
    print(f"fake driver violations: {viol}; tensors on another card than llama.cpp's rule or differing: {len(bad)} "
          f"{bad[:3]}")
    print("load_test: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
