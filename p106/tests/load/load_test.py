#!/usr/bin/env python3
"""gp10x_load_model on nine fake cards against llama.cpp's placement and Miner Llama's buffer layout, with every byte
read back.

  load_test.py <gguf-py folder> <fakerm> <gp10x_load_test> <work folder> [--draft]

--draft (LA40): an MTP draft file instead (one shard, the real draft's 34 names in its file order, smaller): every
tensor on card 8 (gp10x_load_test -d, the loader's LD_DRAFT) at Miner Llama's draft buffer offsets
(census_tensors.draft_layout: its token embeddings, its output head, block 48 in the layer order, the nextn tensors),
every byte read back, every padding (IQ4_NL and Q8_0 with 640-value rows, as the real file's) zeroed by its own copy.

The model, written by Miner Llama's gguf-py in three shards: 48 layers of Flash-Next-named tensors in several types
(some larger than the 256 KiB staging half, so they go in chunks), token_embd and per_layer_token_embd (input layer:
left on the host), output, output_hc_norm and output_screen (output layer). Expected cards: llama.cpp's rule for
-ts 6,6,6,6,5,6,5,6,3 and 48 layers (the output layer on card 8). Expected offsets: Miner Llama's layout, from the
census's reference (p106/tools/launch_census/census_tensors.py: the model code's creation order, 128-byte steps,
quantized rows padded to 512 values), which matched every pointer of a real launch census. The file writes each
layer's tensors in another order than the model code creates them, and some are padded (Q2_0 with 640-value rows).
Every padding must be zeroed by a copy of its own. Exit 1 on any difference.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../tools/launch_census"))
sys.path.insert(0, os.path.join(HERE, "../../tools"))
import census_tensors  # noqa: E402
import gguf_tensors  # noqa: E402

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
    for il in range(48):        # in another order than the model code creates them (hc_attn_up, ssm_norm, down, gate_up)
        add(w, rng, f"blk.{il}.ssm_norm.weight", Q.F32, [128])
        add(w, rng, f"blk.{il}.ffn_gate_up_exps.weight", Q.Q2_0, [2560, 1280, 1 + il % 3])   # 0.7-2.2 MB: chunks
        add(w, rng, f"blk.{il}.hc_attn_up.weight", Q.BF16, [320, 64 + il])
        add(w, rng, f"blk.{il}.ffn_down_exps.weight", Q.Q2_0, [640, 128, 1 + il % 2])       # padded: 640-value rows
    add(w, rng, "output_hc_norm.weight", Q.F32, [10240])
    add(w, rng, "output_screen.weight", Q.F16, [2560, 4])
    add(w, rng, "output.weight", Q.Q6_K, [2560, 96])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# the real draft file's tensors in its file order (p106/docs/tables/flash_next_v5_draft_tensors.tsv), smaller
DRAFT = [("output.weight", Q.Q6_K, [2560, 96]), ("blk.48.nextn.hc_head_down.weight", Q.Q8_0, [1024, 32]),
         ("blk.48.nextn.hc_head_norm.weight", Q.F32, [10240]), ("blk.48.nextn.hc_head_up.weight", Q.Q8_0, [320, 64]),
         ("token_embd.weight", Q.Q8_0, [2560, 64]), ("blk.48.attn_k.weight", Q.Q4_K, [2560, 16]),
         ("blk.48.attn_k_norm.weight", Q.F32, [256]), ("blk.48.attn_output.weight", Q.Q4_K, [6144, 8]),
         ("blk.48.attn_q.weight", Q.Q4_K, [2560, 48]), ("blk.48.attn_q_norm.weight", Q.F32, [256]),
         ("blk.48.attn_v.weight", Q.Q6_K, [2560, 16]), ("blk.48.ffn_down_exps.weight", Q.IQ4_NL, [640, 256, 3]),
         ("blk.48.ffn_down_shexp.weight", Q.Q8_0, [640, 256]), ("blk.48.ffn_gate_exps.weight", Q.Q4_K, [2560, 64, 3]),
         ("blk.48.ffn_gate_inp.weight", Q.F32, [2560, 64]), ("blk.48.ffn_gate_inp_shexp.weight", Q.F32, [2560]),
         ("blk.48.ffn_gate_shexp.weight", Q.Q4_K, [2560, 64]), ("blk.48.ffn_up_exps.weight", Q.Q4_K, [2560, 64, 3]),
         ("blk.48.ffn_up_shexp.weight", Q.Q4_K, [2560, 64]), ("blk.48.hc_attn_down.weight", Q.Q8_0, [1024, 32]),
         ("blk.48.hc_attn_inject.weight", Q.Q8_0, [10240, 4]), ("blk.48.hc_attn_norm.weight", Q.F32, [10240]),
         ("blk.48.hc_attn_up.weight", Q.Q8_0, [320, 64]), ("blk.48.hc_ffn_down.weight", Q.Q8_0, [1024, 32]),
         ("blk.48.hc_ffn_inject.weight", Q.Q8_0, [10240, 4]), ("blk.48.hc_ffn_norm.weight", Q.F32, [10240]),
         ("blk.48.hc_ffn_up.weight", Q.Q8_0, [320, 64]), ("blk.48.indexer.k_norm.weight", Q.F32, [128]),
         ("blk.48.indexer.k_proj.weight", Q.Q8_0, [2560, 128]), ("blk.48.indexer.q_norm.weight", Q.F32, [128]),
         ("blk.48.indexer.q_proj.weight", Q.Q8_0, [2560, 64]), ("blk.48.nextn.eh_proj.weight", Q.Q8_0, [5120, 64]),
         ("blk.48.nextn.enorm.weight", Q.F32, [2560]), ("blk.48.nextn.hnorm.weight", Q.F32, [10240])]


def build_draft(path, rng):
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 49)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    for name, qtype, ne in DRAFT:
        add(w, rng, name, qtype, ne)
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
    draft = "--draft" in sys.argv[5:]
    os.makedirs(work, exist_ok=True)
    if draft:
        build_draft(os.path.join(work, "d.gguf"), random.Random(4040))
        shards = ["d.gguf"]
    else:
        build(os.path.join(work, "m.gguf"), random.Random(5106))
        shards = sorted(f for f in os.listdir(work) if f.startswith("m-") and f.endswith(".gguf"))
    env = dict(os.environ, FAKERM_CARDS="9")
    p = subprocess.run([fakerm, os.path.join(work, "log.jsonl"), prog, os.path.join(work, shards[0])] +
                       (["-d"] if draft else []), capture_output=True, text=True, env=env)
    lines = p.stdout.splitlines()
    rows = [l.split() for l in lines if l.startswith("T ")]
    bad = [r for r in rows if len(r) != 5 or r[4] != "ok" or
           int(r[2]) != (len(TS) - 1 if draft else expected_card(r[1]))]
    tens = {}
    for path in [os.path.join(work, f) for f in shards]:
        for _, name, _, tname, dims, _, nb in gguf_tensors.tensors(path, gguf_tensors.types(
                os.path.join(HERE, "../../../00-engine/kernels/sm61/ggml_types.inc")))[0]:
            tens[name] = {"type": tname, "dims": dims, "bytes": nb}
    if draft:
        want = {n: (len(TS) - 1, off, size) for off, size, n in census_tensors.draft_layout(tens)}
    else:
        want = {n: (c, off, size) for c, r in census_tensors.layout(tens, TS).items() for off, size, n in r}
    moved = [r for r in rows if r[2] != "-1" and (r[1] not in want or int(r[3]) != want[r[1]][1])]
    bad += moved
    # each padded tensor: one copy of exactly its padding to the byte after its end, on its card
    pads = {}
    for n, (c, off, size) in want.items():
        t = tens[n]
        blk = gguf.GGML_QUANT_SIZES[Q[t["type"]]]
        if blk[0] > 1 and t["dims"][0] % 512:
            pads[n] = (c, off + t["bytes"], (512 - t["dims"][0] % 512) // blk[0] * blk[1])
    copies = {}
    for l in open(os.path.join(work, "log.jsonl")):
        if '"ev":"copy"' in l:
            e = __import__("json").loads(l)
            copies.setdefault(e["card"], []).append((e["dst"], e["bytes"]))
    # each card's base: the address that puts the most copies' destinations on its tensors' starts
    base = {}
    for c in copies:
        starts = {off for n, (cc, off, size) in want.items() if cc == c}
        if starts:
            cand = {d - o for d, _ in copies[c][:64] for o in starts}
            base[c] = max(cand, key=lambda b: sum(1 for d, _ in copies[c] if d - b in starts))
    padded = sum(1 for n, (c, end, nb) in pads.items() if c in base and (base[c] + end, nb) in set(copies[c]))
    per = {}
    for r in rows:
        per[int(r[2])] = per.get(int(r[2]), 0) + 1
    summary = [l for l in lines if l.startswith("loaded ")]
    viol = sum(1 for l in open(os.path.join(work, "log.jsonl")) if '"violation"' in l)
    ok = p.returncode == 0 and len(rows) == len(tens) and not bad and summary and viol == 0 and padded == len(pads) > 0
    if draft:
        kept = "target bases kept" in lines
        print(f"the target's bases (g_ld_base) after the draft's load: {'kept' if kept else 'CHANGED'}")
        ok = ok and kept
    print(f"{len(shards)} shards; {len(rows)} tensors; per card (-1 = host): {dict(sorted(per.items()))}")
    print(summary[0] if summary else "no summary: " + p.stdout[-300:] + p.stderr[-300:])
    print(f"fake driver violations: {viol}; tensors on another card or offset, or differing: {len(bad)} {bad[:3]}")
    print(f"padded tensors (Miner Llama's layout): {len(pads)}; each with a copy of its padding's size: {padded}")
    print("load_test: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
