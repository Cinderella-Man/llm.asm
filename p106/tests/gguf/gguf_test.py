#!/usr/bin/env python3
"""gguf_p106.asm (through gguf_list) against Miner Llama's own gguf-py reader, on GGUF models written by its writer.

  gguf_test.py <gguf-py folder> <gguf_list binary> <work folder>

Model A is shaped like the Swift Flash-Next file: three shards ("-00001-of-00003.gguf" ...) written by gguf-py's
splitting writer, Flash-Next's metadata keys with their value types (strings, u32, f32, i32/bool/u64/string arrays,
the split keys), and tensors with Flash-Next's names in every type the Swift file uses (Q2_0, BF16, F32, F16, Q4_0,
Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS), 1 to 4 dimensions, random bytes. Model B is one file with
general.alignment = 64 and every scalar value type. A third and fourth run are negative controls: a shard missing,
and a shard whose split.no is wrong; the reader must refuse both. Exit 1 on any difference.
"""
import os
import random
import struct
import subprocess
import sys
import types

sys.path.insert(0, sys.argv[1])
sys.modules.setdefault("yaml", types.ModuleType("yaml"))
import numpy as np  # noqa: E402
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q, GGUFValueType as V  # noqa: E402

TYPES = [Q.Q2_0, Q.BF16, Q.F32, Q.F16, Q.Q4_0, Q.Q5_0, Q.Q8_0, Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.IQ4_NL, Q.IQ4_XS]


def add_tensor(w, rng, name, qtype, ne):
    """A tensor of ggml shape ne (ne0 first) and type qtype with random bytes."""
    blk, tsz = gguf.GGML_QUANT_SIZES[qtype]
    row = ne[0] // blk * tsz
    shape = list(reversed(ne[1:])) + [row]          # numpy order, bytes in the last axis
    data = np.frombuffer(rng.randbytes(int(np.prod(shape))), dtype=np.uint8).reshape(shape)
    w.add_tensor(name, data, raw_dtype=qtype)


def model_a(path, rng):
    w = gguf.GGUFWriter(path, "qwen4exp", split_max_tensors=20)
    w.add_string("general.type", "model")
    w.add_int32("general.sampling.top_k", 20)
    w.add_float32("general.sampling.top_p", 0.95)
    w.add_float32("general.sampling.temp", 1.0)
    w.add_string("general.name", "Swift Flash Next")
    w.add_array("general.tags", ["qwen3_8", "moe", "reasoning"])
    w.add_uint32("qwen4exp.block_count", 48)
    w.add_uint32("qwen4exp.context_length", 262144)
    w.add_uint32("qwen4exp.embedding_length", 2560)
    w.add_array("qwen4exp.rope.dimension_sections", [11, 11, 10, 0])
    w.add_float32("qwen4exp.rope.freq_base", 10000000.0)
    w.add_uint32("qwen4exp.expert_count", 512)
    w.add_array("qwen4exp.attention.recurrent_layers", [i % 4 != 3 for i in range(48)])
    w.add_array("qwen4exp.attention.compress_ratios", [4 if i % 4 == 3 else 0 for i in range(48)])
    w.add_key_value("qwen4exp.ple.layer_multipliers", [23703573157769, 20109073645365, 8052], V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", [20000003 * i for i in range(16)], V.ARRAY, sub_type=V.UINT64)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(300)])
    w.add_array("tokenizer.ggml.token_type", [1] * 300)
    w.add_uint32("tokenizer.ggml.eos_token_id", 248046)
    w.add_uint32("general.file_type", 41)
    k = 0
    add_tensor(w, rng, "token_embd.weight", Q.BF16, [2560, 64])
    for il in range(5):
        for nm, t, ne in [("attn_norm", Q.F32, [2560]), ("hc_attn_up", Q.F16, [320, 10240]),
                          ("attn_qkv", Q.Q3_K, [2560, 96]), ("ssm_out", Q.Q4_K, [512, 64]),
                          ("ffn_gate_up_exps", Q.Q2_0, [2560, 1280, 4]), ("ffn_down_exps", Q.Q2_0, [640, 2560, 4]),
                          ("ffn_down_shexp", TYPES[4 + (il + k) % 9], [2560, 16]), ("hc_ffn_down", Q.Q8_0, [10240, 4]),
                          ("indexer_k", Q.IQ4_NL, [2560, 8, 1, 2]), ("attn_out", Q.IQ4_XS, [6144, 16])]:
            add_tensor(w, rng, f"blk.{il}.{nm}.weight", t, ne)
            k += 1
    add_tensor(w, rng, "per_layer_tok_embd.weight", Q.IQ4_NL, [160, 32])
    add_tensor(w, rng, "output.weight", Q.Q6_K, [2560, 48])
    add_tensor(w, rng, "output_norm.weight", Q.F32, [2560])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def model_b(path, rng):
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_uint32("general.alignment", 64)
    for name, vt, val in [("t.u8", V.UINT8, 200), ("t.i8", V.INT8, -5), ("t.u16", V.UINT16, 60000), ("t.i16", V.INT16, -7),
                          ("t.u32", V.UINT32, 4000000000), ("t.i32", V.INT32, -9), ("t.f32", V.FLOAT32, 1.5),
                          ("t.bool", V.BOOL, True), ("t.u64", V.UINT64, 2 ** 63 + 5), ("t.i64", V.INT64, -11),
                          ("t.f64", V.FLOAT64, -2.25), ("t.str", V.STRING, "héllo")]:
        w.add_key_value(name, val, vt)
    for i, t in enumerate(TYPES):
        blk = gguf.GGML_QUANT_SIZES[t][0]
        add_tensor(w, rng, f"t{i}.weight", t, [blk * (1 + i % 3) * (2 if blk < 64 else 1), 3, 2][: 1 + i % 3])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def expected(paths):
    """What gguf_list should print, from gguf-py's GGUFReader over every shard."""
    out = [f"SHARDS {len(paths)}"]
    for si, p in enumerate(paths):
        r = gguf.GGUFReader(p)
        for t in r.tensors:
            ne = [int(x) for x in t.shape] + [1] * (4 - len(t.shape))
            out.append(f"T {t.name} {int(t.tensor_type)} {len(t.shape)} {' '.join(map(str, ne))} {si} "
                       f"{t.data_offset} {t.n_bytes}")
    r = gguf.GGUFReader(paths[0])
    for f in r.fields.values():
        if f.name.startswith("GGUF."):
            continue                                  # the header's own counts, not metadata
        vt = f.types[0]
        if vt == V.STRING:
            val = bytes(f.parts[f.data[0]]).decode("utf-8")
        elif vt == V.ARRAY:
            val = f"A {int(f.types[1])} {len(f.data)}"
        else:
            raw = f.parts[f.data[0]]
            b = raw.tobytes()
            val = str(int.from_bytes(b, "little"))
        out.append(f"K {f.name} {int(vt)} {val}")
    return out


def run(lister, first):
    p = subprocess.run([lister, first], capture_output=True)
    return p.returncode, p.stdout.decode("utf-8", "replace").splitlines()


def main():
    gpy, lister, work = sys.argv[1:4]
    rng = random.Random(20261203)
    fails = []
    os.makedirs(work, exist_ok=True)
    model_a(os.path.join(work, "fn.gguf"), rng)
    shards = sorted(f for f in os.listdir(work) if f.startswith("fn-") and f.endswith(".gguf"))
    paths = [os.path.join(work, f) for f in shards]
    model_b(os.path.join(work, "b.gguf"), rng)
    for label, first, ps in [("model A (Flash-Next-like, %d shards)" % len(paths), paths[0], paths),
                             ("model B (one file, alignment 64, every value type)", os.path.join(work, "b.gguf"),
                              [os.path.join(work, "b.gguf")])]:
        code, got = run(lister, first)
        want = expected(ps)
        nt = sum(1 for x in want if x.startswith("T "))
        nk = sum(1 for x in want if x.startswith("K "))
        same = code == 0 and got == want
        print(f"{'ok  ' if same else 'FAIL'}  {label}: {nt} tensors and {nk} metadata entries "
              f"{'identical to gguf-py' if same else 'differ'}")
        if not same:
            fails.append(label)
            print("   exit", code)
            for a, b in zip(got, want):
                if a != b:
                    print("   got ", a[:150])
                    print("   want", b[:150])
                    break
            print("   lines", len(got), len(want))
    types_seen = sorted({int(x.split()[2]) for x in expected(paths) if x.startswith("T ")})
    print(f"      types in model A: {types_seen}")
    # negative controls: a missing shard, a shard with a wrong split.no
    if len(paths) >= 3:
        os.rename(paths[1], paths[1] + ".away")
        code, _ = run(lister, paths[0])
        os.rename(paths[1] + ".away", paths[1])
        print(f"{'ok  ' if code != 0 else 'FAIL'}  negative control, shard 2 missing: exit {code}")
        if code == 0:
            fails.append("missing shard accepted")
        data = bytearray(open(paths[2], "rb").read())
        key = b"split.no"
        i = data.index(key) + len(key)
        assert struct.unpack_from("<I", data, i)[0] == V.UINT16
        struct.pack_into("<H", data, i + 4, 1)             # shard 3 says it is shard 2
        bad = paths[2] + ".bad"
        open(bad, "wb").write(data)
        os.rename(paths[2], paths[2] + ".good")
        os.rename(bad, paths[2])
        code, _ = run(lister, paths[0])
        os.rename(paths[2], bad)
        os.rename(paths[2] + ".good", paths[2])
        print(f"{'ok  ' if code == 6 else 'FAIL'}  negative control, shard 3's split.no says 1: exit {code}")
        if code != 6:
            fails.append("wrong split.no accepted")
    print("gguf_test: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
