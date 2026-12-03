#!/usr/bin/env python3
"""Which tensor every weight pointer of a census points at (LA32). Miner Llama puts each card's weights in one VRAM
buffer: the tensors in the order the model code creates them (src/models/qwen4exp.cpp, load_arch_tensors: per layer
the two hyper-connection mixers, then the token mixer, the per-layer embedding block, the MoE), each at
ggml-cuda's 128-byte alignment and quantized tensors padded to whole 512-value rows (ggml-cuda's
get_alloc_size). This tool rebuilds that layout from the GGUF's tensor table (gguf_tensors.py), finds each card's
buffer base in the census's parameter blocks (launch_log.c with LAUNCH_PARAMS=1) and checks that every pointer into
the buffer lands on a tensor's first byte; then the port can replay a launch's parameter block with its own base.

  census_tensors.py <launches.tsv> <kernel_named.tsv> <tensors.tsv> [--split 6,6,6,6,5,6,5,6,3] [--layout out.tsv]
                    [--card N]

--layout writes card, offset, bytes allocated, tensor, type, base of that run; --card lists one card's tensors with
the kernels that read them. Exits 1 when a pointer into a card's buffer is not at a tensor's start.
"""
import bisect
import collections
import re
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from census_params import fields  # noqa: E402
from census_table import norm  # noqa: E402

# load_arch_tensors' order inside a layer; "@full" and "@recr" names exist only in full-attention or recurrent layers.
# A merged tensor (e.g. hc_attn_down_inject) replaces its two parts where the file has it.
ORDER = ["hc_attn_norm.weight", "hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_attn_down.weight",
         "hc_attn_inject.weight", "hc_ffn_norm.weight", "hc_ffn_up.weight", "hc_ffn_down_inject.weight",
         "hc_ffn_down.weight", "hc_ffn_inject.weight",
         "attn_qkv.weight@full", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
         "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
         "indexer.q_norm.weight", "indexer.k_norm.weight",
         "attn_qkv_gate.weight", "attn_qkv.weight@recr", "attn_gate.weight", "ssm_conv1d.weight", "ssm_dt.bias",
         "ssm_a", "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_norm.weight", "ssm_out.weight",
         "ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight",
         "ple_conv1d.weight",
         "ffn_gate_inp.weight", "ffn_down_exps.weight", "ffn_gate_up_exps.weight", "ffn_gate_exps.weight",
         "ffn_up_exps.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
         "ffn_down_shexp.weight"]
# the output layer's tensors, created before the layers (hc_head_norm/down/up, then output)
OUTPUT = ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"]
HOST = ("token_embd.weight", "per_layer_token_embd.weight")
QUANT = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS",
         "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "MXFP4", "Q2_0"}
ALIGN, ROW_PAD = 128, 512


def blocks():
    out = {}
    inc = __file__.rsplit("/", 3)[0] + "/../00-engine/kernels/sm61/ggml_types.inc"
    for line in open(inc, encoding="utf-8"):
        m = re.match(r"\s*dw (\d+), (\d+)\s*; (\d+)(?: (\S+))?", line)
        if m and m.group(4):
            out[m.group(4)] = (int(m.group(1)), int(m.group(2)))
    return out


def layout(tensors, split):
    """-> {card: [(offset, alloc, name)]}: each card's buffer as Miner Llama allocates it."""
    blk = blocks()
    n_layer = 1 + max(int(m.group(1)) for n in tensors for m in [re.match(r"blk\.(\d+)\.", n)] if m)

    def order(il):
        full = f"blk.{il}.attn_q.weight" in tensors
        out = []
        for o in ORDER:
            base, _, kind = o.partition("@")
            if (kind == "full" and not full) or (kind == "recr" and full):
                continue
            n = f"blk.{il}.{base}"
            if n in tensors and n not in out:
                out.append(n)
        return out

    names, il = {}, 0
    for card, k in enumerate(split):
        names[card] = []
        while k and il < n_layer:
            names[card] += order(il)
            il, k = il + 1, k - 1
    last = len(split) - 1
    # the output layer's other tensors (a name the model code's list lacks) after its four, in file order, as the
    # port's loader does
    other = [n for n in tensors if n.startswith("output") and n not in OUTPUT]
    names[last] = [n for n in OUTPUT if n in tensors] + other + names[last]
    placed = {n for c in names for n in names[c]}
    left = [n for n in tensors if n not in placed and n not in HOST]
    if left:
        raise SystemExit(f"tensors with no place in the layout (a name the order does not know): {left[:8]}")
    out = {}
    for card, ns in names.items():
        off, rows = 0, []
        for n in ns:
            t = tensors[n]
            size = t["bytes"]
            if t["type"] in QUANT and t["dims"][0] % ROW_PAD:
                b, bs = blk[t["type"]]
                size += (ROW_PAD - t["dims"][0] % ROW_PAD) // b * bs
            size = (size + ALIGN - 1) // ALIGN * ALIGN
            rows.append((off, size, n))
            off += size
        out[card] = rows
    return out


NEXTN = ["eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up"]


def draft_layout(tensors):
    """-> [(offset, alloc, name)]: the MTP draft file's buffer on its card (found exact in the census, its base the
    first byte of a cudaMalloc of exactly this size: the draft's own token embeddings, its output head, then each block
    in load_block's order, then the block's nextn tensors)."""
    blk = blocks()
    order = [n for n in ["token_embd.weight"] + OUTPUT if n in tensors]
    for il in sorted({int(m.group(1)) for n in tensors for m in [re.match(r"blk\.(\d+)\.", n)] if m}):
        names = [f"blk.{il}.{o.partition('@')[0]}" for o in ORDER]
        order += [n for i, n in enumerate(names) if n in tensors and n not in names[:i]]
        order += [f"blk.{il}.nextn.{x}.weight" for x in NEXTN if f"blk.{il}.nextn.{x}.weight" in tensors]
    left = [n for n in tensors if n not in order]
    if left:
        raise SystemExit(f"draft tensors with no place in the layout: {left[:8]}")
    rows, off = [], 0
    for n in order:
        t = tensors[n]
        size = t["bytes"]
        if t["type"] in QUANT and t["dims"][0] % ROW_PAD:
            b, bs = blk[t["type"]]
            size += (ROW_PAD - t["dims"][0] % ROW_PAD) // b * bs
        size = (size + ALIGN - 1) // ALIGN * ALIGN
        rows.append((off, size, n))
        off += size
    return rows


def read_tensors(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] != "shard":
            out[f[2]] = {"type": f[4], "dims": [int(x) for x in f[5].split(",")], "bytes": int(f[7])}
    return out


def main():
    log, table, tens = sys.argv[1:4]
    a = sys.argv[4:]
    split = [int(x) for x in (a[a.index("--split") + 1] if "--split" in a else "6,6,6,6,5,6,5,6,3").split(",")]
    show = int(a[a.index("--card") + 1]) if "--card" in a else None
    tensors = {}
    for line in open(tens, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] != "shard":
            tensors[f[2]] = {"type": f[4], "dims": [int(x) for x in f[5].split(",")], "bytes": int(f[7])}
    lay = layout(tensors, split)
    kern = {}
    for line in open(table, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 4:
            kern.setdefault(norm(f[1]), fields(f[3]))
    ptrs = collections.defaultdict(collections.Counter)
    words = collections.defaultdict(set)
    who = collections.defaultdict(collections.Counter)
    for line in open(log, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        raw, card = bytes.fromhex(f[8]), int(f[1])
        for o in range(0, len(raw) - 7, 4):
            words[card].add(struct.unpack("<Q", raw[o:o + 8])[0])
        for name, ty, o, sz in kern.get(norm(f[3]), []):
            if "*" in ty and sz == 8 and o + 8 <= len(raw):
                v = struct.unpack("<Q", raw[o:o + 8])[0]
                if v:
                    ptrs[card][v] += 1
                    who[(card, v)][re.sub(r"^_Z\d+", "", f[3])[:32] + ":" + name] += 1
    if not ptrs:
        print("no parameter blocks in this census: run it with LAUNCH_PARAMS=1")
        sys.exit(2)
    bad, out = 0, []
    for card, rows in sorted(lay.items()):
        starts = {off: n for off, _, n in rows}
        total = rows[-1][0] + rows[-1][1] if rows else 0
        vals = sorted(ptrs[card])
        best = (0, 0)
        for base in {v - off for v in vals for off in list(starts)[:6]}:
            hits = sum(1 for v in vals if v - base in starts)
            best = max(best, (hits, base))
        hits, base = best
        inside = [v for v in vals if 0 <= v - base < total]
        ref = {starts[v - base] for v in inside if v - base in starts}
        sref = {starts[w - base] for w in words[card] if w - base in starts} - ref
        unref = [n for _, _, n in rows if n not in ref and n not in sref]
        miss = len(inside) - hits
        bad += miss
        print(f"card {card}: {len(rows)} tensors, {total:,} bytes from {base:#x}; {hits} of {len(inside)} pointers into "
              f"the buffer at a tensor's first byte; read through a struct parameter: {sorted(sref)}; "
              f"not read in this census: {unref}")
        for off, size, n in rows:
            out.append(f"{card}\t{off}\t{size}\t{n}\t{tensors[n]['type']}\t{base:#x}")
        if card == show:
            ks = sorted(starts)
            for v in inside:
                o = v - base
                i = bisect.bisect_right(ks, o) - 1
                tag = starts[ks[i]] + ("" if o == ks[i] else f" +{o - ks[i]}")
                print(f"    {o:12d}  {tag:42s} {tensors[starts[ks[i]]]['type']:7s} {', '.join(list(who[(card, v)])[:2])}")
    if "--layout" in a:
        with open(a[a.index("--layout") + 1], "w", encoding="utf-8") as fo:
            fo.write("card\toffset\talloc\ttensor\ttype\tbase_in_census\n" + "\n".join(out) + "\n")
    n = sum(len(r) for r in lay.values())
    print(f"{n} tensors on the cards, {len([t for t in tensors if t in HOST])} on the host; "
          + ("every pointer into a card's weights at a tensor's first byte" if not bad else f"{bad} pointers elsewhere"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
