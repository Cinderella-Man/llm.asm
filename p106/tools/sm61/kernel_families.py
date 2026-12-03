#!/usr/bin/env python3
"""Miner Llama's compiled kernels by family, and the Flash-Next operation each family serves.

  kernel_families.py <kernel_meta.json (kernel_meta.py extract)> <out.tsv>

A family is a kernel's demangled name without its template arguments and parameters (c++filt). The operation of each
family comes from the table below, which follows p106/docs/flash_next_graph.md section 6 (op -> CUDA source); families
outside it are kept as "other" (the binary serves every model llama.cpp knows). Per family: kernels (instantiations),
the cubins holding them, and the largest registers, shared memory and parameter bytes among them. The rig's kernel
census (QUEUES LA03) says which instantiations Flash-Next actually launches.
"""
import collections
import json
import re
import subprocess
import sys

# family (prefix match on the demangled name) -> the graph operation (flash_next_graph.md section 6)
OPS = [
    ("mtok_iq::mul_mat_vec_iq_pascal_mtok", "MUL_MAT (Pascal multi-token, verify pass: IQ types)"),
    ("mtok_np::mul_mat_vec_np_pascal_mtok", "MUL_MAT (Pascal multi-token, verify pass: other types)"),
    ("mul_mat_vec_bf16_pascal", "MUL_MAT (Pascal BF16 matrix-vector)"),
    ("kcol::", "MUL_MAT (Pascal column kernels, GGML_CUDA_MMVQ_PASCAL_KCOL)"),
    ("mul_mat_vec_q_moe", "MUL_MAT_ID (experts, one token)"),
    ("mul_mat_vec_q", "MUL_MAT (quantized matrix-vector)"),
    ("mul_mat_vec_f", "MUL_MAT (float matrix-vector)"),
    ("mul_mat_q", "MUL_MAT / MUL_MAT_ID (quantized tiles: prompt batches)"),
    ("mul_mat_f", "MUL_MAT / MUL_MAT_ID (float tiles)"),
    ("mm_ids_helper", "MUL_MAT_ID (expert routing helper)"),
    ("quantize_mmq", "MUL_MAT (activation quantization for mmq)"),
    ("quantize_q8_1", "MUL_MAT (activation quantization)"),
    ("dsv4_hc", "DSV4_HC_PRE/POST/COMB (hyper-connections)"),
    ("gdn_conv", "GDN_CONV (DeltaNet convolution, fused)"),
    ("ssm_conv", "SSM_CONV (DeltaNet convolution)"),
    ("gated_delta_net", "GATED_DELTA_NET (DeltaNet recurrence)"),
    ("ggml_cuda_gated_delta_net_mma", "GATED_DELTA_NET (recurrence, tensor-core form)"),
    ("lightning_indexer", "LIGHTNING_INDEXER (sparse-attention scores)"),
    ("flash_attn_ext_sparse_pascal", "FLASH_ATTN_EXT (the Pascal sparse kernels)"),
    ("flash_attn_mask_to_sparse", "FLASH_ATTN_EXT (sparse index lists)"),
    ("flash_attn", "FLASH_ATTN_EXT (dense attention and helpers)"),
    ("topk_moe", "TOP_K (expert routing)"),
    ("k_topk", "TOP_K"),
    ("top_k", "TOP_K"),
    ("argsort", "ARGSORT (sampling)"),
    ("k_argsort", "ARGSORT (sampling)"),
    ("soft_max", "SOFT_MAX (routing, sampling)"),
    ("cumsum", "CUMSUM (sampling)"),
    ("rms_norm", "RMS_NORM"),
    ("add_rms_norm", "ADD + RMS_NORM (fused)"),
    ("norm_f32", "NORM"),
    ("rope", "ROPE"),
    ("k_bin_bcast", "ADD / MUL / SUB / DIV (broadcast)"),
    ("unary", "SIGMOID / SILU / SOFTPLUS / ABS / SGN / SQRT ... (unary)"),
    ("k_get_rows", "GET_ROWS (embeddings, n-gram rows)"),
    ("k_set_rows", "SET_ROWS (KV cache)"),
    ("cpy", "CPY / CAST (incl. the Q8_0 hop cast)"),
    ("concat", "CONCAT"),
    ("convert_unary", "CPY / CAST (type conversion)"),
    ("dequantize", "dequantization (prompt paths)"),
    ("fwht", "Hadamard transform (build_hadamard_input)"),
    ("k_sum_rows", "SUM_ROWS"),
    ("sum_rows", "SUM_ROWS"),
    ("clamp", "CLAMP"),
    ("scale", "SCALE"),
    ("fill", "FILL"),
]


def op_of(family):
    for prefix, op in OPS:
        if family.startswith(prefix):
            return op
    return "other"


def main():
    table = json.load(open(sys.argv[1]))["cubins"]
    names = [(cubin, k, e) for cubin, v in table.items() for k, e in v["kernels"].items()]
    demangled = subprocess.run(["c++filt"], input="\n".join(k for _, k, _ in names), capture_output=True, text=True,
                               check=True).stdout.splitlines()
    fam = collections.OrderedDict()
    for (cubin, k, e), d in zip(names, demangled):
        f = re.sub(r"^void ", "", d)
        f = re.split(r"[<(]", f, 1)[0].strip() or k
        r = fam.setdefault(f, {"kernels": 0, "cubins": set(), "regs": 0, "shared": 0, "params": 0})
        r["kernels"] += 1
        r["cubins"].add(cubin.split(".")[1])
        r["regs"] = max(r["regs"], e["regs"])
        r["shared"] = max(r["shared"], e["shared"])
        r["params"] = max(r["params"], e.get("param_bytes", 0))
    rows = sorted(fam.items(), key=lambda kv: (op_of(kv[0]) == "other", op_of(kv[0]), -kv[1]["kernels"]))
    with open(sys.argv[2], "w") as out:
        out.write("operation\tfamily\tkernels\tcubins\tmax_registers\tmax_static_shared\tmax_param_bytes\n")
        for f, r in rows:
            cub = ",".join(sorted(r["cubins"], key=int))
            out.write(f"{op_of(f)}\t{f}\t{r['kernels']}\t{cub}\t{r['regs']}\t{r['shared']}\t{r['params']}\n")
    total = sum(r["kernels"] for r in fam.values())
    mapped = sum(r["kernels"] for f, r in fam.items() if op_of(f) != "other")
    print(f"{len(fam)} families, {total} kernels; {mapped} in the families Flash-Next's operations use")


if __name__ == "__main__":
    main()
