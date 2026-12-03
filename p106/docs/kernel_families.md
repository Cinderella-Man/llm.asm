# Miner Llama's compiled kernels, by the Flash-Next operation they serve

**What (2026-12-03):** `p106/tools/sm61/kernel_families.py` groups the 10,075 compiled sm_61 kernels of Miner Llama v5
into 927 families (the demangled name without template arguments) and names the operation of Flash-Next's graph each
family serves ([flash_next_graph.md](flash_next_graph.md), section 6). The table is
[tables/kernel_families.tsv](tables/kernel_families.tsv): operation, family, instantiations, the cubins holding them,
and the largest registers, static shared memory and parameter bytes among them. 9,164 kernels fall in families the
graph's operations use; the rest serve other models. Which instantiations Flash-Next launches, and how often, is the
rig's census (QUEUES LA03); this table is what that census is read against, and it says which cubins the port's
module loader ([module_loader.md](module_loader.md)) has to load.

## The families the v5 preset depends on

| Operation | Families (instantiations) |
|---|---|
| matrix-vector products, one token | `mul_mat_vec_q` (429), `mul_mat_vec_q_moe` (66), `mul_mat_vec_bf16_pascal` (108, and the `_x4`/`_x4p` forms), `kcol::mul_mat_kcol` (256, the Pascal column kernels) |
| matrix-vector products, the three-token verify pass | `mtok_iq::mul_mat_vec_iq_pascal_mtok` (108), `mtok_np::mul_mat_vec_np_pascal_mtok` (84) |
| hyper-connections | `dsv4_hc_pre_f32` (2), `dsv4_hc_post_f32` (4), `dsv4_hc_comb_f32` (1) |
| Gated DeltaNet | `gdn_conv_f32` (7), `ssm_conv_f32` (14), `gated_delta_net_cuda` (16) |
| sparse attention | `lightning_indexer_kernel_vec` (48) and its tile/MMA forms, `flash_attn_ext_sparse_pascal` (4), `flash_attn_ext_sparse_pascal_union` (4), `flash_attn_mask_to_sparse_indices` (9) |
| routing and sampling | `topk_moe_cuda` (26), `soft_max_f32` (20), `k_argsort_f32_i32` (2), `cumsum_kernel` (1) |
| the glue | `rms_norm_f32` (64), `k_bin_bcast` (114), `unary_op_kernel` (80), `rope_*` (20 each), `k_get_rows*`, `k_set_rows*`, `cpy_f32_q` (6, the Q8_0 hop cast) and the other copies, `fwht_cuda` (8, the Hadamard input) |

```sh
# in the build image, from kernel_meta.py's table (kernel_meta.md)
python3 -I p106/tools/sm61/kernel_families.py kernel_meta.json p106/docs/tables/kernel_families.tsv
```
