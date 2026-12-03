# What a compiled kernel needs at launch

**Result (2026-12-03):** `p106/tools/sm61/kernel_meta.py` reads, with no CUDA library, everything a launch of one of
Miner Llama's compiled sm_61 kernels needs from its cubin, and every value matches NVIDIA's own tools for all 10,075
kernels in the 206 cubins of Miner Llama v5: registers, barriers, shared memory, local memory and stack, the constant
banks, the parameter layout and all 298,752 attribute records. Launching these kernels takes more than constant
bank 0, which is all the launch layer binds today: 4,284 kernels also read **constant bank 2**, every cubin's code
reads **constant bank 4**, a table of addresses of the module's **global lookup tables** (26,816 to 28,495 bytes per
cubin) that the loader has to place on the card and relocate, and 80 entries of that table point at **`vprintf`**
(printf in kernels' error paths), which the port must stub.

## Method

A cubin is an ELF file; the tool reads its sections and symbols directly:

| Need | Where it is |
|---|---|
| registers | the `.text.<kernel>` section's `sh_info >> 24` |
| named barriers | the same section's `sh_flags >> 20 & 0x1f` |
| static shared memory | the size of `.nv.shared.<kernel>` |
| constant bank 0 (driver area and parameters) | `.nv.constant0.<kernel>`; parameters from `EIATTR_PARAM_CBANK` (offset 0x140 on sm_61) and each `EIATTR_KPARAM_INFO` (ordinal, offset, size) in `.nv.info.<kernel>` |
| the kernel's other constant banks | `.nv.constant2.<kernel>` (compiler constants, bytes fixed at compile time) |
| the module's constant banks | `.nv.constant4` (and `.nv.constant3` for user `__constant__` data), filled by the relocations in `.rel.nv.constant4` |
| global data | `.nv.global.init` (with its bytes) and `.nv.global` (zeroed) |
| frame, stack, call-return (CRS) stack | per-function records in the module's `.nv.info` (`EIATTR_FRAME_SIZE`, `EIATTR_MIN_STACK_SIZE`, `EIATTR_CRS_STACK_SIZE`), keyed by the function's symbol |

`.nv.info` sections are records of a format byte, an attribute byte and a 16-bit value or payload size; the
attribute ids were named by checking each against cuobjdump (three first guesses were wrong and the check said so).

## Tests

`p106/tests/check_kernel_meta.sh` (`kernel_meta.py check`) compares, for every cubin and kernel:

| Against | What | Result |
|---|---|---|
| `cuobjdump -res-usage` | registers, shared, local, stack, every constant bank's size per kernel; the module's global data and constant banks | equal for all 10,075 kernels and 206 modules |
| `cuobjdump -elf` | every `.nv.info.<kernel>` record: attribute name, format, and the values of parameter records (ordinal, offset, size), the parameter bank and the 16-bit values | 298,752 records, 20 kinds, all equal |
| `nvdisasm` | named barriers: 1 + the highest barrier a `BAR` instruction in the kernel names | equal for all; 4,193 kernels use barriers (one barrier in all but one module, whose kernel names its barrier by register: 16) |

One reading needed care: cuobjdump's LOCAL is the frame beyond what the stack already holds (frame minus the minimum
stack); with the frame alone, 3,870 kernels differed by exactly their 40-byte stack.

## What Miner Llama's kernels need

| Need | Range over the 10,075 kernels | For the port |
|---|---|---|
| registers | up to 255 | QMD `REGISTER_COUNT` from the table |
| static shared memory | up to 47,936 bytes | under Pascal's 48 KiB a block |
| parameters | up to 488 bytes; bank 0 up to 808 bytes | bank 0 as now: the 0x140 driver area, then the parameters |
| constant bank 2 | 4,284 kernels, up to 348 bytes | a second constant buffer in the QMD, its bytes copied from the cubin once |
| constant bank 4 | every module: 104 bytes in 118 of the 206, up to 1,320 | a third constant buffer: addresses (13 in the 104-byte ones) of the module's lookup tables (`kmask_iq2xs`, `ksigns_iq2xs`, `ksigns64`, the IQ2/IQ3/IQ1 grids, the `kvalues_*` tables), filled by relocation (6,829 64-bit relocations in all) |
| constant bank 3 | one module, 8 bytes | the same way |
| global data | 26,816 to 28,495 bytes a module, 25 distinct contents | placed once per card and shared by the modules whose bytes are equal |
| `vprintf` | 80 relocations (32-bit), in 206 modules' error paths | a stub: these paths only run when a kernel aborts |
| stack (calls into functions) | 3,870 kernels, 8 to 224 bytes a thread | the QMD's local-memory size covers it; the 1 MiB a SM that `nvrm_gp10x.asm` reserves covers 512 bytes a thread at 2,048 threads |
| call-return stack | 4,837 kernels, 512 to 592 bytes | under the 2,048 bytes `gp10x_fill_qmd` sets |

So the next launch-layer step is a module loader (global data per card, bank 4 relocated, banks 2 and 3 copied) and
QMDs that bind banks 2, 3 and 4 beside bank 0 (QUEUES row LA26).

```sh
# in the p106 build image; the cubins are those sm61_import.md carves out of Miner Llama's binary
python3 -I p106/tools/sm61/kernel_meta.py extract kernel_meta.json cubins/*.cubin
CUBINS=cubins p106/tests/check_kernel_meta.sh
```

## Each kernel's parameters, by type (2026-12-03, `p106/tools/sm61/kernel_params.py`)

For LA32's graph builder, which fills each launch's parameter block, `kernel_params.py` joins the argument types in
every kernel's demangled name (`cu++filt`) with the offsets and sizes its cubin records (`EIATTR_KPARAM_INFO`) and
writes one line per kernel: `type@offset:size` for each argument. The demangler prints references to the kernel's own
template parameters as `Tn` and a parameter pack as `Tn...`; they are replaced by the n-th template argument, and a
pack is expanded to the arguments the cubin has left.

| Check (`p106/tests/check_kernel_params.sh`, in `check_all.sh`) | Result |
|---|---|
| argument counts, from the names (packs expanded) against the cubins | all 10,075 kernels agree |
| scalar, vector and pointer arguments: the size their type gives against the cubin's | all 181,237 agree |
| kernels whose arguments all have known types: each at the next multiple of its alignment, in order (`uint3` 12 bytes aligned to 4, `float4` to 16 …) | all 5,390 agree |
| arguments passed by value as a struct or class (cub's double buffers, thrust's iterators, ggml's own) | 5,447 of 42 types, sizes from the cubin |
| control: one argument 4 bytes longer in the metadata | refused |

**Names** (`p106/tools/sm61/kernel_names.py`, with the fork's sources): each kernel's `__global__` declaration in
`ggml/src/ggml-cuda`, matched by name and argument count (a parameter pack expanded to the arguments the cubin has
left), names its arguments: `ncols_x int@40:4` rather than `int@40:4`. 10,041 of the 10,075 compiled kernels are named
(221 of 236 functions); the 34 left are the CUDA libraries' own (CUB's sorts and reductions, Thrust), which are not in
ggml's sources, and the check fails if any of ggml's own kernels stays unnamed. One thing it shows for LA32: the
fork's Pascal `mul_mat_vec_q` kernels take a single 80-byte argument struct (`dmt_args`), whose layout comes from
the source.

**Struct layouts** (`p106/tools/sm61/kernel_structs.py`): the 27 struct and enum types ggml's kernels take by value
(the Pascal matmul argument blocks `dmt_args`, `mmvqp_args` and its derived `mmvqp_args_mc`/`_mt`, `kcol::args`,
`mtok_iq::args`/`mtok_np::args`, `soft_max_params`, `hop_mb_args` …) are read from the fork's sources, with their
namespaces and bases, and laid out by C's rules (each field at the next multiple of its alignment, a plain base first
and whole, the size rounded to the largest alignment). All 27 come out at exactly the size the cubins give the
argument; two fields added to a copy of the source are caught (`check_kernel_params.sh`). Equal sizes do not prove every
offset: widening one `int` of `dmt_args` to 64 bits keeps it at 80 bytes (its 4 bytes of tail padding absorb the
change), which is why the control adds two fields instead. With types and order from the source and C's rules applied,
the table is what LA32 fills launches from:
`dmt_args`, for one, is `vx @0, vy @8, dst @16, nrows @24, row_bytes @28, nsb @32, lpr_log2 @36, niter @40, nwrb @44,
seg_units @48, col_bytes_y @52, stride_col_dst @56, ds_off @60, stage_off @64, wstage @68, gstride @72` (80 bytes).


## Approximate special functions: what fast math leaves in the kernels (2026-12-03, `p106/tools/sm61/mufu_census.py`)

The fork builds its CUDA code with `-use_fast_math` (`ggml-cuda/CMakeLists.txt`), so a division becomes a multiply by
`MUFU.RCP` (an approximate reciprocal, within 1 ulp), and `expf`, `logf`, `rsqrtf`, `sinf`, `cosf` and `sqrtf` become
the special-function unit's own approximations. Counted in the nvdisasm listings of all 10,074 functions of the v5
build:

| Operation | Functions | Families with the most |
|---|---|---|
| `MUFU.RCP` | 3,308 | `mul_mat_q_stream_k_fixup` 896, `mul_mat_vec_q_pascal_mc` 270, `flash_attn_tile` 208, the flash-attention fix-ups 197 + 197, `mul_mat_vec_iq_pascal_mtok` 108, `mul_mat_vec_q` 99 |
| `MUFU.EX2` | 1,463 | flash attention (tile 208, fix-ups 197 + 197), `mul_mat_vec_q` 99, `mul_mat_vec_q_pascal_mc` 84 |
| `MUFU.LG2` | 213 | `flash_attn_ext_vec` 50, `flash_attn_tile` 50, the RoPE kernels 20 each, `soft_max_f32` 20 |
| `MUFU.RSQ` | 146 | `topk_moe_cuda` 26, `k_moe_layer` 12, `norm_f32` 9, `add_rms_norm_mul_q8_1_f32` 8, `gdn_conv_f32` 7 |
| `MUFU.SIN` / `MUFU.COS` | 92 / 89 | the RoPE kernels (`rope_norm`, `rope_multi`, `rope_neox` 20 each), `rms_norm_mul_rope_f32` 8 |
| `MUFU.SQRT` | 33 | `topk_moe_cuda` 26 |

**What it means for the port:** the port runs Miner Llama's imported machine code byte for byte, so its kernels
compute what Miner Llama's compute, bit for bit, on the same card; per-layer parity (LA32r) compares card with card.
But a CPU reference for any of these kernels cannot match every bit: the kit's quantizer test (step 4d,
[first_light.md](first_light.md)) shows the way (exact where the arithmetic allows, a stated tolerance at the
reciprocal's error). And any kernel the port writes itself instead of importing has to use the same MUFU operations
at the same places, or parity breaks (QUEUES LA35).
