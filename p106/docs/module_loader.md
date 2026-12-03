# Loading Miner Llama's compiled kernels and launching them with all their constant banks

**Result (2026-12-03):** a cubin of Miner Llama's compiled sm_61 kernels becomes a NASM module image
(`p106/tools/sm61/gen_module.py`), which `00-engine/kernels/sm61/gp10x_module.asm` loads onto a card: the code into
the card's code arena, the module's global data into VRAM, its constant banks into a VRAM buffer with the relocations
applied. `gp10x_module_qmd` then fills a launch descriptor for any kernel in it with the kernel's registers, barriers,
shared and local memory and every constant bank it reads (0, 2, 3, 4). On the fake driver (`p106/tests/fakerm/`) two
real cubins of Miner Llama v5 (8 all-reduce kernels; 11 flash-attention helper kernels) load and every kernel
launches once with each value matching the cubin; four loaders with a known mistake are each refused for that
mistake. What is still missing before a compiled kernel can run on a P106 is only the card itself (QUEUES LA13).

## The image

`gen_module.py <cubin> <imported .asm> <symbol> <out.asm>` takes the cubin's launch needs from
`kernel_meta.py` ([kernel_meta.md](kernel_meta.md)) and its code from `import_cubin.py`'s NASM source
([sm61_import.md](sm61_import.md)):

| Part | Contents |
|---|---|
| header | magic, kernel and relocation counts, sizes, offsets of the parts |
| kernel table, 64 bytes a kernel | code offset, bank 2 offset; code bytes, registers, barriers, static shared, local bytes a thread, CRS stack, parameter start and bytes, bank 0 and bank 2 bytes |
| relocations, 24 bytes each | bank, offset, kind (64-bit address in the global init data, in the zeroed globals, or the 32-bit code offset of the `vprintf` stub), target offset |
| data | global init bytes, bank 4 and bank 3 templates, each kernel's bank 2 bytes |
| names | each kernel's mangled name, so a kernel is found by name (`gp10x_module_find`) |
| code | each kernel at a 256-byte step (no cubin has code relocations, so each kernel's code is position-independent), then the `vprintf` stub: one bundle, `RET` |

## Loading and launching

`gp10x_module_load(image, record)` on the selected card:

1. copies the code into the code arena at the next 256-byte step (`GPU_CODE_USED`); the module's program offset is
   that step, and each kernel's `PROGRAM_OFFSET` adds its offset in the image;
2. allocates CPU-mapped VRAM for the global data: init bytes, then the zeroed part at a 256-byte step;
3. allocates CPU-mapped VRAM for the constant buffers: bank 4, bank 3, then each kernel's bank 2, each at a 256-byte
   step (a constant buffer's address must be 256-byte aligned); copies the templates and bank 2 bytes;
4. applies the relocations: each 64-bit entry of bank 4 (or 3) becomes the GPU address of its global table, the
   `vprintf` entries the stub's code offset.

`gp10x_module_qmd(qmd, record, kernel, lp)` takes the caller's grid, block, dynamic shared memory, constant bank 0
and release from the `LP_*` record, sets program offset, registers, barriers, shared (static plus dynamic) and local
memory (the kernel's frame or stack, rounded to 16) from the table, calls `gp10x_fill_qmd`, and binds bank 4, bank 3
and the kernel's bank 2 with `gp10x_qmd_bind_cbuf`.

## Tests

`MODULE_CUBINS="<cubin> ..." OGKM=<580 headers> p106/tests/fakerm/check_fakerm.sh` imports each cubin, builds its
image, and runs `p106/tests/fakerm/gp10x_module_test.asm` on the fake driver: load the module on card 0, then launch
every kernel once (one block of 32 threads, zero parameters, a completion semaphore). The fake GPU logs each launch's
decoded QMD, every bound constant buffer with its bytes (and, for banks 3 and 4, the 32 bytes each address points at)
and the first 16 KiB of the program; `check_fakerm.py --module` compares them with the cubin itself.

| Cubin | Kernels | Result |
|---|---|---|
| `llama-server.102` (`ggml_cuda_ar_kernel`, 4 types) | 8 | each launched once, found by its code; registers, barriers, shared and local memory as the cubin says; bank 2 bound with the cubin's bytes where the kernel has one; bank 4's 21 relocated entries point at the cubin's global data as loaded, its other bytes the cubin's template |
| `llama-server.135` (`flash_attn_combine_results`, `flash_attn_mask_to_KV_max`, ...) | 11 | the same; kernels whose first 16 KiB agree (one template, several types) are taken in launch order |
| host ISA | — | `gp10x_module.o`: 260 instructions, none outside the Kaby Lake Celeron's |

**Negative controls** (one mistake each in `gp10x_module.asm`; the check must fail for that reason):

| Mistake | Refused with |
|---|---|
| relocations against the zeroed part's base | bank 4 + 152 (`$str$2`) points at other bytes than the cubin's |
| the kernel's bank 2 not bound | bank 2 not bound |
| every kernel at the module's first | the kernels are not each found by their code |
| static shared memory left out | shared 0, the cubin says 256 |

The checks of `gp10x_qmd_bind_cbuf` itself are in [launch_gp10x.md](launch_gp10x.md): 2,000 random QMDs with one to
four more banks, byte-identical to NVIDIA's indexed QMD fields.

## Open

- The `vprintf` stub is not run here and only error paths reach it; whether the 32-bit entry is the call target as
  the stub expects is for a run on a card where a kernel aborts.
- The global tables are loaded once per module; modules whose bytes are equal (25 distinct contents in 206 cubins)
  could share one copy per card.
- Which modules Flash-Next needs, and in what order kernels run, is the rig's census (QUEUES LA03).
