# The driver ABI on the P106 rigs: NVIDIA 580 against the 610 llm.asm was written for

**Result (2026-12-02):** llm.asm's driver layer can talk to the rigs' NVIDIA driver (580.178.04, the last branch for
Pascal) with one change. Of the 183 ABI values the engine depends on (ioctl numbers, class ids, control command ids,
struct sizes and field offsets, the UVM ioctls and their parameter structs), all are the same in 580.178.04 and
610.43.02 except `NV_CHANNEL_ALLOC_PARAMS`: 610 added the field `hHandleVASpace` after `hVASpace`, so in 580 the struct
is 368 bytes, not 376, and `hUserdMemory`, `userdOffset` and `engineType` sit at 32, 64 and 128, not 36, 72 and 136.
`p106/nvrm/nvrm_consts_r580.inc` carries those four values and the Pascal classes.

## Method

`p106/tools/abi_oracle.py` maps every ABI constant in `00-engine/kernels/sm86/dense/nvrm_consts.inc` to the C
expression that defines it in [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) (`sizeof`,
`offsetof`, the ioctl encoding `_IOWR('F', escape, size)`, class and command macros). It writes one C program, compiles
it with gcc against a tree of NVIDIA's headers and runs it, so every value comes from NVIDIA's own definitions. The
open modules' user ABI is the one the proprietary driver of the same version serves (CUDA talks to both the same way);
Pascal is driven only by the proprietary modules, so the 580.178.04 tag's headers stand for the rigs' driver.

```sh
# in the p106 build image; ogkm-<tag> = a checkout of open-gpu-kernel-modules at that tag
python3 -I p106/tools/abi_oracle.py values ogkm-610.43.02 abi-610.43.02.tsv
python3 -I p106/tools/abi_oracle.py values ogkm-580.178.04 abi-580.178.04.tsv
python3 -I p106/tools/abi_oracle.py compare 00-engine/kernels/sm86/dense/nvrm_consts.inc abi-610.43.02.tsv abi-580.178.04.tsv 610.43.02 580.178.04
python3 -I p106/tools/abi_oracle.py compare 00-engine/kernels/sm86/dense/nvrm_consts.inc,p106/nvrm/nvrm_consts_r580.inc abi-580.178.04.tsv abi-610.43.02.tsv 580.178.04 610.43.02
```

Only the header folders were checked out (`src/common/sdk/nvidia/inc`, `kernel-open/common/inc`,
`kernel-open/nvidia-uvm`, `src/nvidia/arch/nvalloc/unix/include`, `src/common/inc`, and for the version check
`kernel-open/nvidia/nv.c` and `src/nvidia/arch/nvalloc/unix/src/{escape,osapi}.c`), at tags 580.178.04 (`c8e6998`) and
610.43.02 (`57130a2`).

## Tests and what they showed

| Test | Expected | Result |
|---|---|---|
| The engine's constants against the 610.43.02 headers (the control: the engine was written for 610) | every value equal | **all 183 equal** |
| 610.43.02 against 580.178.04 | the differences to port | **4 differ, all in `NV_CHANNEL_ALLOC_PARAMS`** (size and the three fields after the new `hHandleVASpace`) |
| The engine's constants with `nvrm_consts_r580.inc` against 580.178.04 | every value equal | **all 183 equal** |
| `nvrm_consts_r580.inc` assembled by NASM 2.16.01 (`%include`, `%undef`, `%define`) | 368, 32, 64, 128, `0xC1C0` | 368, 32, 64, 128, 49600 (`0xC1C0`) |

The full table, every constant with its engine, 580 and 610 values: [tables/driver_abi_table.md](tables/driver_abi_table.md);
the raw values: `tables/abi-580.178.04.tsv`, `tables/abi-610.43.02.tsv`.

## What else the headers and the driver source say

- **The same in both:** all seven RM ioctl request numbers, the eight UVM ioctl numbers, `UVM_MAP_EXTERNAL_ALLOCATION`'s
  9,264-byte parameters, the memory, address-space, channel-group and context-share parameters, the control commands
  llm.asm sends, and the Ampere USERD offsets.
- **Pascal's classes exist in both:** `PASCAL_CHANNEL_GPFIFO_A` `0xC06F`, `PASCAL_COMPUTE_B` `0xC1C0` (GP10x consumer
  chips; `0xC0C0` is GP100), `PASCAL_DMA_COPY_B` `0xC1B5`; Pascal's channel control page has `GPGet` at 136 and `GPPut`
  at 140, the same offsets as Ampere's. `VOLTA_USERMODE_A` `0xC361` and `TURING_USERMODE_A` `0xC461` are doorbell
  classes a Pascal card does not have, so submission is the `GPPut` write itself.
- **No version-string check is required.** In 580.178.04 the check (`NV_ESC_CHECK_VERSION_STR`,
  `RmPerformVersionCheck` in `osapi.c`) runs only when a client sends it, and the ioctl dispatcher (`RmIoctl` in
  `escape.c`) allocates objects without it, as in 610. llm.asm never sends it, so its call order should be accepted by
  the 580 driver too. This is from the source; the first run on a P106 confirms it.

## Not covered here

The engine's other Ampere assumptions (the `TURING_USERMODE_A` doorbell, the `AMPERE_*` classes, QMD 3.0, the
`NVC56F` semaphore methods) are not ABI differences between driver versions but between GPU generations; the Pascal
driver layer replaces them (QUEUES row LA12).
