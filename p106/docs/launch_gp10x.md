# Launching work on a P106 without CUDA: descriptors and command words

**Result (2026-12-02):** `00-engine/kernels/sm61/gp10x_launch.asm` builds everything the CPU writes to make a P106 run
a kernel, apart from the driver calls that create the channel: the launch descriptor (QMD 2.1), the one-time compute
setup, the launch itself, host semaphores (release and acquire, the hops between cards), GPFIFO entries, and the
0x140-byte reserved area of constant bank 0 that compiled kernels read. Every byte is checked against references
built on NVIDIA's published headers and on Mesa's nouveau driver, which runs compute on Pascal today. Nothing here has
run on a card yet; that is the first-light row (QUEUES LA13).

## The pieces

| Function | What it writes | Source of truth |
|---|---|---|
| `gp10x_fill_qmd` | the 256-byte QMD 2.1: program offset, grid, block, shared memory (rounded to 256), local memory, registers, barriers, constant bank 0, an optional one-word completion semaphore, optionally the QMD version | field positions: NVIDIA `clc1c0qmd.h`; settings: Mesa `gp100_compute_setup_launch_desc` (global caching on, FE system membar on release, L1 system membar, no call limit, CRS 0x800) |
| `gp10x_qmd_bind_cbuf` (added 2026-12-03) | binds one more constant buffer (bank 0–7: address, size, valid): compiled kernels read bank 2, their module's bank 4, sometimes bank 3 ([kernel_meta.md](kernel_meta.md)) | NVIDIA's indexed `CONSTANT_BUFFER_*(i)` fields; checked by 2,000 random QMDs in `qmd_push_test.py` |
| `gp10x_push_compute_init` | `SET_OBJECT 0xC1C0`, local memory base and per-SM sizes (non-throttled and throttled), local and shared address windows (`0xff << 24`, `0xfe << 24`), the program region, `SET_SPA_VERSION 0x400` | methods: NVIDIA `clc1c0.h`; sequence: Mesa `nve4_screen_compute_setup` |
| `gp10x_push_launch` | `SEND_PCAS_A = QMD address >> 8`, `SEND_SIGNALING_PCAS_B = invalidate + schedule` | `clc1c0.h`; Mesa's launch |
| `gp10x_push_sem_release` / `_acquire_geq` | `SEMAPHOREA`–`D` on the channel: 4-byte release after the work before it; acquire ≥ with channel switching allowed while waiting | NVIDIA `clc06f.h` |
| `gp10x_gpfifo_entry` | the 64-bit GPFIFO entry: address bits 31:2 and 39:32, length in dwords, main level | `clc06f.h`; nouveau writes this form |
| `gp10x_fill_cbuf0` | the reserved area: block and grid sizes, the memory windows, the stack pointer ([cbuf0_layout.md](cbuf0_layout.md)) | offsets read off `ptxas`'s own code |

Method headers use the Kepler-and-later format (`0x20000000 | count << 16 | subchannel << 13 | method >> 2`), from
NVIDIA's `cl906f.h` `DMA_INCR` fields. Compute runs on subchannel 1, the channel's own methods on 0, as upstream's
engine does. Submission is the `GPPut` write at offset 140 of the channel's control page (the 580 driver ABI note):
Pascal has no doorbell register.

## Tests (`p106/tests/check_launch.sh`, in the build image)

| Check | Result |
|---|---|
| `qmd_v02_01.inc` regenerated from `clc1c0qmd.h` equals the committed one | current |
| 4,000 random and edge-value descriptors (grids, blocks, shared and local memory, registers, barriers, 40-bit addresses, QMD versions 0 and 2.1) and 500 each of init, launch, release, acquire and GPFIFO records, against `qmd_push_oracle.c` | 1,108,000 bytes identical |
| negative controls: register count's shift moved by one bit; `SEND_PCAS_A` moved by 4 | both fail, at byte 122 (that field's word) and at the first launch record |
| the reserved area for 2,000 random launches against the offsets ptxas reads | 12 values each, all right |
| `gp10x_launch.asm` on the rig's CPU (`check_isa.py --profile kbl`) | 0 of 343 instructions outside it |
| the smoke kernel (`smoke_sm61.asm`) rebuilds ptxas's bytes | SHA-256 `e87f38f3…` matches |

The C reference (`qmd_push_oracle.c`) reads NVIDIA's headers directly (MIT-licensed copies in `p106/tests/headers/`,
plus a 10-line stand-in for `nvtypes.h`, which open-gpu-doc does not ship): field positions through the headers' own
`0?hi:lo` convention, method offsets and field values by their header names. So the descriptor code (positions from
`gen_qmd.py`'s parse, methods typed into `gp10x_launch.inc`) and the reference share only the header text.

## The smoke kernel

`p106/kernels_src/smoke.ptx`, `out[tid] = tid * 3 + base`, compiled once by `ptxas -arch=sm_61` and imported:
12 instructions, all as macros. It confirms what earlier notes estimated: on sm_61 a kernel's parameters start at
`c[0x0][0x140]` (`out` at 0x140, `base` at 0x148). Its first instruction loads the stack pointer from `c[0x0][0x20]`,
which is how the reserved-area survey began.

## What is still open (decided on the first P106 run)

- **The QMD version fields.** Mesa leaves `QMD_MAJOR_VERSION` and `QMD_VERSION` at zero on Pascal and works;
  `gp10x_fill_qmd` writes 2.1 when asked (`LP_QMD_VERSION = 0x21`). The smoke test tries zero first.
- **The stack pointer's start value** (`c[0x0][0x20]`): set to the thread's local memory size; kernels that use no
  local memory do not care.
- **The driver calls that create the objects** (channel `0xC06F`, compute `0xC1C0`, copy `0xC1B5`, memory, USERD
  mapping): the ABI is checked ([driver_abi_580.md](driver_abi_580.md)); the call sequence is upstream's `nvrm.asm`
  with Pascal's classes, written next.
