# The Pascal driver layer: setting up a P106 without libcuda

**Result (2026-12-03):** `00-engine/kernels/sm61/nvrm_gp10x.asm` sets up a Pascal card through NVIDIA's 580 driver
the way llm.asm's Ampere layer does for the 610 driver: it creates the driver objects, allocates and maps memory,
creates a compute and a copy channel, and submits work by writing `GPPut`. Without a card it was run against a fake
driver and GPU front end built on NVIDIA's own headers (`p106/tests/fakerm/`): a 64 KiB round trip through VRAM on
the copy engine and a QMD launch of the smoke kernel complete, every driver call and every method passes NVIDIA's
definitions for a Pascal card, and the same holds for nine cards (and three) in one process, with 64 KiB handed from
card to card through all nine. Eight layers with a known mistake are each refused. The first run on a P106 is
QUEUES row LA13.

## What differs from the Ampere layer

`nvrm_gp10x.asm` is a copy of `00-engine/kernels/sm86/dense/nvrm.asm` with each change marked `P106:`. The
reasons, from NVIDIA's driver source at 580.178.04 (`src/nvidia/src/kernel/gpu/fifo/`):

| Ampere layer (610 driver) | Pascal layer (580 driver) | Why |
|---|---|---|
| `NV_CHANNEL_ALLOC_PARAMS` 376 bytes | 368 bytes (`nvrm_consts_r580.inc`) | 610 added `hHandleVASpace` ([driver_abi_580.md](driver_abi_580.md)) |
| `AMPERE_CHANNEL_GPFIFO_A`, `AMPERE_COMPUTE_B`, `AMPERE_DMA_COPY_B` | `PASCAL_CHANNEL_GPFIFO_A` `0xC06F`, `PASCAL_COMPUTE_B` `0xC1C0`, `PASCAL_DMA_COPY_B` `0xC1B5` | the card's classes |
| `TURING_USERMODE_A` doorbell, mapped from BAR0; a work submit token per channel | none: writing `GPPut` is the submission | the usermode doorbell is Turing and later, the token (`NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`) Volta and later |
| USERD in the client's own memory (`hUserdMemory`) | the driver's USERD, mapped with `NV_ESC_RM_MAP_MEMORY` on the channel handle | client USERD (`kchannelCreateUserdMemDescBc_GV100`) is Volta and later; before, RM keeps USERD in BAR1 (`kchannelGetUserdInfo_GM107`) and maps it per channel (`kchannelMap_IMPL`: offset and length within the 512-byte USERD) |
| the mapping starts at the object | the USERD sits inside the mapped page at the offset `pLinearAddress` carries | RM maps from the page start and returns the page address plus the offset (`osMapPciMemoryAreaUser`); channel *n*'s USERD is at *n* × 512 |
| GPFIFO entries at subroutine level | main level, the form nouveau writes | either is legal on `0xC06F`; main level matches nouveau's tested path |
| host semaphore `SEM_ADDR`/`SEM_EXECUTE`, 64-bit payload | `SEMAPHOREA`–`D`, 4-byte payload, release after idle (WFI) | the `0xC56F` methods are Volta and later; `gpu_wait_u64` still works as long as targets stay below 2^32 |
| context share `SUBCONTEXT_ASYNC` | `SUBCONTEXT_SYNC` (subcontext 0) | Pascal has no subcontexts |
| QMD 3.0 with a full program address (`gpu_fill_qmd_base`) | QMD 2.1 with a 32-bit `PROGRAM_OFFSET` from `SET_PROGRAM_REGION`: a 16 MiB code arena in VRAM, CPU-mapped at its GPU address, is the region | Pascal's QMD; launches use `gp10x_fill_qmd` ([launch_gp10x.md](launch_gp10x.md)) |
| compute setup with Ampere's methods | `gp10x_push_compute_init`: local memory (16 MiB, 1 MiB a SM, enough for 16 SMs), windows, program region, SPA version | Mesa's GP100 setup |

## Several cards in one process (added 2026-12-03 01:21)

Upstream's layer drives one card: one context (`g_gpu`), one client, fixed VA windows. Flash-Next needs all nine
cards (any count from 3 to 12 for other rigs), so the Pascal layer does it as CUDA does:

- **one client and one UVM address space** for all cards, opened by the first `gpu_init`; each later `gpu_init(i)`
  adds card *i*'s device objects, channels and memory under that client and registers the card, its address space
  and its channels in the same UVM address space;
- **a context per card** (`g_gpus`, up to `GPU_MAX_CARDS` = 12); `gpu_init(i)` and `gpu_select(i)` make card *i* the
  one the other calls act on (`g_gpu_cur`);
- **VA windows per card:** the low window (CPU-mapped memory, under 40 bits) 4 GiB apart, the high window 64 GiB
  apart. Both matter: CPU-mapped memory sits at the same CPU and GPU address, so two cards' low windows must not
  meet, and all cards' UVM external ranges live in one address space, so the high windows must not meet either;
- **each card's own device file:** a mapping through `/dev/nvidia<minor>` takes the selected card's minor every time
  (upstream built the path once, at init, which is the last card opened once several are);
- cards are numbered in PCI order, as upstream does; the driver's own numbering (minors, device instances) may differ.

The rest is upstream's code unchanged: opening the devices, the root client, UVM, the card by PCI address, device,
subdevice, the virtual memory object, the UVM-managed address space, the channel group and its schedule, memory
allocation with `NV_ESC_RM_MAP_MEMORY_DMA` at fixed GPU addresses (CPU mappings at the same address), the error
notifiers, the copy routine (the copy engine's methods are at the same offsets in `clc1b5.h`).

## How it was tested without a card

`p106/tests/fakerm/fakerm.c` runs a program under `ptrace`:

- **The driver:** opens of `/dev/nvidiactl`, `/dev/nvidia-uvm` and `/dev/nvidia<N>` get fake descriptors; each ioctl
  on them is answered and checked with NVIDIA's own types (the file is compiled against open-gpu-kernel-modules
  580.178.04's headers): request number and size, the parameter struct's size for each class and control, parents
  (a compute object under a channel, a channel under a channel group), handles, the descriptor each map goes
  through. What a Pascal card's driver would refuse is refused with the status RM returns: a class a GP10x does not
  have, a struct of the wrong size, a control the object's class lacks.
- **Mappings:** an `mmap` of a fake descriptor becomes an anonymous shared mapping at the same address, so the program
  and the fake GPU share memory as the program and a card do; VRAM nobody maps is kept in the fake.
- **The GPU's front end:** while the program runs, the fake polls each channel's `GPPut` in the program's memory, at
  the USERD address the mapping returned, and executes new GPFIFO entries: method headers (incrementing,
  non-incrementing, one-increment, immediate), `SET_OBJECT` against the objects on that channel, host semaphores
  (release, acquire), the copy engine's copies, and launches: the QMD is decoded with NVIDIA's `NVC1C0_QMDV02_01_*`
  field macros, its program address read through `SET_PROGRAM_REGION`, its constant bank read, and its release
  semaphore written. The kernel itself does not run.
- **The check** (`check_fakerm.py`) reads the log: the 21 objects in order, the channel parameters, the four
  controls, the two USERD mappings, every method looked up in NVIDIA's class headers (`clc06f.h`, `clc1c0.h`,
  `clc1b5.h`), the copies' addresses and sizes, and the launch's decoded QMD against what the test program asked for.

The test program (`p106/tests/fakerm/gp10x_driver_test.asm`) is what will run on the rig: `gpu_init`, 64 KiB from
system memory to VRAM and back on the copy engine, then the smoke kernel copied into the code arena and launched with
a completion semaphore and a host semaphore after it.

```sh
# in the p106 build image, with a checkout of open-gpu-kernel-modules at 580.178.04
OGKM=/path/to/ogkm-580.178.04 p106/tests/fakerm/check_fakerm.sh
```

## Results

| Check | Result |
|---|---|
| the program on the fake driver | exit 0, "copy ok", "launch ok"; 0 violations; 1 launch, 2 copies, 6 semaphore releases |
| objects | the 21 expected, in order, all accepted: root, device, subdevice, virtual memory, address space, channel group, context share, ring buffer (VRAM), notifier, compute channel `0xC06F` and `0xC1C0`, notifier, copy channel `0xC06F` and `0xC1B5`, local memory, code arena, init push buffer, the test's four buffers |
| channels | the driver's USERD (`hUserdMemory` 0), 65,536 GPFIFO entries; context share on subcontext 0 |
| controls | GPU id info, perf boost, GID, channel-group schedule, all accepted; no work submit token |
| USERD | both channels' 512 bytes mapped through the device descriptor; found at in-page offsets 0x600 and 0xC00 |
| methods | all 49 defined by the Pascal class headers (26 kinds: host semaphores and `SET_OBJECT`; the copy engine's offsets, length and launch; compute's local memory, windows, program region, SPA version and the two launch methods) |
| copies | 65,536 bytes system memory to VRAM and back, pitch layout, non-pipelined; the program finds the bytes intact |
| launch | QMD 2.1 decoded by NVIDIA's macros: program in the code arena at the smoke kernel's first bytes, grid 2 × 64 threads, 8 registers, one barrier, constant bank 0 (0x150 bytes) with block, grid, windows and both parameters, release0 one word |
| host ISA | `nvrm_gp10x.o`: 1,259 instructions (with several cards), none outside the Kaby Lake Celeron's |
| nine cards (`gp10x_multi_test.asm`, `FAKERM_CARDS=9`) | exit 0, "cards ok: 9", "chain ok"; 0 violations; one client, one UVM address space with 9 GPUs, 9 VA spaces and 18 channels; cards opened in PCI order while the fake driver numbers them the other way round; per card a round trip through VRAM (CPU-mapped on odd cards, so mapped through each card's device after all are open) and one launch with the card's own parameters; 64 KiB handed through all nine cards' VRAM with the CPU between neighbours arrives intact; 36 copies, 72 semaphore releases |
| three cards (`-DN_CARDS=3`, `FAKERM_CARDS=3`) | the same, all checks passed |

**Negative controls** (each a layer with one known mistake; each must be refused):

| Mistake | Refused with |
|---|---|
| the Ampere layer as it is | `TURING_USERMODE_A` does not exist on a GP10x card |
| the 610 driver's channel parameters | 376-byte parameters, NVIDIA's struct is 368 |
| USERD's in-page offset ignored | the front end never sees `GPPut` move: timeout |
| client USERD memory (the Ampere way) | `hUserdMemory` set |
| an asynchronous subcontext | context share flags 1 |
| the copy engine's launch at a wrong method | the program's copy check fails |
| nine cards sharing one high VA window | UVM: an external range overlaps another in the same address space |
| every card's device file taken from the last card opened | card 1's VRAM mapped through card 8's device file |

The fake models three things for several cards: device instances per client, maps only through the object's own
card's device, and UVM external ranges that must not overlap within one address space.

## What the fake cannot show

The fake follows NVIDIA's definitions and source, not a card. Left for the rig (LA13): whether the 580 driver
accepts upstream's call order as the source says (no version check, UVM registration on Pascal), the USERD mapping
and `GPPut` kick on real BAR1 memory, the semaphore timing, the local-memory sizes, the shader actually running
(`out[tid] = tid * 3 + base`), and the error paths of a real failure.
