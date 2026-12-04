# Port log

One entry per step: what was done, how it was tested, what worked and what did not. Newest last. Times are CET.
The build host for these steps is an x86-64 Linux machine with Docker and no GPU (Intel Core i7-14700, Ubuntu 26.04).

## 2026-12-02 22:29–22:36: the build and check image

**What:** `p106/docker/Dockerfile`: `nvidia/cuda:12.9.2-devel-ubuntu24.04` (the CUDA image Miner Llama's rig builds
use) plus Ubuntu 24.04's `nasm`, `binutils`, `make`, `python3`, `python3-numpy`, `qemu-user`, `git`, `file`, `xxd`,
`curl`. Tool versions in the image: NASM 2.16.01, GNU ld 2.42, Python 3.12.3, qemu-x86_64 8.2.2, and CUDA 12.9's
`nvdisasm`, `cuobjdump` and `ptxas` (build `cuda_12.9.r12.9`). `RIG_CPU` holds the qemu CPU model of the rig's Celeron
3865U: `Skylake-Client-v1` without AVX, AVX2, FMA, F16C, BMI1, BMI2, AVX-512, TSX and MPX.

**Test 1, the emulated rig CPU** (`p106/tests/isa_probe.sh`): one instruction per extension, run natively and under
`qemu-x86_64 -cpu "$RIG_CPU"`. **PASS.**

| Probe | Native | Rig CPU (qemu) | Expected |
|---|---:|---:|---:|
| SSE2 `paddd` | 0 | 0 | 0 |
| SSSE3 `pmaddubsw` | 0 | 0 | 0 |
| SSE4.1 `pmulld` | 0 | 0 | 0 |
| SSE4.2 `crc32` | 0 | 0 | 0 |
| POPCNT | 0 | 0 | 0 |
| LZCNT | 0 | 0 | 0 |
| MOVBE | 0 | 0 | 0 |
| AVX `vaddps ymm` | 0 | 132 (SIGILL) | 132 |
| AVX2 `vpaddd ymm` | 0 | 132 | 132 |
| FMA `vfmadd231ps` | 0 | 132 | 132 |
| F16C `vcvtph2ps` | 0 | 132 | 132 |
| BMI1 `andn` | 0 | 132 | 132 |
| BMI2 `shlx` | 0 | 132 | 132 |

So qemu with `RIG_CPU` refuses exactly what the Celeron lacks and can be trusted to find such instructions in the
engine (the host-code port's test).

**Test 2, upstream's engine builds and CPU tests** (`p106/tests/check_upstream.sh`, at upstream `cb3d23c` plus the
fix below). **PASS.**

| Binary | Bytes | Static, non-executable stack |
|---|---:|---|
| `asm-llm-gpu` (dense Qwen3) | 324,112 | yes |
| `qwen35` (Qwen3.5/3.6 MoE) | 446,056 | yes |
| `multi-arch` | 328,248 | yes |
| `asm-llm-server` | 50,128 | yes |
| `llm-asm` (CLI) | 50,976 | yes |
| `asm-llm-gpu-os` (PID-1 boot program) | 336,320 | yes |

Test suites: `runtime/http-server` passed, `runtime/cli` passed (17 tests), `runtime/scheduler` passed (including
2,000 sampled speculative chains against exact rational probabilities). The bare-metal `BOOTX64.EFI` is left out: it
embeds a model from the upstream author's local path and drives Ampere GPUs only.

**What did not work at first, and the fixes:**
- `asm-llm-gpu-os` did not assemble with NASM 2.16.01: `pid1_gpu_os.asm` used `[rel symbol + rbx]` three times, which
  cannot be RIP-relative, and the build's `-Werror` turns NASM's warning into an error. Upstream's CI builds only phases
  01–03 and 06, so it never assembles `00-engine`. Fixed by splitting each into `lea rbp, [rel symbol]` and
  `add rbp, rbx` (the same address; the flags `add` sets are overwritten two instructions later).
- The HTTP server's tests call `curl`; added to the image.

## 2026-12-02 22:37–22:42: the driver ABI, 580.178.04 against 610.43.02

**What:** `p106/tools/abi_oracle.py` compiles the 183 driver-ABI values the engine hard-codes against NVIDIA's headers
of both versions; `p106/nvrm/nvrm_consts_r580.inc` holds the 580 values and the Pascal classes. Details:
[driver_abi_580.md](driver_abi_580.md).

**Tests:** the engine's constants equal the 610.43.02 headers in all 183 values (the control); 580.178.04 differs in 4,
all in `NV_CHANNEL_ALLOC_PARAMS` (610 inserted `hHandleVASpace`); the engine plus `nvrm_consts_r580.inc` equals
580.178.04 in all 183; NASM assembles the override file to the expected values. The 580 driver source shows no required
version-string check before allocations. **PASS.**

**What did not work at first:** the map-memory wrapper struct is in `nv-unix-nvos-params-wrappers.h`, not
`nv-ioctl.h` (one more include); git refused to update a checkout owned by another user until run with a per-command
`safe.directory`.

## 2026-12-02 22:43–22:57: Pascal machine code, corpus and learned encoder

**What:** every sm_61 instruction of Miner Llama v5's build (`2d839da1d`, 206 cubins, 10,075 functions, 9,939,852
instructions) paired with its 64-bit word (`tools/sm61/corpus.py`), and an encoder learned per instruction form
(`tools/sm61/learn.py`). Details: [sm61_encoding.md](sm61_encoding.md).

**Tests:** control words decoded and re-encoded exactly (3,313,284); every distinct instruction re-encoded exactly
(527,565 then; 527,837 after the import step's sampling change); held-out instructions 104,720 exact, 302 refused,
**0 wrong** (104,683, 304, 0 after the import step). **PASS.**

**What did not work at first:** nvdisasm's `(*"BRANCH_TARGETS …"*)` annotations split forms; unchecked operands gave
4,607 wrong held-out encodings; branch and float forms needed the bundle-start rule and float readings of integers;
coincidental placements took two more rounds (5, then 1, then 0 wrong). No fatbins were found outside `.nv_fatbin`:
the hand-written PTX kernels are not in this build.

## 2026-12-02 22:58–23:20: importing compiled kernels as NASM source

**What:** `tools/sm61/gen_nasm.py` (the macro library, `00-engine/kernels/sm61/sass_sm61_forms.inc`, 3,301 macros) and
`tools/sm61/import_cubin.py` (a cubin as NASM source, checked by reassembling). Details: [sm61_import.md](sm61_import.md).

**Tests:** all 206 cubins of Miner Llama v5's build rebuild byte for byte with NASM; 9,939,825 of 9,939,852 instructions
as macros, 27 raw; `tests/check_import_example.sh` passes; held-out encoding still 0 wrong. **PASS.**

**What did not work at first:** `k0` is an AVX-512 register name in NASM; a 90 MB library (per-bit checks); 612,075
raw instructions until novelty sampling and same-shift fields.

## 2026-12-02 23:20–23:31: the engine's host code on the rig's CPU

**What:** an SSE2 (Kaby Lake Celeron) build of the host programs the Flash-Next engine is built from: `qwen35`'s
host, the HTTP server, the CLI, the shared maths and the GGUF loader; exact FP16 conversions without F16C
(`shared/f16_sse2.inc`); an ISA profile `kbl` in `scripts/check_isa.py`. Details: [host_kbl.md](host_kbl.md).

**Tests:** `tests/check_host_kbl.sh` PASS: 0 offending instructions in every program; maths, loader (byte-exact) and
CLI tests pass natively and under the rig CPU; FP16 conversions match F16C on all 65,536 + 4,294,967,296 inputs; row
packers identical to the AVX2+F16C build. Default AVX2 builds byte-identical to before.

**What did not work at first:** `-DSSE2` was never passed to the Linux objects (caught by SIGILL under qemu); the SSE2
matmul was never linked; upstream's half-to-float leaves signalling NaNs unquieted (256 groups), fixed in `H2F4S`.

## 2026-12-02 23:32–23:39: the Pascal launch layer and the smoke kernel

**What:** `00-engine/kernels/sm61/gp10x_launch.asm`: Pascal launch descriptors (QMD 2.1, field table
`qmd_v02_01.inc` generated by `tools/gen_qmd.py` from NVIDIA's `clc1c0qmd.h`) with the settings Mesa's nouveau uses
on GP100 and later, the one-time compute setup, launch, host semaphore release and acquire, and GPFIFO entries in
nouveau's form. `00-engine/kernels/sm61/smoke_sm61.asm`: the first-light kernel (`out[tid] = tid * 3 + base`), written
in PTX, scheduled by ptxas, imported as NASM. Details: [launch_gp10x.md](launch_gp10x.md).

**Tests:** `tests/check_launch.sh`: 1,108,000 bytes of descriptors and command words identical to a C reference built
on NVIDIA's headers (`clc1c0qmd.h`, `clc1c0.h`, `clc06f.h`, `cl906f.h`) and Mesa's recipe; a corrupted field position
and a corrupted method offset each make it fail (negative controls); the smoke kernel rebuilds ptxas's bytes. **PASS.**
Running it needs a P106 (QUEUES rows LA12/LA13).

## 2026-12-02 23:39–23:42: what compiled kernels read from constant bank 0

**What:** the reserved first 0x140 bytes of constant bank 0, mapped by compiling probe kernels with ptxas
([cbuf0_layout.md](cbuf0_layout.md)), and `gp10x_fill_cbuf0`, which fills it per launch.

**Tests:** `tests/cbuf0_test.py` re-derives the offsets from ptxas and checks the fill for 2,000 random launches (12
values each): PASS. One offset Miner Llama's kernels read (`0x10c`) is not identified yet.

## 2026-12-02 23:43–23:47: Flash-Next's graph, written down

**What:** [flash_next_graph.md](flash_next_graph.md): the model's dimensions (from its GGUF keys as the project
recorded them), one token through the trunk (embedding, four hyper-connection streams, the boundary cast, mixes and
combines around every block), the Gated DeltaNet, attention (with the sparse indexer) and MoE blocks, the n-gram
table at layer 1, the MTP draft, every ggml operation with its CUDA entry and source file in Miner Llama, and the host's
share.

**How it was checked:** shapes against the tensor definitions in `load_arch_tensors` and against the project's
recorded tensor sizes (`attn_qkv` 10,240 × 2,560, `ssm_out` 2,560 × 6,144); every CUDA file named exists in the fork
at `2d839da1d` (one wrong guess, a `sampling*.cu`, was replaced by the real source: the on-card sampler is a ggml
graph from `src/llama-sampler.cpp`). Which kernels run, and their times, need the rig's census (QUEUES LA03).

## 2026-12-03 00:55–01:11: the Pascal driver layer, on a fake driver

**What:** `00-engine/kernels/sm61/nvrm_gp10x.asm`, upstream's Ampere driver layer with the Pascal changes: the 580
driver's channel parameters, Pascal's classes, no usermode doorbell or submit token (`GPPut` is the kick), the
driver's own USERD mapped per channel (client USERD is Volta and later, found in NVIDIA's 580 source), GPFIFO entries
at main level, `SEMAPHOREA`–`D`, subcontext 0, a 16 MiB code arena as `SET_PROGRAM_REGION`, Mesa's GP100 compute
setup. Details: [driver_gp10x.md](driver_gp10x.md).

**Tests:** `tests/fakerm/check_fakerm.sh`: a fake NVIDIA driver and GPU front end (`fakerm.c`, under `ptrace`,
compiled against NVIDIA's 580.178.04 headers) runs `tests/fakerm/gp10x_driver_test.asm`: init, a 64 KiB round trip
through VRAM, one QMD launch with its semaphores. **PASS:** 0 violations, 21 objects in order, 49 methods all defined
by the Pascal class headers, the QMD decoded by NVIDIA's macros as asked. Six negative controls (the Ampere layer, the
610 struct, the USERD offset dropped, client USERD, an async subcontext, a wrong copy method) are each refused.

**What did not work at first:** the checker's method list missed `clc1c0.h`'s methods (defined without parentheses);
two control ids were guessed wrong in the checker (the fake itself takes them from NVIDIA's headers).

## 2026-12-02 23:47 – 2026-12-03 01:16: the sm_61 hazard checker (the driver layer was done in between)

**What:** `tools/sm61/sched.py` learns Pascal's scheduling rules from Miner Llama v5's compiler-scheduled sm_61 code
(latencies per producer form and reader class, which opcodes are variable-latency, how much later each reader class
reads its operands) and checks control words: fixed-latency distances, write and read barriers (counting, with
`DEPBAR.LE`), in-order memory queues, timed variable-latency results, exclusive predicates. Committed rules:
`tools/sm61/model/sched_rules.json.gz`. Details: [sm61_hazards.md](sm61_hazards.md).

**Tests:** negative controls (one stall cycle removed, one barrier wait removed, one read-barrier wait removed on
schedules the checker passed): 3,000 of 3,000 caught in each. False alarms on compiler output: 910 in 9,939,852
instructions with all-code rules; 2,640 in 5,212,878 held-out instructions with half-code rules.

**What did not work at first:** a barrier set twice before a wait looked like a hazard (barriers count); readers
read operands at different times (pair latencies, store data apart from addresses); first-reader-only learning missed
legal closer readers; every-reader learning with pairs overriding the producer's latency quadrupled held-out false
alarms (10,731), fixed by letting a pair only lower a latency (2,640).

## 2026-12-03 01:13–01:21: nine cards in one process

**What:** `nvrm_gp10x.asm` now drives up to 12 cards in one process, as CUDA does: one client and one UVM address
space opened by the first `gpu_init`, then per card its objects, channels and memory, a context per card
(`gpu_select`), VA windows per card (low 4 GiB apart, high 64 GiB apart), and each mapping through the selected card's
own device file. Details: [driver_gp10x.md](driver_gp10x.md), "Several cards in one process".

**Tests:** `tests/fakerm/check_fakerm.sh` with `gp10x_multi_test.asm` on 9 and on 3 fake cards (numbered by the fake
driver in the reverse of PCI order): every card initialised, a round trip through each card's VRAM, one launch per
card, 64 KiB handed through all nine cards and back intact; 0 violations. Two new negative controls (one shared high
VA window; every card's device file taken from the last card opened) are refused, with the six earlier ones.

**What did not work at first:** the fake driver never reused closed descriptor numbers and ran out at nine cards; the
first form of the shared-window control passed, because CPU-mapped memory lives in the low window: the fake now
checks UVM external ranges for overlap (all cards share one UVM address space), which a real driver refuses.

## 2026-12-03 01:24–01:33: what each compiled kernel needs at launch

**What:** `tools/sm61/kernel_meta.py` reads registers, barriers, shared and local memory, stacks, constant banks,
parameters, global data and relocations from the cubins without CUDA. Details: [kernel_meta.md](kernel_meta.md).

**Tests:** `tests/check_kernel_meta.sh`: all 10,075 kernels of the 206 cubins equal to `cuobjdump -res-usage`, all
298,752 `.nv.info` records equal to `cuobjdump -elf`, barrier counts equal to the code's `BAR` instructions. **PASS.**

**Found:** launches need constant banks 2 (4,284 kernels) and 4 (every module: addresses of the IQ grids and
`kvalues_*` tables, filled by relocation), 27–28 KB of global data per module, and a `vprintf` stub; the launch layer
binds only bank 0 so far (new row LA26). **What did not work at first:** three attribute ids guessed wrong (the check
named them); stack records sit in the module's `.nv.info`, not the kernel's; cuobjdump's LOCAL excludes the stack.

## 2026-12-03 01:34–01:43: loading compiled kernels and launching them with all their banks

**What:** `gp10x_qmd_bind_cbuf` (constant banks 0–7 in the QMD), `tools/sm61/gen_module.py` (a cubin as a NASM module
image: code, launch needs, global data, banks, relocations) and `00-engine/kernels/sm61/gp10x_module.asm` (load an
image onto a card, fill a kernel's QMD with every bank it reads). Details: [module_loader.md](module_loader.md).

**Tests:** `check_launch.sh`: 2,000 more random QMDs with extra banks identical to NVIDIA's indexed fields.
`check_fakerm.sh` with two real cubins (8 and 11 kernels): each kernel launched once on the fake GPU, its registers,
barriers, memory sizes, bank 2 bytes and relocated bank 4 matching the cubin. Four loader mistakes are each refused for
that mistake. **PASS.**

**What did not work at first:** two kernels of one template share their first 256 bytes of code, so the checker
matched launches to kernels by 256 bytes ambiguously; it now compares 16 KiB and takes identical kernels in order.

## 2026-12-03 01:44–01:50: the CPU-free hop between cards

**What:** `gpu_share` (a system-memory buffer of one card made visible to another: RM duplicate, DMA map, UVM map),
`gp10x_push_copy` (copy-engine commands for a push buffer), and `tests/fakerm/gp10x_hop_test.asm`: 64 KiB from card 0
through every card to the last, each card waiting on a semaphore in the hop buffer before it, no CPU step. Details:
[hops.md](hops.md).

**Tests:** `check_launch.sh`: 500 copy records identical to NVIDIA's `clc1b5.h` fields. `check_fakerm.sh`: the hop on
9 and 3 fake cards, bytes intact, 0 violations, every card held by its semaphore; four hop mistakes refused. **PASS.**

**What did not work at first:** the fake GPU ran channels in card order, so no card ever had to wait and a hop with
the wait removed passed; it now runs them last-made first. It also could not resume an acquire inside a multi-method
header (fixed). The 610-struct control was rewritten to change only the channel fields.

## 2026-12-03 01:51–01:54: which card each layer goes to

**What:** `00-engine/kernels/sm61/gp10x_split.asm`, llama.cpp's layer split in NASM with the same float32 steps
(the first piece of LA31, the loader). Details: [layer_split.md](layer_split.md).

**Tests:** `tests/split/check_split.sh`: 20,002 cases byte-identical to llama.cpp's split code (compiled from its own
lines); the v5 preset's split gives the rig logs' layer counts (6, 6, 6, 6, 5, 6, 5, 6, 3); a `lower_bound` variant is
refused. **PASS.** Found on the way: the rig logs record Flash-Next's metadata keys and its tensor types (202 Q2_0,
387 BF16, 388 F32, 91 Q3_K and nine more types), but not each tensor's type, so the per-tensor placement test waits
for the files.

## 2026-12-03 01:55–02:00: reading the Swift GGUF's three shards

**What:** `00-engine/kernels/sm61/gguf_p106.asm` (GGUF split over shards: metadata, tensor table with shard, offset
and size), `ggml_types.inc` from Miner Llama's gguf-py by `tools/gen_ggml_types.py` (Q2_0 included). Details:
[gguf_reader.md](gguf_reader.md).

**Tests:** `tests/gguf/check_gguf.sh`: a three-shard Flash-Next-like model and a one-file model with every value type,
both written by gguf-py, read identically to gguf-py's reader; a missing shard and a wrong `split.no` refused. **PASS.**
**What did not work at first:** arrays of 64-bit values were refused as nested arrays.

## 2026-12-03 02:00–02:02: the n-gram table rows each token reads

**What:** `00-engine/kernels/sm61/gp10x_ple.asm`, the host's share of Flash-Next's n-gram step: the 16 row indices
a token reads from the table on the SSD, from Miner Llama's `token_rows`. Details: [ngram_rows.md](ngram_rows.md).

**Tests:** `tests/ple/check_ple.sh`: 200,000 tokens, 3,399,382 rows identical to Miner Llama's function compiled as it
is; a version without the end-of-sequence cut is refused. **PASS.** **What did not work at first:** the test harness's
input buffer was smaller than the records, so it stopped early (enlarged).

## 2026-12-03 02:03–02:08: the first-light kit

**What:** `p106/rig/`: `build_first_light.sh` (the test programs for nine cards, two module tests, NVIDIA's status
names, one tarball), `first_light.sh` (runs them under a time limit and says what failed: the `gpu_init` step and the
driver's status name, or the step it hung at). `gpu_init` gained step markers and a progress report on stderr
(`-v`); the tests print one failure line format. The fake driver can refuse a class or never run a channel, to test
the reports. Details: [first_light.md](first_light.md).

**Tests:** `rig/check_first_light.sh` on the fake driver: the dry run passes on nine cards; a refused channel class is
reported as "failed at step 23: allocating the compute channel; RM said NV_ERR_INVALID_CLASS"; a card that never runs
its channel as a hang after `gpu_init` step 35. **PASS.** `check_fakerm.sh` and `check_launch.sh` pass after the changes.

**What did not work at first:** the tests print the two hex values with no space between them, which the first
parser missed; Ubuntu's default awk has no `strtonum` (the status table now holds decimal codes); the Ampere control
needed a stub for the new progress switch.

## 2026-12-03 02:10–02:14: putting the tensors on the cards

**What:** `00-engine/kernels/sm61/gp10x_load.asm`: each tensor placed by llama.cpp's classes (layer n's card, the output
layer's card, or the host for the input layer), one VRAM allocation per card, bytes streamed from the mapped shards
through a double-buffered staging area by each card's copy engine. Details: [loader.md](loader.md).

**Tests:** `tests/load/check_load.sh` on nine fake cards: a three-shard, 149-tensor model (91.9 MB) loads with every
tensor where llama.cpp puts it and every byte read back identical; refilling a staging half early (136 tensors
differ) and the output tensors on card 0 are refused. **PASS.** **What did not work at first:** the test program kept
values below the stack pointer across calls (caught before the first run); an address scale of 16 does not exist.

## 2026-12-03 02:14–02:16: the kit's model step; flushed copies

**What:** the first-light kit gained `gp10x_load_test` as an optional step (`MODEL=<first shard>`) for the Swift files
on the rig; `gpu_dma_copy` now sets the copy engine's flush bit, as `gp10x_push_copy` does, so a copy into host
memory is seen before the semaphore that follows it.

**Tests:** `rig/check_first_light.sh` with the model step: a three-shard model loaded on nine fake cards through the
runner, all verified; `check_fakerm.sh` (both module cubins) passes. A run with cubin 102 alone showed that the
loader's controls need a module with static shared memory and a bank 2 (noted in the script).

## 2026-12-03 02:17–02:26: one command for every no-card check

**What:** `p106/tests/check_all.sh` runs the port's twelve checks that need no card (skipping, by name, those whose
inputs are not given); the hazard check asserts the recorded baseline (at most 910 alarms on Miner Llama's code).

**Tests:** on the build host: 11 checks passed in one run (about 3.5 minutes; the kernel table is the slowest at
136 s), and the hazard baseline on its own: 910 findings, as recorded. **PASS.**

## 2026-12-03 02:26–02:28: the kernels by family and operation

**What:** `tools/sm61/kernel_families.py` and `docs/tables/kernel_families.tsv`: Miner Llama's 10,075 compiled kernels in
927 families, each with the Flash-Next operation it serves, its instantiations, cubins and largest resources. Details:
[kernel_families.md](kernel_families.md). **Checked:** the families add up to all 10,075 kernels; 9,164 serve the
graph's operations. The census on the rig (LA03) will say which instantiations run.

## 2026-12-03 02:29–02:30: the sampler's random draws

**What:** `00-engine/kernels/sm61/gp10x_rng.asm`: MT19937, libstdc++'s uniform double draw cast to float, and Miner
Llama's position-keyed seeding, so the port hands its cards the same random numbers Miner Llama does. Details:
[sampler_draws.md](sampler_draws.md).

**Tests:** `tests/rng/check_rng.sh`: 650,622 values identical to libstdc++ and Miner Llama's functions; dropping the
low generator output is refused. **PASS** on the first run.

## 2026-12-03 02:31–02:33: the micro-batch taper

**What:** `00-engine/kernels/sm61/gp10x_taper.asm`: Miner Llama's micro-batch plan (`--ubatch-taper`, the v5 preset's
`short=600:64` with `-ub 512`), so a prompt is cut where Miner Llama cuts it. Details: [ubatch_taper.md](ubatch_taper.md).

**Tests:** `tests/taper/check_taper.sh`: 60,000 calls identical to Miner Llama's `llama_ubatch_taper_plan` compiled
from its source; swapped halves refused. **PASS** on the first run.

## 2026-12-03 02:35–02:39: a card's launch graph

**What:** `00-engine/kernels/sm61/gp10x_graph.asm`: launch descriptors and constant banks of a pass built once in VRAM,
per run only the changing parameters patched and one push buffer (launch, wait for idle, ..., release) submitted.
Details: [launch_graph.md](launch_graph.md).

**Tests:** `check_fakerm.sh`, graph part: 11 real kernels in one graph, three runs, every launch with its run's patched
value, built once, waits between launches, bank 0 reloaded; no waits and skipped patches are refused. **PASS.**
**What did not work at first:** `NVC1C0_WAIT_FOR_IDLE` was missing from the launch include.

## 2026-12-03 02:40–02:50: a compiled kernel with real data, for the rig

**What:** module images carry each kernel's name and `gp10x_module_find` looks one up; `tests/fakerm/gp10x_fill_test.asm`
runs Miner Llama's `fill_kernel<float>` (cubin 124) over 65,536 floats of VRAM and reads every value back. It replaces
the zero-parameter module tests in the first-light kit: on a card those would read address 0 and kill the channel.
The fake driver now exits with the program's own status when it saw nothing wrong (99 when it did).

**Tests:** `check_fakerm.sh` (`FILL_CUBIN`): the kernel found by name and launched with the parameters it was given,
reported as not written because the fake GPU runs no kernels; `check_first_light.sh`: the dry run passes with it;
`check_all.sh`: all fourteen checks pass, the hazard baseline included. **PASS.**

## 2026-12-03 02:51–02:52: the smoke kernel's output, checked on a card

**What:** `gp10x_driver_test` now also checks what the smoke kernel wrote (`out[tid] = tid * 3 + 7` for tid 0–63):
on a card that proves the hand-assembled machine code, the parameters in constant bank 0 and the stack pointer; the
kit's step 1 asks for it on a rig ("smoke output: ok"), the dry run only for the launch. **Tests:** `check_fakerm.sh`
(the fake GPU leaves the output untouched: "not written", exit 0) and `check_first_light.sh` pass. **PASS.**

## 2026-12-03 02:53–03:07: the host's own costs, ready for the rig (LA14)

**What:** `p106/bench/host_costs.asm` (system call, futex wake, futex round trip between two threads, copy and read
bandwidth at one and two threads, the TSC rate) and `run_host_costs.sh` (at the energy-performance preference as found
and at `performance`, restored after), added to the first-light kit and to `check_all.sh`. Details:
[host_costs.md](host_costs.md).

**Tests:** `bench/check_host_costs.sh`: only the Celeron's instructions; every measure runs natively and under the rig's
CPU model. **PASS.** **What did not work at first:** under qemu the round trip hung: qemu-user creates a thread only
with `CLONE_SYSVSEM` in the clone flags (upstream's thread pool lacks it too).

## 2026-12-03 03:09–03:12: instruction latencies, ready for the rig (LA23)

**What:** `tools/sm61/gen_timing.py` (45 timing kernels: IADD, FFMA, XMAD chains at stall 1–15, written with the port's
macros) and `bench/sm61_timing.asm` (runs them, reports each instruction's smallest right stall); in the first-light
kit and `check_all.sh`. Details: [instruction_timing.md](instruction_timing.md).

**Tests:** `bench/check_timing.sh`: `nvdisasm` reads all 45 kernels as intended; the program launches all 45 on the fake
driver (not run there). **PASS.** The learned IADD → IADD distance is 2 cycles, the others 6: for the card to settle.
**What did not work at first:** the check sliced the kernels 1,024 bytes apart instead of 768.

## 2026-12-03 03:12–03:18: the timing kernels cover 14 instructions (LA23)

**What:** `gen_timing.py` now writes 210 kernels: counting chains for IADD, FFMA, XMAD, IDP.4A, ISCADD and FADD.FTZ,
and identity steps paired with IADD for MOV, PRMT, SEL, IMNMX, LOP.OR, LOP3, BFE and SHL (the IADD counts only when
the identity step's stall covered its latency). It writes the instruction names beside the kernels, and
`sm61_timing.asm` reads them from there. Details: [instruction_timing.md](instruction_timing.md).

**Tests:** `bench/check_timing.sh` checks both shapes through `nvdisasm` (every step at its stall, every paired IADD at
15) and launches all 210 on the fake driver. **PASS.** **What did not work at first:** five operand choices fell
outside the learned encoder's guards (unpredicated FADD, BFE of 32 bits, IMNMX with a large immediate, LOP3 LUT 0xF0,
SHF.R.W by 0) and the assembler refused them; four were replaced by forms the encoder saw (FADD.FTZ, BFE of 31 bits,
IMNMX of two registers, LUT 0x5E), SHF.R.W was dropped until it has a form of its own.

## 2026-12-03 03:19–03:30: glibc's `expf`, bit for bit, for the host samplers (part of LA40)

**What:** `00-engine/kernels/sm61/gp10x_expf.asm`, glibc 2.39's `expf` as the rig's Celeron runs it (the SSE2 build;
the table and constants read out of the image's `libm.so.6`). The MTP draft's host sampler and the target's host path
take their softmax through it, so the speculative draws need it exact. Details: [host_expf.md](host_expf.md).

**Tests:** `tests/expf/check_expf.sh`: all 4,294,967,296 floats identical to glibc's SSE2 build; slices under qemu with
the rig's CPU model identical; glibc's own FMA build differs on 2 inputs (so the check sees one bit, and the rig's
choice of build matters); a port with one term changed is refused. **PASS.** **What did not work at first:** NASM
refuses a RIP-relative address with an index register (`[rel tab + rcx*8]`); the table address goes through `lea`.

## 2026-12-03 03:30–03:40: the speculative step's host part, bit for bit (part of LA40)

**What:** `00-engine/kernels/sm61/gp10x_spec.asm`: the MTP draft's host sampler (top_k(10) with libstdc++'s heap
partial sort, temperature, dist with glibc's `expf`), the verifier's token-by-token rejection (accept with probability
min(1, p/q), else one draw from the residual; `LLAMA_SPEC_REJECT_STOP`), and their seeds (the request's seed XOR
0x85ebca6b for the draft, XOR 0x9e3779b9 for the verifier). `gp10x_rng.asm` gained the double and float uniform
draws they use. Details: [spec_draws.md](spec_draws.md).

**Tests:** `tests/spec/check_spec.sh` against the fork's own six functions, copied verbatim from the v5 build's commit
with stubs for the context: 20,000 draft samples and 20,000 verify steps identical (ties, −inf logits, grammar masks,
end-of-generation stops, generators mid-stream), 4,000 more under the rig's CPU model; four controls refused; the
sampler-draws check still passes. **PASS.** **What did not work at first:** one control (the residual walk stopping at
u < 0 instead of u ≤ 0) was accepted: random inputs never make u exactly 0, so it could not tell; replaced by a
control the inputs do exercise (the grammar's rescaling left out).

## 2026-12-03 03:41–03:50: variable-latency instructions timed by the clock (LA23)

**What:** `gen_timing.py --variable` (34 kernels: MUFU.RCP/RSQ/SQRT/EX2/LG2/SIN/COS, POPC, FLO, the I2F+F2I round
trip, SHFL.IDX, BAR.SYNC, LDS, LDG.E and LDG.E.CI from VRAM and from host memory, each a chain of 16 and of 32
dependent steps on scoreboard 0) and `bench/sm61_vtiming.asm`, which reports (clock for 32 − clock for 16) / 16 per
instruction; the loads chase a word holding its own address, so none can fault. In the first-light kit after the
fixed-latency step. Details: [instruction_timing.md](instruction_timing.md).

**Tests:** `bench/check_timing.sh` (with `check_vtiming.py`): every chain read back as intended with its barriers;
the hazard checker finds nothing; with the waits removed it finds 878 hazards (the control); 34 launches on the fake
driver. The kit's dry run passes with the new step. **PASS.** **What did not work at first:** my read-back looked for
the final wait on the clock read while the kernel put it on the NOP before it (moved to the clock read), and stripping
a predicate with `lstrip` also ate POPC's P.

## 2026-12-03 03:51–04:11: dual issue in the hazard checker (LA24)

**What:** `tools/sm61/dual.py` and `model/dual_rules.json`: which instruction pairs ptxas issues together (stall 0 with
the yield bit), learned from Miner Llama v5's code, and a check for hand-written kernels (stall 0 unmarked, three in
one issue, a pair ptxas never formed, a second that reads the first's result). Details:
[sm61_hazards.md](sm61_hazards.md), "Dual issue".

**Tests:** `tests/check_dual.sh`: held-out false alarms 46 in 5,212,878 instructions; four controls caught 3,000 of
3,000 each; the committed rules pass all 9,939,852 instructions. **PASS.** **What did not work at first:** requiring the
exact (first, second) pairs seen gave 6,197 held-out false alarms; any learned first beside any learned second gives
46 and still catches every control. The check script first misread a two-word control name.

## 2026-12-03 04:12–04:20: the tokenizer's text split, as Miner Llama splits it

**What:** a comparison of upstream's Qwen3.5 pre-split (`host_tokenizer.asm`'s `encode_text`, included unchanged)
with the fork's `unicode_regex_split` for Flash-Next's `qwen35` pre-tokenizer; and, from what it found,
`00-engine/kernels/sm61/qwen35_unicode/unicode.inc`, the character classes generated from the fork's own Unicode
tables (`p106/tools/gen_unicode_classes.py`). Details: [pretokenizer.md](pretokenizer.md).

**Tests:** `tests/pretok/check_pretok.sh`: every code point in five contexts, 50,000 generated texts and 8,758
agent-check texts split the same; a control with Qwen2's expression differs on 15,042 of 20,000. **PASS.** **What did
not work at first:** with upstream's own table (Unicode 16.0.0), 4,433 code points split differently: characters newer
than the fork's tables (U+0897, U+1C89 …) are letters to upstream and unassigned to llama.cpp. Random texts never hit
them; only the every-code-point probe did.

## 2026-12-03 04:21–04:27: the tokenizer's BPE merges (LA44)

**What:** a check of upstream's merge engine (`shared/tokenizer.asm`) on llama.cpp's Qwen2 test vocabulary from the
fork (`models/ggml-vocab-qwen2.gguf` and its `.inp`/`.out`), which uses the same plain byte-level BPE as Flash-Next's
`qwen35` vocabulary: `tests/bpe/make_vocab.py`, `bpe_harness.asm` (upstream's `tokenizer_init` and `encode` path,
unchanged), `bpe_test.py`, `bpe_ref.py`. Details: [pretokenizer.md](pretokenizer.md), "The BPE merges".

**Tests:** `tests/bpe/check_bpe.sh`: all 47 test strings give llama.cpp's expected ids; 20,465 generated and
agent-check texts agree with a transcription of llama.cpp's merge loop; two changed engines refused. **PASS.** **What
did not work at first:** gguf-py needs a `yaml` stub to import in the image, and `python3 -I` leaves the script's own
folder off the import path.

## 2026-12-03 04:28–04:34: what reading the n-gram table costs, ready for the rig (LA31r, LA32r)

**What:** `p106/bench/table_reads.asm`: per token, Flash-Next's 16 table rows computed with `gp10x_ple.asm` from the
model's own `qwen4exp.ple.*` keys and read from the mapped table four ways (rows only, cold faults, madvise ahead as
Miner Llama prefetches, warm), with percentiles; in the first-light kit's model step. Details:
[table_reads.md](table_reads.md).

**Tests:** `bench/check_table_reads.sh`: on a test model from gguf-py every row read is the right one (96,000 of
96,000; 14,400 under the rig's CPU model); a table shifted by one row is caught. **PASS.** **What did not work at
first:** NASM takes no 64-bit immediate into memory (the generator's seed goes through a register).

## 2026-12-03 04:34–04:42: special tokens in a rendered prompt (LA44)

**What:** `tests/bpe/special_test.py` and a whole-prompt mode in `bpe_harness.asm`: upstream's `encode_raw` against a
transcription of llama.cpp's tokenize with special tokens parsed, on the test vocabulary with Qwen3.5's 26 added
tokens. Details: [pretokenizer.md](pretokenizer.md), "Special tokens in a rendered prompt".

**Tests:** 20,000 prompt-like texts the same (56,388 special tokens cut out). **PASS.** **What did not work at
first:** (1) the old test file types its 290 `[PAD<n>]` fillers user-defined, and `encode_raw` only finds `<…>`
tokens: 18,260 of 20,000 differed; the fork's converter types such fillers UNUSED today, which llama.cpp skips too, so
the test vocabulary now follows it (the old typing stays as a record line). (2) My generator cut text at 80 bytes and
fed invalid UTF-8 (7,064 differed); prompts are JSON, so the generator now cuts whole characters. Found on the way:
upstream's chat path encodes message text without cutting special tokens, unlike Miner Llama's server; the port must
tokenize the whole rendered prompt (noted for LA42).

## 2026-12-03 04:43–04:48: each pipe's throughput with many warps (LA23)

**What:** `gen_timing.py --throughput` (10 kernels: FFMA, FADD.FTZ, IADD, XMAD, IDP.4A, LOP3, SHL, MUFU.RCP, LDS,
SHFL.IDX; every thread runs 8 independent chains, or 6 on their own scoreboards, and stores its clocks) and
`bench/sm61_throughput.asm` (one block of 1,024 threads per SM; per block the first start and last end; the median
block's thread-instructions per clock per SM); in the first-light kit. Details:
[instruction_timing.md](instruction_timing.md), "Throughput with many warps".

**Tests:** `bench/check_timing.sh` with `check_ttiming.py`: every chain read back as intended; the hazard and
dual-issue checkers find nothing; the fixed-latency kernels made one dependent chain draw 1,785 findings (the
control); 10 launches on the fake driver. **PASS.**

## 2026-12-03 04:48–04:51: the kit's model step checked with the table bench

**What:** the loader check's synthetic model (`tests/load/load_test.py`) now carries small, consistent
`qwen4exp.ple.*` hash constants (16 heads, every row inside its 64-row table), so the first-light kit's model step
(`MODEL=...`) runs both the load and `table_reads` on it in `rig/check_first_light.sh`, which now names both.

**Tests:** `check_first_light.sh` with `GGUFPY`: the model loaded on 9 fake cards and read back, the table step ran;
`check_load.sh` still passes with its controls. **PASS.** **What did not work at first:** adding `table_reads` to the
model step would have failed the suite's kit check, since the synthetic model had no hash constants; and the runner
prints only each step's matching line, which my first grep did not expect.

## 2026-12-03 04:52–04:56: tokens back to text (LA44)

**What:** a decode mode in `tests/bpe/bpe_harness.asm` and `tests/bpe/decode_test.py`: every token of the test
vocabulary (with Qwen3.5's added tokens) through upstream's `decode_token_piece` against a transcription of
llama.cpp's `token_to_piece`. Details: [pretokenizer.md](pretokenizer.md), "Tokens back to text".

**Tests:** 151,643 normal and 12 user-defined tokens give the same bytes. **PASS.** Differences, for the server
(LA42): upstream gives the text of the 14 control tokens and the 290 unused entries, llama.cpp nothing (unless special
text is asked for). **What did not work at first:** my transcription first counted unused entries as normal tokens;
llama.cpp's byte-level case takes no branch for them.

## 2026-12-03 04:56–04:58: the first-light doc follows the kit

**What:** `p106/docs/first_light.md` lists the kit's nine steps as built tonight (the 14-instruction latencies, the
variable-latency and throughput programs, the model load and the table bench) and how to run the host-cost bench.

## 2026-12-03 04:58–05:03: the reference renderer for Miner Llama's prompts (LA42)

**What:** `p106/tools/chat_oracle/render_prompt.cpp` and `build.sh`: the fork's chat layer compiled as it is, with
the server's inputs for the v5 preset transcribed, renders a chat-completions request into Miner Llama's prompt.
Details: [prompt_oracle.md](prompt_oracle.md).

**Tests:** smoke test only (no port renderer exists yet to compare): all 334 requests of two recorded agent-check
sessions render with the stock Qwen3.5 template standing in for Flash-Next's own, and 277 of 333 consecutive prompts
extend the one before. **What did not work at first:** the chat layer takes the fork's own JSON type (`common_json`),
not nlohmann's; `common.cpp` needs `src/*.h`. On the way it was checked again where special tokens are parsed: the
server joins the template's parts and tokenizes the whole prompt with special parsing on
([pretokenizer.md](pretokenizer.md)).

## 2026-12-03 05:03–05:07: the kit's programs scanned as linked; the README and the plan follow the night

**What:** `rig/check_first_light.sh` scans every program in the kit, as linked, with `check_isa.py --profile kbl`
(10 programs, from 423 to 3,357 instructions each: none outside the Kaby Lake Celeron's). The README's overview names
tonight's host parity work, the timing programs and benches, and the prompt oracle. **PASS.**

## 2026-12-03 05:05–05:09: the reference parser for Miner Llama's replies (LA42)

**What:** `render_prompt --parse`: a generated reply split as the server splits it (reasoning, content, tool calls),
with the request's own parser from the fork's chat layer. Details: [prompt_oracle.md](prompt_oracle.md).

**Tests:** smoke test: 334 recorded replies, rebuilt as raw text in the Qwen3-Coder layout, parse back to their
recorded fields; the prompts of the 334 requests are unchanged by the rebuild. **PASS.** **What did not work at
first:** the recorder keeps the reply message itself (not the API's `choices`) and tool calls flat (`name`,
`arguments`); my first smoke script expected the API's shape and found nothing.

## 2026-12-03 05:08–05:12: the hop's time, ready for the rig (LA33r)

**What:** `tests/fakerm/gp10x_hop_test.asm` builds its commands in a routine taking the semaphore value and the size,
and after the checked run times 20 runs at Flash-Next's decode hop size (10,880 bytes) and 20 at 64 KiB, each run's
output cleared before and compared after; it prints the mean and least time a run and the mean a hop. In the kit's
step 3. Details: [hops.md](hops.md), "The hop's time".

**Tests:** the fake-driver suite (9 and 3 cards): every run's bytes arrive, two copies a card in each of the 41 runs,
each card reading the buffer the card before wrote; the hop's four controls still refused. **PASS.** **What did not
work at first:** the suite expected exactly two copies a card; with the timed runs there are 82.

## 2026-12-03 05:12–05:15: what one launch costs from a push buffer, ready for the rig

**What:** `p106/bench/launch_cost.asm`: an exit-only kernel launched 1 to 1,024 times from one push buffer, back to
back and with WAIT_FOR_IDLE after each, timed to the final semaphore (least of 5), with the cost of one more launch;
in the first-light kit (step 7b) and `check_all.sh`. Details: [launch_graph.md](launch_graph.md), "What a launch
costs".

**Tests:** `bench/check_launch_cost.sh` on the fake driver: 12,970 launches, 0 violations, both kinds' lines printed.
**PASS.**

## 2026-12-03 05:15–05:19: the table bench reads Miner Llama's way too

**What:** `table_reads` gained a fifth method, "madvise chunks": Miner Llama's `llama_prefetch` (a chunk of 32
tokens' rows as page ranges, sorted, merged, one `madvise` per merged range, a chunk ahead), inline here where Miner
Llama uses a helper thread. Details: [table_reads.md](table_reads.md).

**Tests:** `bench/check_table_reads.sh`: every row read the right one (128,000 of 128,000; 19,200 under the rig's CPU
model); the shifted table caught. **PASS.**

## 2026-12-03 05:19–05:24: every kernel's parameters by type (for LA32)

**What:** `p106/tools/sm61/kernel_params.py`: the argument types from each kernel's demangled name joined with the
offsets and sizes in its cubin, one line per kernel. Details: [kernel_meta.md](kernel_meta.md), "Each kernel's
parameters, by type".

**Tests:** `tests/check_kernel_params.sh`: all 10,075 kernels' counts, all 181,237 scalar, vector and pointer sizes,
and all 5,390 fully typed kernels' offsets agree with the cubins; a changed size is refused. **PASS.** **What did not
work at first:** 180 kernels' counts differed until template-parameter references (`T2`) and packs (`T5...`) were
resolved, and my layout put `uint3` at 8-byte alignment (it is 4).

## 2026-12-03 05:23–05:27: the parameters named from the fork's sources (for LA32)

**What:** `p106/tools/sm61/kernel_names.py`: every `__global__` declaration in the fork's `ggml/src/ggml-cuda`, matched
to the compiled kernels by name and argument count, names their parameters in the table. Details:
[kernel_meta.md](kernel_meta.md).

**Tests:** in `tests/check_kernel_params.sh` with `LLAMA_TREE`: 10,041 of 10,075 kernels named; the 34 left are CUB
and Thrust kernels; the check fails if one of ggml's own is left. **PASS.** **What did not work at first:** the
scanner took a call inside `__launch_bounds__(...)` for a kernel's name (attribute groups are now skipped whole), and
packs (`src1_ptrs... src1s`) needed expanding.

## 2026-12-03 05:25–05:30: the struct arguments' layouts from the sources (for LA32)

**What:** `p106/tools/sm61/kernel_structs.py`: the 27 struct and enum types ggml's kernels take by value, read from
the fork's sources and laid out by C's rules. Details: [kernel_meta.md](kernel_meta.md), "Struct layouts".

**Tests:** in `tests/check_kernel_params.sh`: all 27 at the cubins' sizes; two fields added in a copy of the source are
caught. **PASS.** **What did not work at first:** three structs derive from another (`struct mmvqp_args_mc :
mmvqp_args`), one enum lives in `ggml.h` outside the CUDA folder, and one field is a bare `unsigned`. My first control
(one `int` of `dmt_args` widened) was accepted: the struct's tail padding absorbs it, so its size stays 80; the control
adds two fields now, and the doc says what size equality cannot see.

## 2026-12-03 05:29–05:33: upstream's HTTP server against the agent check's requests (LA42)

**What:** `p106/tests/server/probe_upstream_server.py`: upstream's server, run with its mock engine (which echoes the
rendered prompt), given one synthetic request per field and shape the agent check uses. Details:
[prompt_oracle.md](prompt_oracle.md), "Upstream's server against that".

**Found:** it refuses `max_tokens` 32,768 (limit 2,048), tool results (role `tool`) and bodies of 64 KiB or more; it
accepts tools, past tool calls and past reasoning but leaves them out of the prompt; and its generation prompt closes
the think block. All 334 recorded agent-check requests are refused as it stands (327 with 400, 7 with 413). **What did
not work at first:** my first reading blamed `tool_calls` for a refusal that came from the `tool` turn after it.

## 2026-12-03 05:33–05:37: each card's PCIe bandwidth, ready for the rig

**What:** `p106/bench/pcie_bw.asm`: 8 MiB host to VRAM and back per card in 1 MiB copy-engine copies, the data
compared, MB/s each way; then all cards' copies submitted together; in the first-light kit (step 3b) and
`check_all.sh`. Details: [loader.md](loader.md), "Each card's PCIe bandwidth".

**Tests:** `bench/check_pcie_bw.sh` on the fake driver with 9 and 3 cards: every card's data back right, 24 copies a
card, no violation; a shifted comparison caught. **PASS.**

## 2026-12-03 05:37–05:43: a compiled arithmetic kernel on real inputs, in the kit

**What:** `tests/fakerm/gp10x_unary_test.asm`: Miner Llama's `unary_op_kernel<&op_relu_sqr, float>` (cubin 51) found by
its mangled name, launched over 65,536 floats in VRAM (mixed signs, magnitudes 2^-50 to 2^60, zeros of both signs),
its output buffer first filled with a marker, every output compared with the CPU's `max(x, 0)²`; parameters placed as
tonight's parameter table gives them (x at 0x140, dst at 0x148, k at 0x150). Kit step 4b
([first_light.md](first_light.md)).

**Tests:** on the fake driver: 1 launch, 3 copies, 0 violations, "its output was not written" (exit 3, as a dry run
must); the kit check passes with it. **PASS.** On a card it is the first check that one of Miner Llama's kernels
computes what the CPU computes.

## 2026-12-03 05:43–05:48: a compiled kernel with a 4-D index on real inputs, in the kit; its check self-tested

**What:** `tests/fakerm/gp10x_scale_test.asm`: Miner Llama's `scale_f32<float>` (cubin 34) over a 64 × 6 × 5 × 34
tensor written into rows padded to 72 floats, through its three fast-division constants (computed as ggml's
`init_fastdiv_values` does) and six strides; every value checked where the CPU puts it, the padding checked untouched.
Kit step 4c. A `-DSELFTEST` build emulates the kernel on the CPU from its own parameter block, so the reference, the
constants and the check run on the fake driver too (`tests/fakerm/check_kernel_tests.sh`, in `check_all.sh`).

**Tests:** the self-test build passes (65,280 values where the CPU puts them, padding untouched); one value off by its
last bit is reported; the dry run launches once with no violation. **PASS.** **What did not work at first:** the
first dimensions were powers of two, whose fast-division multipliers are trivial (1), so they would not have tested
the constants; the tensor is 64 × 6 × 5 × 34 now.
The relu_sqr test got the same self-test build (05:48): its emulation and check agree on all 65,536 values, and one
corrupted value is reported.

## 2026-12-03 05:48–06:00: the activation quantizer on Flash-Next's row length, in the kit; the fork builds with fast math

**What:** `tests/fakerm/gp10x_quant_test.asm`: Miner Llama's `quantize_q8_1` (cubin 30), the kernel that turns
activations into the 8-bit blocks every quantized matrix product reads, over rows of 2,560 (2,500 values, so each row
has a partial block and an all-zero block), 4 × 3 × 2 rows through its strides and a fast-division constant; 69,120
output bytes. Kit step 4d ([first_light.md](first_light.md)), self-tested in `check_kernel_tests.sh`.

**Found:** the fork compiles its CUDA code with `-use_fast_math` (`ggml-cuda/CMakeLists.txt`), and the cubin shows
what that does to this kernel: d = amax / 127 is `FMUL32I` by 0.0078740157 (1/127 rounded to a float), and x / d is
x × `MUFU.RCP`(d), an approximate reciprocal (within 1 ulp, by an algorithm the CPU cannot reproduce bit for bit);
roundf is trunc(t + copysign(0.5, t)) added toward zero, which is exact. So a CPU reference cannot match every byte
by dividing. The check takes what can be exact (d's half, d·sum's half from the card's own q's) bit for bit, every q
exactly roundf(x / d) except within 4 ulp of a rounding boundary, where either neighbour passes. Every kernel I port
that divides has the same property, and the bit-exact rule for the port's own kernels has to say which reciprocal it
means.

**Tests:** the self-test build (the kernel's arithmetic with a correctly rounded reciprocal) passes all 69,120 bytes,
744 planted ties counted; one corrupted q is refused (byte 261); a build that rounds the 744 ties the other way passes
and says so; the dry run launches once with no violation; the kit check passes (19 files). **PASS.** **What did not
work at first:** the first reference divided (`divss`), which the card does not; `andps` with a memory operand faulted
(it needs 16-byte alignment); `near` is a NASM keyword; random inputs put no value near a boundary (0 of 61,440), so
the either-neighbour path went untested until the planted ties.

## 2026-12-03 06:00–06:15: LA27's reference: the tool-call grammar Miner Llama v5 builds, byte for byte

**What:** `render_prompt --grammar` (the prompt oracle, [prompt_oracle.md](prompt_oracle.md)) prints what the fork's
chat layer hands the sampler for a request; with `--specials` it takes the vocabulary's control and user-defined
tokens, from which the chat layer builds token-aware grammars. Write-up: [grammar.md](grammar.md).

**Found:** all 334 recorded agent-check requests give one grammar (3,949 bytes): not lazy, no triggers, prefilled
with the generation prompt, scanning token by token for `<tool_call>` and then holding the call to the four tools'
schemas. The v5 sampler checks the card's token against it on every step and resamples on the host only on a refusal:
3 refusals in 146,305 tokens in the 2026-11-30 agent check (`docs/data/2026-11-30_r247_flash_ratio045_agent` in `llms-on-crypto-mining-rigs`). The grammar depends only on the tools'
names and schemas.

**Tests:** `tests/grammar/check_grammar_oracle.sh` (in the suite): for a public request with the agent check's tool
schemas the oracle's grammar equals the one the v5 server logged on a rig (C1080 in `llms-on-crypto-mining-rigs`) byte for byte; without the
special tokens, and with `<tool_call>` one id off, it differs. **PASS.** **What did not work at first:** without a
vocabulary the chat layer spells `<tool_call>` as text (a 65-rule character automaton), which is not what the server
builds; the fix was the chat layer's own hook for special tokens (`common_chat_templates_set_specials`).

## 2026-12-03 06:15–06:35: the GBNF parser in assembly, identical to the fork's on 6,010 texts

**What:** `00-engine/kernels/sm61/gp10x_gbnf.asm`: llama.cpp's grammar format parsed into llama-grammar's rules as
Miner Llama's parser does it (rule ids, elements, the repetition rewrite, limits, refusals), for the tool-call grammar
the server builds per request. Write-up: [grammar.md](grammar.md), "The port's parser".

**Tests:** `tests/gbnf/check_gbnf.sh` against the fork's `llama_grammar_parser` compiled as it is: the agent check's
grammar, llama.cpp's sample grammars, random grammars and random edits, 6,010 texts, 1,723 accepted with 81,055 rules
equal element for element, 4,287 refused by both; three planted mistakes caught; no instruction the Celeron lacks.
**PASS.** **What did not work at first:** synthesized names were recorded at offset 0 (the symbol lookup reuses the
register that held the new name's address), so the agent grammar was refused as having an undefined rule; found by
recording where a refusal happens (now part of the result).

## 2026-12-03 06:35–06:45: the grammar's start-up in assembly (left factoring, left recursion), identical to the fork's

**What:** `gbnf_init` in `00-engine/kernels/sm61/gp10x_gbnf.asm`: the fork's left factoring (a fork addition, not in
upstream llama.cpp) and its left-recursion check, before the first stacks. Write-up: [grammar.md](grammar.md), "The
start-up".

**Tests:** `tests/gbnf/check_gbnf.sh` after the start-up: 6,010 texts, 1,127 accepted with 46,807 rules equal (181
left-factored), 4,883 refused by both (454 at start-up); five planted mistakes in all caught. **PASS.** **What did not
work at first:** the fork's whole `llama_grammar_init_impl` runs out of memory on 2 random grammars (it also builds the
first stacks), so the oracle runs its steps up to there; one planted mistake passed until the generator made grammars
with two levels of shared first parts.

## 2026-12-03 06:45–06:48: the grammar's first stacks in assembly, identical to the fork's

**What:** `gbnf_stacks` in `gp10x_gbnf.asm`: the stacks before the first character, as `llama_grammar_init_impl`
builds them with `llama_grammar_advance_stack`. Write-up: [grammar.md](grammar.md), "The first stacks".

**Tests:** `check_gbnf.sh` (`--stacks`): 6,010 texts, 1,081 accepted with all 2,307 first stacks the same set as the
fork's, 4,929 refused by both; six planted mistakes in all caught. **PASS.** **What did not work at first:** the
harness took `--stacks` for a file name (its flag check jumped past the new case).

## 2026-12-03 06:48–07:01: the grammar takes text in assembly, identical to the fork's

**What:** `gbnf_accept_str` in `gp10x_gbnf.asm`: the fork's UTF-8 decoding across pieces and its character matching,
as `llama_grammar_accept_str`. Write-up: [grammar.md](grammar.md), "Taking text".

**Tests:** `check_gbnf.sh --accept`: 5,010 grammar-and-text tests (texts in pieces, cut inside characters, invalid
bytes), 815 taken with all 7,769 stacks and the split state equal, 4,194 refused by both, 1 left out (the fork's own
code does not finish it); eight planted mistakes in all caught; 1,691 instructions, none the Celeron lacks. **PASS.**
**What did not work at first:** the split-character path went untested until texts came in pieces; one grammar and
text make the fork's code run for minutes (the port stops at a full table), so the driver gives the fork 20 s a test.

## 2026-12-03 07:02–07:27: the grammar takes tokens in assembly, identical to the fork's; the full suite passes

**What:** `gbnf_accept_token` in `gp10x_gbnf.asm`: token elements by id, the fork's opaque tokens, each stack taking
an ordinary token's characters on its own, as `llama_grammar_accept_token`. Write-up: [grammar.md](grammar.md),
"Taking tokens".

**Tests:** `check_gbnf.sh --tokens`: 5,010 grammar-and-token-sequence tests (real tool calls cut into tokens for the
agent check's grammar), 645 taken with all 1,887 stacks equal, 4,365 refused by both; ten planted mistakes in all
caught. **PASS.** The full suite (`check_all.sh`, now 28 checks with the grammar oracle and the GBNF check) passed at
`c8f4b7e`, before the token half. **What did not work at first:** random token sequences never got inside a tool call,
so two planted mistakes passed until directed sequences were added.

## 2026-12-03 07:27–07:32: which compiled kernels use fast math's approximate operations

**What:** `p106/tools/sm61/mufu_census.py` over the nvdisasm listings of all 10,074 functions: `MUFU.RCP` in 3,308
(the Pascal matrix-vector kernels and flash attention among them), `EX2` 1,463, `LG2` 213, `RSQ` 146, `SIN`/`COS`
92/89 (RoPE), `SQRT` 33. Write-up: [kernel_meta.md](kernel_meta.md), "Approximate special functions". It follows from
the quantizer finding (05:48): imported code keeps parity by itself; CPU references and any kernel the port writes
itself have to account for these operations.

## 2026-12-03 07:29–07:32: a split character against a class, as the fork's

**What:** `gbnf_match_partial` in `gp10x_gbnf.asm` (`llama_grammar_match_partial_char`), the piece of the mask for
tokens that end inside a character. **Tests:** `check_gbnf.sh --partial`: 265,672 class starts of 613 grammars against
20 split states, every answer the same as the fork's function; eleven planted mistakes in all caught. **PASS.**
**What did not work at first:** the harness's new loop reused the register holding the argument count.

## 2026-12-03 07:33–07:45: a larger run of the grammar engine

**What:** every mode of `gbnf_test.py` with a fresh seed (101) and 12,000 random and edited grammars. **Found:** all
agree; one grammar (`item{2000}` taken as tokens) fills the port's fixed stack pool, because a new stack copies its
whole parent (stacks thousands deep grow memory quadratically), where the fork's growable memory finishes: the driver
now counts such tests apart, and the engine needs shared stacks (QUEUES LA36). **What did not work at first:** the
token generator tripped over edited ranges such as `<[1-2-3]>`.

## 2026-12-03 08:00–08:25: Flash-Next's own vocabulary and template: the tokenizer token for token, the prompts as the rig's

**What:** with the quant machine open to this project, Flash-Next's own files there (no download): its
vocabulary and chat template read from the first shard (`p106/tools/gguf_header.py`, the metadata alone as a
vocabulary-only GGUF), Miner Llama's v5 `libllama` built CPU-only for a reference tokenizer
(`p106/tests/bpe/tok_oracle.cpp`). Write-up: [pretokenizer.md](pretokenizer.md) and
[prompt_oracle.md](prompt_oracle.md).

**Found:** the 334 recorded agent-check requests rendered with Flash-Next's own template give 1,956,697 tokens, token
for token the same in the port and in Miner Llama, and each request's count equals the real server's recorded count.
The special tokens inferred last night were right for the tool calls (248058, 248059) and the thinking tags; the real
list types the fill-in-the-middle tokens control and has 7 more (audio, speech); the tool-call grammar is unchanged.

**Tests:** `tests/bpe/check_flashnext_tok.sh` (in the suite when given the vocabulary, prompts and reference ids):
**PASS**, the control vocabulary differs on all 334; `check_grammar_oracle.sh` with the real special tokens and the
real template: **PASS**. **What did not work at first:** the copied metadata kept the shard's `split.*` keys, so the
loader looked for the other two files; they are now dropped from the copy.

## 2026-12-03 08:25–08:35: the grammar's full-row mask, the same as Miner Llama's sampler with Flash-Next's vocabulary

**What:** `gbnf_mask` in `gp10x_gbnf.asm`: `llama_grammar_apply_impl` and `llama_grammar_reject_candidates` over the
whole vocabulary. Reference: Miner Llama's own grammar sampler through its library (`tests/gbnf/mask_oracle.cpp`),
with Flash-Next's own vocabulary. Write-up: [grammar.md](grammar.md), "The full-row mask".

**Tests:** `tests/gbnf/check_mask.sh` (`mask_test.py`): recorded agent-check replies with their tool calls and random
grammars, every text tokenized by Miner Llama's tokenizer; every step's mask over all 248,320 tokens the same; four
planted mistakes caught. **PASS.** The first step of a reply refuses 407 tokens, as the rig's server did (C1080 in
`llms-on-crypto-mining-rigs`).
A larger run (60 replies of up to 400 tokens, 2,000 random grammars) was stopped at 08:53: the fork's own sampler had
spent 28 minutes on one chunk of random grammars, and the driver ran the fork's side of all chunks before the port's.
`mask_test.py` now gives each chunk 300 s and each case 60 s and leaves such cases out, counted; a run with it (310
cases, 1,736 masks) agrees.

## 2026-12-03 09:20–09:40: first light on a real rig (rig 2): the driver, nine cards, the hop, kernels, timings

**What:** the kit run by hand on rig 2 (the owner opened rigs 1 and 2 for this work), one program at a time with the
kernel log checked after each. Results: [first_light.md](first_light.md), "First light on a rig".

**Found:** my own driver layer worked on real cards the first time (all 36 init steps, copy engine, launches, nine
cards in one process, the CPU-free hop at 138 µs a hop against Miner Llama's 126.7 µs). Miner Llama's compiled kernels
compute right on the cards. Two faults of mine: a kernel using a barrier launched with none declared (Xid 13; the card
recovered by itself), and launches after the first reading cached parameters (every timing kernel's result written
over the first one's): the QMD now invalidates the constant, shader-data and texture-data caches on every launch. With
both fixed, every program passes: six ALU instructions take 6 cycles, MUFU about 13, a VRAM load 73 through L2, a launch
5.5 µs more from one push buffer. The fixed-latency test's "identity" pairs cannot measure anything (an identity leaves
the value unchanged): a design flaw, to be redone.

**Tests:** `check_launch.sh` (the descriptor test's reference now sets the same bits), `check_kernel_tests.sh`,
`check_first_light.sh`: **PASS**; the kit rebuilt and every step rerun on rig 2: **PASS**, no new kernel-log errors.

## 2026-12-03 09:37–09:50: the kernel census (LA03) on rig 1; the loader's staging buffers cached; the timing pairs redone

**What:** a preloaded launch logger in Miner Llama's server with the release preset ([census.md](census.md)); the
loader's 14 MB/s traced to uncached staging buffers; the fixed-latency pairs redesigned.

**Found:** a Flash-Next verify pass is about 2,690 kernel launches over nine cards, a draft pass 391 on card 8, the
prompt pass 3,005; all 180 distinct kernels launched are in the port's cubin tables with their parameter layouts. All
13 measured ALU instructions take 6 cycles on a P106. The loader was CPU-bound copying into uncached host memory, not
disk-bound.

**Tests:** the census run itself (the server's reply correct with the logger in place); `check_timing.sh` (195 kernels)
and `check_load.sh` **PASS** on the build machine; the new timing pairs and the cached loader on rig 2.

## 2026-12-03 09:49–10:00: the model on nine real cards; the hop in chunks; the census's parameter blocks

**What:** the model step with the cached loader; the hop test cutting a hop into 2, 4 and 8 chunks; the census logger
recording every launch's parameter block.

**Found:** Flash-Next loads onto the nine cards on the cards Miner Llama places it on, every tensor read back equal
(1,224 tensors, 37.47 GB, 8:03 with the full check). (Correction, 10:20: that run read my own Pascal Q2 file
(pmix-q2-fast), not the maker's Swift GSQ-RCO Q2_0 that v5's preset runs; the preset's file loaded at 10:12, 1,224
tensors, 37,465,638,400 bytes, 7:38, all equal: see first_light.md.) Chunked hops cut the nine-card chain from 138 to 79 µs a
hop (4 chunks) and 76 (8). Every launch's parameters are now on record and readable field by field.

**Tests:** `check_fakerm.sh` (the chunked hop: 41 whole hops and 280 chunks, each card reading what the card before
wrote) **PASS** on the build machine; the hop and the load on rig 2 **PASS**.

## 2026-12-03 10:00–10:20: one hop alone

**What:** the hop test also times a four-token verify hop (43,520 bytes) whole and in 2, 4 and 8 chunks, and the kit
carries a two-card build (`gp10x_hop2_test`) that times one hop alone.

**Found:** a whole hop costs the bytes at the card's PCIe 1.0 x1 speed plus 8 to 14 µs: 122.6 µs at one token (Miner
Llama v5: 126.7), 444.6 µs at four tokens (Miner Llama v5 in 4 chunks: 336.9). Chunks in the two-card run gained less
than the copies' overlap promises, because this test's channels also carry the source and output copies; a hop-only
run is next (LA47).

**Tests:** `check_fakerm.sh` (the hop on 9 and 3 fake cards: 61 whole hops and 560 chunks a card, each card reading
what the card before wrote; the negative controls) **PASS** on the build machine; the two-card and nine-card hop on
rig 2, every run's bytes checked, **PASS**, no kernel-log error.

## 2026-12-03 10:06–10:15: the hop alone, chunked

**What:** the hop test built with `-DHOP_ONLY`: each timed run is card 0's copy out, the semaphore and card 1's copy in,
with new bytes put in card 0's VRAM before the clock and card 1's VRAM checked after it.

**Found:** the CPU-free hop is faster than Miner Llama v5's staged ring at its best chunk counts: one token 110 µs in 2
chunks (Miner Llama: 126.7), four tokens 323, 324 and 324 µs in 4 chunks (Miner Llama: 336.9), the same in three loads.
Est. 0.1 ms a verify pass. Each chunk costs est. 7 µs beyond its bytes (LA48: the semaphore acquire retry is the
suspect).

**Tests:** `check_fakerm.sh` (the hop alone on 2 and 3 fake cards: 181 source copies outside the clock, 621 chunks a
card, each read from the buffer the card before wrote; the negative control without card 0's new bytes refused with
"a run's output differs") **PASS**; on rig 2 every run's bytes checked, **PASS**, no kernel-log error.

## 2026-12-03 10:13–10:25: every weight pointer of the census named

**What:** `p106/tools/gguf_tensors.py` reads a GGUF's tensor table from the start of each shard; the census's
`census_tensors.py` rebuilds Miner Llama's weight layout per card (the model code's creation order, 128-byte steps,
quantized rows padded to 512 values) and checks it against every pointer in the census's parameter blocks.

**Found:** an exact fit on all nine cards: every pointer into a card's weight buffer is a tensor's first byte (1,222
tensors; 156 pointers on card 0 … 54 on card 8), each quantized kernel's type its tensor's type. `output.weight` is
read through a struct parameter, `blk.1.ple_conv1d.weight` not at all in this census. The other pointer regions mapped
by their users (the memory pool, the compute buffer, the caches, the recurrent states). So the port can replay
Miner Llama's parameter blocks with its own base per region, once its loader uses the same layout (LA53).

**Tests:** the tool exits 1 when any pointer into a weight buffer misses a tensor's start, and 2 for a census without
parameter blocks (the first census, `r1`); on the parameter census it exits 0.

## 2026-12-03 10:25–10:32: what changes between passes; a pass as a replay table

**What:** the parameter blocks of passes of the same shape compared; `census_replay.py` turns one pass into a table of
launches with every pointer resolved to a region and offset (struct words included); the MTP draft file's layout
(`census_tensors.draft_layout`).

**Found:** between two verify passes 2,626 of 2,690 blocks are byte-identical; the rest are the router's struct padding
and the hop mailbox's sequence numbers, so a pass can be built once and resubmitted. A verify pass resolves fully (1,245
pointers into the weights, 6,855 into the other regions, none outside), and a draft pass too (113 into the draft's own
weights, laid out like the target's: its head, block 48, its nextn tensors).

**Tests:** the replay tool exits 1 if any pointer parameter falls outside every region (0 on both passes); the draft
layout puts all 17 of its pointers at a tensor's first byte.

## 2026-12-03 10:20–10:33: the loader in Miner Llama's layout (LA53)

**What:** `gp10x_load.asm` sorts each card's tensors into the model code's creation order (a table of the per-layer
names), places them at 128-byte steps with ggml-cuda's row padding after quantized tensors, and zeroes each padding by
a copy from a block of zeros; the load test prints offsets and the upload's time.

**Found:** on rig 2 the preset's file lands with every one of its 1,222 card tensors at the census layout's card and
offset, every byte read back equal (7:39.88).

**Tests:** `check_load.sh` on nine fake cards (197 tensors written out of creation order, 48 padded: offsets equal to
`census_tensors.layout`, each padding written by its own copy) **PASS**, six negative controls refused; on rig 2 the
offsets compared with `tables/flash_next_v5_layout.tsv` line by line, 1,222 of 1,222 equal, **PASS**, no kernel-log
error.

## 2026-12-03 10:34–10:55: the allocations; the first launch replayed from the census (LA55)

**What:** the census again on rig 1 with every allocation logged; `census_replay.py --allocs` takes its regions from
the allocations live during a pass. `replay_block.py` turns one launch of the replay table into a NASM include, and
`gp10x_replay_test` (in the kit) launches Miner Llama's own `rms_norm_f32` with the census's parameter block, only its
three pointers moved to the test's buffers. (The ids of the last three entries were first written LA50, LA51 and
LA52, which the queue already used; they are LA53, LA54 and LA55.)

**Found:** each weight buffer is one `cudaMalloc` of exactly the rebuilt layout's size; the MTP draft's is one of
2,562.0 MiB on card 8 starting with its own token embeddings. Every pointer of a verify pass and a draft pass falls in
an allocation live during the pass, with the same counts as the first run's clusters (1,245 into the weights, 6,855
elsewhere), after two fixes to the struct-word rule (a pool reservation counts only as far as it is mapped; a word must
be 4-byte aligned). Each card's memory per pass is tabled in census.md (card 8: 5,870.3 MiB of 6,144). The replayed
`rms_norm_f32` on rig 2's card 0 gave all 40,960 outputs within 1e-5 of the CPU, twice.

**Tests:** the replay test on the fake driver: one launch, no violation, exit 3 (no card runs it); on rig 2 **PASS**
twice; its negative control (the CPU's weights row taken by channel) refused at float 2,560; no kernel-log error.

## 2026-12-03 10:48–10:55: the second launch replayed; the upload alone on both rigs

**What:** `gp10x_replay_mmv_test` (launch 2: the BF16 product, its census block, a CPU reference in double); the load
test's `-n` (no read-back) on rig 1 and rig 2.

**Found:** the BF16 product replays: 1,280 sums within 1e-5 of their magnitudes' sum, twice. The port's upload takes
268,536 ms on rig 1 against Miner Llama's about 281 s there, 202,558 ms on rig 2: the drives set the pace.

**Tests:** the replay on the fake driver (one launch, no violation, exit 3) and on rig 2 **PASS** twice; its negative
control (the next row's weights) refused; no kernel-log error.

## 2026-12-03 10:52–10:58: a third launch kind; the README; copies in the census logger

**What:** `gp10x_replay_silu_test` (launch 4, the SiLU, with glibc's expf for the CPU's value); `replay_block.py
--cubin` for kernel names with build hashes; the README's status table brought to the rig results; the census logger
also records every copy and fill (`cudaMemcpy*`, `cudaMemset*`) and `census_replay.py --copies` lists them around a
pass (a census with it is running on rig 1).

**Found:** the SiLU replays (1,280 values within 1e-5, twice). The first build crashed on the host: `xorps` with an
unaligned memory operand in the check; the fake driver cannot reach a check of outputs no kernel writes.

**Tests:** on rig 2 the three replay tests **PASS** (the SiLU twice); its negative control refused; no kernel-log error.

## 2026-12-03 11:00–11:05: the copies around a pass

**What:** the census on rig 1 a third time with the copy-logging logger (39,156 launches, 4,564 allocation, copy and
fill records); `census_replay.py --copies`; the allocation rule fixed for logs with one clock.

**Found:** around a verify pass the host makes 135 copies: on each card a few small uploads into its compute buffer
just before its part (3,376 bytes on cards 1 to 7), card 0's two 40,960-byte input rows, a few copies inside each card,
and under 1 KB of results read back from card 8. Every pointer of the pass again resolves, the same counts in all three
census runs.

**Tests:** the replay tool on all three runs: 0 pointers outside every region.

## 2026-12-03 11:00–11:03: the broadcast add and multiply replayed

**What:** `gp10x_replay_bcast_test.asm`, built twice (`-DOP_MUL`), replays launches 11 and 13 (`k_bin_bcast`, the
fused pointer pack moved with the vector) and checks every value bit for bit.

**Found:** both match the CPU exactly. Five launch kinds of a verify pass now run from Miner Llama's blocks.

**Tests:** on rig 2 the five replay tests **PASS** (the add and multiply twice each); the add's negative control
refused; no kernel-log error.

## 2026-12-03 11:03–11:06: the BF16 product's four instances

**What:** `replay_block.py` defines every 4-byte word of the block; the BF16 replay test sizes its buffers from them
and the kit builds it for launches 2, 5, 10 and 22.

**Found:** all four instances agree with the CPU. Eight of the pass's 87 kernel instances replayed, 796 of its 2,690
launches.

**Tests:** on rig 2 the three new builds **PASS** twice each, launch 2 again; no kernel-log error.

## 2026-12-03 11:05–11:08: the sigmoid and the scale replayed

**What:** the unary replay test with k from the block and the op chosen at build time (`-DOP_SIGMOID`, `-DOP_SCALE`).

**Found:** launch 15 (the sigmoid) within 1e-5 of the CPU; launch 3 (`scale_f32`) bit for bit. Ten kernel instances
of the verify pass replayed.

**Tests:** on rig 2 both **PASS** twice; no kernel-log error.

## 2026-12-03 11:08–11:12: the activation quantizer replayed

**What:** `gp10x_quant_test -DREPLAY`: the census's launch 7 (`quantize_q8_1`) with its own block and the test's
careful check (exact halves, q within the reciprocal's error, ties planted).

**Found:** all 11,520 bytes right. Eleven kernel instances of the verify pass replayed, 1,317 of its 2,690 launches.

**Tests:** on rig 2 **PASS** twice, the test's own shape again; no kernel-log error.

## 2026-12-03 11:13–11:17: the hyper-connection mixer's input replayed

**What:** `gp10x_replay_hcpre_test` (launch 6, `dsv4_hc_pre_f32<true>`, the gated sum over the four streams; CPU
reference with glibc's expf).

**Found:** every output agrees. Twelve kernel instances of the verify pass replayed, 1,413 of its 2,690 launches.

**Tests:** on rig 2 **PASS** twice; the negative control (one stream left out) refused; no kernel-log error.

## 2026-12-03 11:17–11:20: the hyper-connection mixer's output replayed

**What:** `gp10x_replay_hcpost_test` (launch 23, `dsv4_hc_post_f32<false, true>`: x times the gated post plus the
residual; CPU reference with glibc's expf).

**Found:** every output agrees. Thirteen kernel instances of the verify pass replayed, 1,509 of its 2,690 launches.

**Tests:** on rig 2 **PASS** twice; the negative control (the residual left out) refused; no kernel-log error.

## 2026-12-03 11:20–11:22: the MoE's weighted sum replayed

**What:** `gp10x_replay_moered_test` (launch 35, `moe_weighted_reduction_f32`).

**Found:** every output agrees. Fourteen kernel instances of the verify pass replayed, 1,557 of its 2,690 launches.
The rest need longer CPU references (the quantized products' dequantization, the router's top-k, the Gated DeltaNet
recurrence, attention): the next sessions' work (LA55).

**Tests:** on rig 2 **PASS** twice; the negative control (one expert left out) refused; no kernel-log error.

## 2026-12-03 11:22–11:26: the gated norm replayed

**What:** `gp10x_replay_gnorm_test` (launch 19, `gated_rms_norm_f32`).

**Found:** every output agrees. Fifteen kernel instances of the verify pass replayed, 1,593 of its 2,690 launches.

**Tests:** on rig 2 **PASS** twice; the negative control (the gate left out) refused; no kernel-log error.

## 2026-12-03 12:50–12:58: eight more kernels replayed, with their negative controls in the kit

**What:** the RMS norm and unary replay tests sized from the census block; `replay()` in `build_first_light.sh` builds
each new replay with its negative control into `replays/`, `rig/replays.sh` runs them; `replay_coverage.py` counts the
coverage.

**Found:** the 32- and 128-thread norms, the softplus, log, absolute value, sign, step and square root agree with the
CPU. Miner Llama's kernels are built with `-use_fast_math`: its `sqrtf` is a last bit off at times, so the square root
is checked within 1e-5, not bit for bit. 23 kernel instances replayed, 1,692 of the pass's 2,690 launches.

**Tests:** on rig 2 every test **PASS** twice and every negative control refused; no new kernel-log error.

## 2026-12-03 13:00–13:07: the MoE's Q2_0 expert products replayed

**What:** `gp10x_replay_mtok_test.asm` replays `mul_mat_vec_q2_0_pascal_mtok` (launches 32, 118 and 34) with random
Q2_0 experts and Q8_1 activations; `find_cubin.py` finds the cubin that holds a launch's kernel.

**Found:** the routed experts' up and gate with SwiGLU, the shared expert in the same launch, and the down rows all
agree with the CPU, groups of 1 to 4 tokens per expert and a skipped slot included. 25 instances, 1,788 launches.

**Tests:** on rig 2 every test **PASS** twice, every negative control refused; no new kernel-log error.

## 2026-12-03 13:08–13:15: the router's top-k and the shared expert's gate replayed

**What:** `gp10x_replay_topk_test.asm` (launch 30, `topk_moe_cuda<512>`) and `gp10x_replay_mmvf_test.asm` (launch 46,
`mul_mat_vec_f`); `replay_common.inc` holds the steps the replay tests share.

**Found:** both agree with the CPU: the top-k's ids exactly, its weights and the product within 1e-5. 27 instances,
1,884 launches. No launch of the census reads `ffn_gate_inp`: with 4 tokens Miner Llama's F32 router product goes to cuBLAS (`ggml_cuda_should_use_mmvf`: F32 on compute 6.1 at most 3 tokens), whose launches the census does not see; the port can use `mul_mat_vec_f` with 512 rows instead (LA56).

**Tests:** on rig 2 both **PASS** twice, both negative controls refused; no new kernel-log error.

## 2026-12-03 13:21–13:28: seven small element-wise kernels replayed

**What:** `gp10x_replay_elem_test.asm`, one build per kernel: the float-to-int and half-to-float copies, the float and
half fills, the gated sigmoid and SiLU, the clamp.

**Found:** all agree with the CPU, bit for bit except the gated ones (within 1e-5). 34 instances, 2,011 launches.

**Tests:** on rig 2 every test **PASS** twice, every negative control refused; no new kernel-log error.

## 2026-12-03 13:28–13:54: a whole layer of Flash-Next on the port, byte for byte Miner Llama's

**What:**
- `launch_log.c` snapshots one card's buffers before and after a window of launches (`SNAP_DIR`, `SNAP_FIRST`,
  `SNAP_LEN`, `SNAP_PEEK`).
- `layer_list.py` turns the window into the port's launch list.
- `gen_module.py --only` builds modules of just the kernels needed.
- `gp10x_load.asm` can load one card (`LD_ONLY`).
- `gp10x_layer_test.asm` replays the list and compares every buffer; `rig/build_layer.sh` builds it.

**Found:** census run r5 on rig 1 snapshotted layer 0 of the first 4-token verify pass on card 0 (87 launches). On rig
1 the port's replay first differed in one buffer: four `cudaMemcpy2DAsync` copies of a convolution tap had been
replayed as flat copies. Replayed row by row, all 11 buffers (633.6 MiB) are byte for byte Miner Llama's. The logger
now records a 2-D copy's pitches. 50 of the pass's 87 kernel instances checked, 2,280 of its 2,690 launches.

**Tests:** on rig 1 the layer replay **PASS** (every buffer the same), after three runs that showed and narrowed the
copy problem; no kernel-log error; the census run's server answered normally.

## 2026-12-03 13:58–14:02: the fifth BF16 instance; the snapshot can start after its trigger

**What:** the BF16 product `<128, 4, 4>` (launch 184) replayed in the kit; `launch_log.c` gains `SNAP_SKIP`: the
window starts that many launches after its trigger (a card's hop receive, which reads another card's memory, stays
out of the window).

**Found:** the BF16 instance agrees with the CPU. 51 instances checked, 2,292 launches.

**Tests:** on rig 2 the kit's 25 replays **PASS** twice each, every negative control refused; the logger builds clean
(`-Wall -Wextra`).

## 2026-12-03 13:56–14:12: all of card 0's part of a pass replayed; the router without cuBLAS picks the same experts

**What:** census run r6 snapshotted card 0's whole part of the first 4-token verify pass (341 launches; the logger now
records 2-D copies' pitches). `layer_list.py --tensors` adds a router check before each peek (Miner Llama's
`mul_mat_vec_f` with the router's 512 rows), and `router_check.py` compares it with cuBLAS's logits.

**Found:**
- All 11 buffers came out byte for byte Miner Llama's after 341 launches, 8 copies and 6 peeks: layers 0 to 5,
  including the attention layer.
- The port's router logits are within 2.16e-7 of cuBLAS's, and the same 10 experts are picked in all 24
  token-layer cases (LA56).

**Tests:** on rig 1 the replay **PASS** (every buffer the same); no kernel-log error; the census run's server answered
normally.

## 2026-12-03 14:13–14:31: cards 1, 2 and 3 byte for byte too

**What:** the snapshot takes several cards in one run, its dumps ordered on the pass's own stream (Miner Llama's
clock keep-alive kernel spins on another), with a per-card trigger, length and skip; census run r7 snapshotted cards 1
to 3. The layer replay inits and loads the window's own card.

**Found:** every buffer of cards 1 (321 launches), 2 (301) and 3 (325) the same as Miner Llama's.

**Tests:** on rig 1 three replays **PASS**; no kernel-log error.

## 2026-12-03 14:31–14:55: the whole verify pass on nine cards; the same token as Miner Llama

**What:** census run r8 snapshotted all nine cards' parts of the first 4-token verify pass in one run (seed 42). The
generated `gp10x_pass_test` replays them in pass order on the nine cards, carrying each hop's bytes from the card
before and comparing them with Miner Llama's hop. `gguf_vocab.py` spells token ids.

**Found:**
- Cards 0 to 7 and all eight hops: byte for byte Miner Llama's.
- Card 8: the same except 22 words of the radix top-k's candidate list. Replayed alone twice (the layer replay now
  lists differing words with both values), every difference is a swap or rotation of ids with their logits, and the
  two runs differ from each other: the order its atomic gather decides changes from run to run.
- The results Miner Llama's server reads back are the same, including the token drawn: 760, "The", the first word of
  Miner Llama's reply.

**Tests:** on rig 1 the pass replay ran through: 2,605 launches, 87 other operations, 489.4 s with a 268.4 s model
load; no kernel-log error.

## 2026-12-03 15:01–15:12: the pass with the port's own router, no cuBLAS, the same token

**What:** `layer_list.py --own-router` puts the router itself in the list (Miner Llama's `mul_mat_vec_f` with 512 rows,
into the top-k's input) in place of the snapshot's cuBLAS logits; the nine-card pass replayed with it.

**Found:**
- The buffers drift from the first router on (the hops differ in 5,150 to 36,115 of 43,520 bytes, card by card).
- Card 8 still draws 760, "The", with the same top 10 candidates in the same order.
- The top logits are 26.438 and 25.687, against Miner Llama's 26.587 and 25.777.

**Tests:** on rig 1 the pass ran through (488.4 s); no kernel-log error.

## 2026-12-03 15:20–16:00: what the host uploads before a pass

**What:** from census run r8's snapshot and Miner Llama's source, each upload before a verify pass named by the
launches that read it (`docs/pass_inputs.md`). `launch_log.c` gains `UPLOAD_DIR` (every upload's bytes), and
`run_census.sh` saves the prompt's template and token ids from the server's own endpoints.

**Found:**
- The inputs are the token embeddings and the n-gram table's rows (both dequantized on the host), the positions, the
  cache rows, the recurrent-state slot, the sparse attention's pool ranges and pool-table update, and the sampler's
  values. The sampler's random number, 0.797, explains the token drawn.
- Miner Llama's prompt pass for 16 tokens hands over between cards through host memory, and converts activations for
  products outside the census (cuBLAS); the 4-token pass has only the router outside, and up to 3 tokens nothing at
  all.

**Tests:** desk work and reads of the snapshot on rig 1; census run r9 (seed 42, upload bytes) started 15:58.

## 2026-12-03 16:05–18:00: a whole prompt to the reply's first token (LA58)

**What:** the 64-token prompt ("Write a short Python function that adds two numbers. Thanks.") fed 4 tokens a pass on
the nine cards: 16 passes from Miner Llama's state before the prompt, every input of every pass made by the port's own
input code, the router's product the port's own, to the token card 8 draws. The reference is Miner Llama without the
draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, seed 42 (census r10, r13), so every prompt pass is a 4-token
pass ([prompt_replay.md](prompt_replay.md)).

**Test 1, the inputs** (`pass_inputs.py`, `pass_bookkeeping.py`, `prompt_inputs.py`; census r9, r10, r12, r13): every
input of every pass byte for byte Miner Llama's upload (embeddings, n-gram rows, positions, cache rows, pool ranges,
the pool tables' update, the state slot, the sampler's draw). **PASS.** In assembly (`gp10x_inputs.asm`, check
`inputs`): 3,640 Q3_K and 8,120 IQ4_NL blocks and 58,879 passes identical to the reference; a one-off error refused.
**PASS.**

**Test 2, the test itself** (`gp10x_prompt_test`, census r12, Miner Llama's router logits): after the first and the
second pass every buffer of all nine cards and every hop byte for byte Miner Llama's. **PASS.**

**Test 3, the prompt** (census r13, the port's own router, rig 1, binary md5 `3d038020dca7e1906b07d00fd6c1fed8`):
the token drawn is 760 "The", Miner Llama's; the two candidates left by top-p the same (1596 "We", 760 "The"), logits
25.4721 / 25.0497 against Miner Llama's 25.5269 / 25.5106, probabilities 0.6041 / 0.3959 against 0.5041 / 0.4959.
**PASS** for the token; the buffers differ in the last bits from the first pass on (the router's product).

**Did not work first:** r11's windows on cards 1 to 8 a pass early; r12's third window on card 0 at pass 8 (two
4-token repeats a pass on card 0), which drew 25018 from a flat distribution until `prompt_inputs.py` learned to
refuse a window outside its pass.

## 2026-12-03 18:08–19:40: the whole reply on the port, 24 tokens as Miner Llama's (LA58)

**What:** after the prompt's 16 passes, the reply's 1-token passes in a loop on the nine cards, each fed the token card
8 drew in the pass before, until the request's 24 tokens ([reply.md](reply.md)):
- `launch_log.c` takes up to six snapshot windows a card; census r15 has five: the prompt's first, second and last
  pass and the reply's first and third 1-token pass (all 23 reply passes run the same launches, census r13);
- the reply's inputs are made at run time by the port's input code in assembly from the tokens it draws: the token's
  embedding and n-gram rows read from shards 1 and 3 and dequantized, positions, cache rows, pool ranges and the pool
  tables' update (`gp10x_pass_small`), the sampler's draw (`gp10x_uniform`); `prompt_inputs.py --reply` names each
  upload's kind and checks it in all 23 reply passes against Miner Llama's uploads;
- `gp10x_reply_test` (`gen_reply_test.py`, `rig/build_reply.sh`): five lists a card, the prompt as the prompt test
  runs it, then the reply loop; it writes each card's inputs of each reply pass to `reply_in/` (`reply_check.py`)
  and prints each token beside Miner Llama's (`reply_table.py`: the draws, candidates and margins).

**Test 1, the reply's input table** (`prompt_inputs.py --reply`, census r15): every upload of every reply pass is one
the port makes, each byte for byte Miner Llama's in all 23 passes for Miner Llama's tokens (the embedding and n-gram
rows on card 0, the positions, cache rows, pool ranges and pool tables' update on all nine cards, the draw on card 8),
or the same 4 bytes in every pass (zeros). This also confirms Miner Llama's reply ids, taken from its tokenizer on the
reply's text. **PASS.**

**Test 2, the reply** (rig 1, the port's own router, binary md5 `76cfa818470f6f882f2a59e74501ef3c`, 883 s):
**all 24 tokens Miner Llama's**, "The user wants a short Python function that adds two numbers. This is simple. I'll
provide a concise function and a". A second run (md5 `44a329112fe9e308b0ad8dcb8b430b60`, the token's line printed
after card 8's results; 891 s): the same 24 tokens, card 8's results bit for bit the first run's in all 24 draws.
**PASS.**

**Test 3, the port's run-time inputs** (`reply_check.py`): 207 of 207 card-passes byte for byte Miner Llama's
uploads. **PASS.**

**Found:** the drawn token's logit is 0.2845 below Miner Llama's after the reply's first pass and 0.2280 below after
its third (the router's last-bit drift), but no draw fell within the drift of a boundary between candidates: the
closest was 0.0029 away (token 13, the port's 0.9414 for " This" against the draw 0.938553).

**Did not work first:** census r14 stopped at `run_census.sh`'s 600-second limit on the request (five windows of
dumps), in the reply's first pass, now `REQ_TIMEOUT`; the test's token line printed inside card 8's first result line
(run 1; fixed for run 2); `check_isa.py` read labels `.k1` to `.k6` as AVX-512 mask registers.

## 2026-12-03 19:40–20:20: the router's drift closed, cuBLAS's summation order measured (LA74)

**What:** the drift in the whole reply came from one place: Miner Llama computes the router of 4 tokens with
cublasSgemm (T, N, 512 × 4 × 2,560), whose launches the census cannot see, and the port used another summation order.
With 1 token Miner Llama uses its own `mul_mat_vec_f`, which the port replays as it is. cuBLAS's kernel cannot be named
on these cards (cuda-gdb, nvprof and CUPTI refuse or stay silent on mining processors; its runtime launches through the
driver's private export table), so its order was measured from outside ([router_order.md](router_order.md)):
`tools/cublas_probe/sum_order_probe.cu` (every term 1 but 2^40 and −2^40 at two positions: the result counts the
terms outside the smallest group that holds both), `sum_order_tree.py`, `sum_order_emul.c`; then
`kernels_src/router_sgemm.cu` in that order, and `layer_list.py --cublas-router`.

**The order:** 16 classes by position mod 16; in each, every 256 positions a chain of 16 FMAs in ascending order, the
class's chains added in turn; the 16 class sums added in order.

**Test 1, the order** (rig 1, 7,677 pair tests, the same in all rows and columns, in three runs on card 0 and one on
card 5; `sum_order_emul.c` on random inputs): 2,048 of 2,048 outputs bit for bit cuBLAS's for each of two inputs; with
the products rounded before adding, 1,603 and 1,630 differ. **PASS.** It holds for 4 tokens and 1; from 5 tokens on
cuBLAS takes another algorithm (2,365 of 2,560 outputs differ at 5).

**Test 2, the kernel** (`router_sgemm_test.cu` on rig 1): 4,096 of 4,096 outputs bit for bit cuBLAS's (4 tokens, two
inputs), 512 of 512 at 1 token. **PASS.**

**Test 3, the reply** (census r15, `--cublas-router`, binary md5 `43258bc648fdd13a1ae71dea5ca56be2`, 881 s): every
buffer of all nine cards and every hop bit for bit Miner Llama's after the prompt's first and second pass; card 8's
results bit for bit Miner Llama's in all three windowed passes (the first token's logits 25.5269 and 25.5106); all 24
tokens Miner Llama's. After the later windowed passes one buffer a card differs, only in the server's rotating input
copies, which the port's middle-pass list does not rotate (no pass reads another pass's copy). **PASS.**

**Did not work first:** `cublas_spy.c` (a preloaded `dlsym` wrapping the driver entry points cuBLAS asks for) saw no
launch; `cupti_launches.c` got no callback; the first probe runs disagreed in 6 of 7,677 tests, from a `cudaMemcpy`
of pageable memory that cuBLAS's non-blocking stream did not wait for (the probes now copy on that stream).

## 2026-12-03 20:20–21:05: the router at every token count up to 512 (LA75)

**What:** the v5 preset's micro-batches (up to 256 tokens, the taper's pieces of 64, the draft's 512) reach cuBLAS at
any count from 4 to 512, and LA74's order held only up to 4 ([router_order.md](router_order.md), "More tokens").
`tools/cublas_probe/router_sweep.cu` compares cuBLAS with the port's kernel at every count, in each order;
`sum_order_probe.cu` measured the other orders; `kernels_src/router_sgemm.cu` takes an order argument;
`layer_list.py --cublas-router` picks it from the pass's tokens (the top-k's row count, `CUBLAS_ORDERS`) and takes the
router's input from the shared-expert gate's first operand from 9 tokens on; `router_real_check.py` checks the kernel
on Miner Llama's own router inputs.

**The orders:** 1 to 4 tokens order 0 (LA74); 5 to 63 order 1 (8 lanes of 4 positions in a row every 32, a chain each,
then a tree of the lanes); 64 to 384 order 2 (5 slices of 512, a chain each, added in turn); 385 to 512 order 3 (one
chain). Every chain: the first product rounded, then FMAs.

**Test 1, every count** (`router_sweep.cu` on rig 1, two random inputs): at each of the 512 counts exactly one order
matches every output bit for bit, the same map on both inputs; 134,479,872 outputs, none different. **PASS.**

**Test 2, Miner Llama's own inputs** (census r16: passes of 64 and 27 tokens; r17b: one of 430; card 0, peeks only):
18 of 18 routers bit for bit Miner Llama's (orders 2, 1 and 3). **PASS.**

**Test 3, the replay** (the reply test rebuilt with the order-taking kernel, census r15, md5
`f635a7668194fe9672d7465cde4b688d`): every buffer of all nine cards bit for bit Miner Llama's after the prompt's
first two passes, 24 of 24 tokens, card 8's results bit for bit LA74's run in all 24 draws. **PASS.**

**Found:** from 5 tokens on Miner Llama also sends its BF16 products to cuBLAS (48 activation conversions a pass on
card 0), so a whole larger pass on the port needs those orders too (LA77). LA74's entry missed one more difference
after the later passes: on card 8 a few words of the radix top-k's candidate list, whose order changes from run to run
(the pass test's finding); the results are the same.

**Did not work first:** census r17 aborted in the warm-up (4.7 MB peeks at every `mul_mat_vec_f` read past an
allocation); r17b peeks only the 1-column instance.

## 2026-12-03 21:05–21:40: the replay's input copies rotated as Miner Llama rotates them (LA76)

**What:** Miner Llama uploads each 4-token prompt pass's inputs into one of four copies in turn and receives its hop
into one of four slots; the reply test ran every middle pass with the second pass's list, so the other copies held
other earlier inputs and the compare showed them. `prompt_inputs.py --reply` now writes per prompt pass and card the
ranges of the list's copies and slot and the pass's shift (730 ranges in census r15); `gen_reply_test.py`'s
`reg_addr` moves every address in a range ([router_order.md](router_order.md), "The rotating input copies").

**Test** (rig 1, census r15, md5 `7720cce684a929d449cfbab442208599`, 894 s): after every compared pass every buffer of
cards 0 to 7 and every hop byte for byte Miner Llama's, 24 of 24 tokens; on card 8 only 16, 30 and 16 words of the
radix top-k's candidate list differ, an order Miner Llama's own runs do not repeat. **PASS** (but for that list).

**Did not work first:** the first run's inputs were named in a folder only the build host had (the same bytes as
r15's, copied to the rig).

## 2026-12-04 09:34–10:05: every pass shape and a long context recorded (LA84)

**What:** three censuses of Miner Llama on rig 1 with the reply test's settings and every launch's parameter block
([census.md](census.md), "Every pass shape and a long context"): r18a, a 999-token coding request (4k+3) with 320
tokens generated, to position 1,318; r18b and r18c, prompts of 65 (4k+1) and 62 (4k+2) tokens. `run_census.sh` takes
`REM`; new tools `census_passes.py` (the passes per card, their lists' signatures, the fields that change),
`census_shapes_across.py` (the lists of several runs side by side), `reply_records.py` and `reply_tokens.py` (a
census reply as checked token ids).

**Result:** 571, 82 and 76 passes on nine cards (1,513,712, 221,106 and 204,860 launches); every reply kept as token
ids, each count the server's and every fed token's embedding row the one the server uploaded
([tables/census_r18_replies.json](tables/census_r18_replies.json)). 17 lists a card cover the three runs, and with
census r15's 4-token last pass every prompt tail (0 to 3 tokens). A list changes with the position only where the pool
tables' rows (the pass whose last token is at 256k−1) or the cache view (the next pass) step; inside a list only the
rotating input copies (prompt passes), the hop's sequence number (8k+1) and padding bytes change.

**Not recorded:** a cache view of 3,840 cells and more, where 4-token passes move to the sparse kernel.

## 2026-12-04 09:30–10:45: the hold and the resume (LA79)

**What:** the reply test saves its state at its setup's end and another process of the same binary carries on from
there, re-making that state from a file and from the cards alone, with no driver call: the step before running the
reply after a kexec into a system without NVIDIA's driver ([resume.md](resume.md)). New: `gp10x_resume.asm`
(`gp10x_hold_save`, `gp10x_hold_wait`, `gp10x_resume`, `dma_any`), `gp10x_state_lo.asm` and `gp10x_state_hi.asm` (the
ends of the saved .data/.bss); the driver layer keeps each card's PCI address (`GPU_PCI_LOC`); `gen_reply_test.py`: the
launch slots and command buffers in card memory, `--hold <state file>`, `--resume <state file> <paths>`, every copy
through `dma_any`, an absent after dump skipped and counted.

**Test, the dry run under the driver** (rig 2, census r15's window-1 state, binary md5
`03882a1effdda353d681c6402633238a`): the holder loaded the model (201,443 ms) and held; a second process resumed on the
same cards: 2,866 of 2,866 card-memory mappings made again through BAR1 with their fingerprints as the holder's, every
channel idle at the holder's put counter; then the prompt's 16 passes and the reply's 23: the 8 hops after the first
pass byte for byte Miner Llama's, **24 of 24 tokens Miner Llama's**, card 8's results bit for bit LA76's run in all 24
draws; 32 s from start to end. The same binary without `--hold` (the reference, copies on the copy engine): the
same hops, tokens, card 8 results and reply inputs. **PASS.**

**Did not work first:** BAR1's reverse table was built for all cards before the mappings, so card 0's were looked up
in card 8's (now card by card); four copies with a comment after the call escaped the generator's substitution and
went to the copy engine, which then waited for ever (now all 15, and a stray `gpu_dma_copy` faults at once).

## 2026-12-04 10:20–10:45: the lists past a cache view of 3,840 cells recorded (LA88)

**What:** one census of Miner Llama on rig 1 with r18a's settings and a coding request of 4,211 templated tokens
(4·1052+3), 64 tokens generated ([census.md](census.md), "Past a cache view of 3,840 cells"): 1,118 passes, 2,865,826
launches, every parameter block, allocation and upload. New tools `census_upload_select.py` (the upload files a copy
needs), `census_rule_check.py` (LA84's rule checked per card, the new kernels' parameters decoded) and
`census_list_diff.py`.

**Result:** 4-token passes move to the sparse attention at pass 898, position 3,584, the cache-view step to 3,840
cells, as the engine's rule gives (V ≥ 0.45 · n · `n_kv_max`, `n_kv_max` = 4·min(R, 512)+3 = 2,051): the tile kernel
and its combine give way to the mask-to-indices kernel and `flash_attn_ext_sparse_pascal` (grid 5,2,4), the launch
count the same. A second change nobody had seen: past 1,024 pool rows (pass 1025, position 4,092) the pools' top-k
leaves the bitonic argsort for the radix top-k (10 launches for 1, per QSA layer) in passes of 2 or more tokens, and for
CUB's argsort (3 for 1) in 1-token passes. LA84's rule holds: on every card the 4-token list changes 32 times, each at
a pool-row or cache-view step, and nothing new changes inside a list; the four runs have 45 lists a card
([tables/census_r19_lists.tsv](tables/census_r19_lists.tsv)). The reply is kept as checked token ids
([tables/census_r19_reply.json](tables/census_r19_reply.json)). A correction to LA84's table: the 1-token sparse
kernel's grid is min(R/16, 20), already 20 at R = 384.

**Not recorded:** 1-token passes between views 1,536 and 4,352, 3-token passes at other views, 2-token passes past
view 256 (their switch points follow from the same rules), pool rows past 1,088, views past 4,352.

## 2026-12-04 10:49–10:55: the whole reply after the switch, no NVIDIA driver (LA79)

The reply test held at its setup's end under the driver (model load 200,763 ms, every card in P0, memory 4,006 MHz),
the kexec switched to the same kernel with NVIDIA's modules blocked, and after the owner typed the disk passphrase
the same binary resumed from the cards alone: bus mastering and a flush page set by the port (no driver bound), 2,866
of 2,866 card-memory mappings matched through BAR1, then 16 prompt passes and 23 reply passes with every copy and hop
by the CPU. **All 24 tokens Miner Llama's**, exit 0, 31.3 s for the resumed process. [resume.md](resume.md), "After
the switch".

## 2026-12-04 09:30–11:35: text in, text out: gp10x_chat built and checked at the desk (LA87, with LA80)

**What:** `gp10x_chat <first shard> <start state> "<message>" [--seed N] [--max-tokens N]`
([chat.md](chat.md)). The message is rendered with Flash-Next's chat template and tokenized as Miner Llama's server
does it; every pass's inputs, the prompt's included, are made at run time by the port's input code; each drawn token's
text is written as it comes; the reply stops at an end-of-generation id, at the token limit or where the lists end.
The text side is a new module (`gp10x_chat_text.asm`, upstream's tokenizer included unchanged). The program is
generated from the reply test (`gen_chat.py`); `chat_inputs.py` gives every list's input kinds. Two seams carry
today's start state (census r15's dumps, LA86 next) and pass lists (r15's, LA85 next).

**Test, the text side** (`check_chat_text.sh`): r15's prompt, ids and reply text are the server's own, and so are LA84's
r18a/b/c (prompts of 999, 65 and 62 tokens; replies decoded to the server's reasoning and content; r18c's end of turn
found where the server stopped). 542 of 544
messages are rendered byte for byte as the prompt oracle and tokenized id for id as the v5 build's libllama (153,953
tokens); the other 2 are refused by both. All 248,320 tokens decode as libllama's `token_to_piece`, with the same
5 end-of-generation ids. 334 recorded agent-check replies decode back to their text. Three controls are caught.
**PASS.**

**Test, the inputs** (`check_chat_inputs.sh`: the whole program built for census r15, its `--inputs` mode on r15's
message, sparse shards holding the real rows): the prompt's 1,042 card-inputs are byte for byte `prompt_inputs.py`'s;
the reply's 207 card-passes are byte for byte Miner Llama's uploads; a control with seed 43 is caught. **PASS.**

**Built:** 44 cubins, 110 kernels, 10,454 instructions, none outside the Celeron's (md5
`f5ed083c91930f2e9719b28b5cc587e2`), on the reply test as LA79 left it (command buffers in card memory, `dma_any`;
its hold and resume not on this command line). No list reads a file of the census. `check_all.sh`: 33 of 33 pass
(before and after LA79's and LA88's commits).

**Left:** the rig run (r15's message must give r15's 24 tokens; the real shards' reads), then LA84's prompts once LA85
and LA86 replace the seams.

## 2026-12-04 09:15–10:55: the port's own start state, no dump of Miner Llama's run (LA86)

**What:** the reply test started each card from Miner Llama's memory dump before the prompt (census r15's window 1,
72 files, 4.8 GB). `tools/launch_census/start_state.py map` names every non-zero byte of those dumps from the census's
own events: the pool tables (the warm-up's 64 padded rows), the prompt's first pass's own uploads and hop, and the
server's two warm-up passes' leftovers (tensors in the compute buffer and the pool; on cards 3 to 8 also rows in the
caches and states, where the server's clear ran before the warm-up's last kernels). The port's start state
(`00-engine/kernels/sm61/gp10x_fresh.asm`): every buffer zeroed by the copy engine, the pool tables from
`gp10x_pass_small`'s own copy after the warm-up's passes. `FRESH=1 rig/build_reply.sh` builds `gp10x_reply_fresh`,
the reply test from that start (`gen_reply_test.py --fresh`, `gen_fresh.py`), its compares counting the warm-up's
untouched leftovers apart. Write-up: [start_state.md](start_state.md).

**Tests:** `tests/load/check_fresh.sh` (in `check_all.sh` as `fresh`), on census r15's real dumps: the start state on
the fake driver for all nine cards, every buffer filled with 0xA5 first, read back: all nine tables buffers byte for
byte, every other byte the dump's or zero where the dump holds an upload, the hop or a warm-up leftover (80,642,723
bytes, all named); the tables equal the desk reference on every card; window 1 reads nothing it did not write first
(3,530 reads of its own writes, 160 views into them, none else); every leftover zeroed by the pass's fills, written by
it before any read, or never touched. Three negative controls refused (only the first MiB zeroed, the members one row
early, no tables). **PASS** at the desk; the rig run (the 24 tokens and every buffer from this start) is next.

## 2026-12-04 11:10–12:00: our own program after the switch, built and tested up to the switch (LA90 step 1)

**What:** `p106/own/`: `own.asm`, a flat 64-bit image a kexec enters in place of a Linux kernel (its own GDT, TSS, IDT
with an exception screen, PAT and page tables; text on the firmware framebuffer; for each card bus mastering on the
card and its bridges, MSI off, a flush page of its own, BOOT_0, the PMU, the clock words against the reading before
the switch, the holder's channel found by its ring, the card's page tables walked to the holder's buffer and ring,
the markers and a write through the PRAMIN window, then the prepared launch through the doorbell and its output
against the run under the driver; PASS or FAIL in large letters; halt); `own_load.c`, the loader (`kexec_load`,
`--exec`, `--unload`, and `--hosted`, the card code run in its own process under the driver); a QEMU bench
(`qemu_entry.asm`, `qemu_test.sh`, `docker/Dockerfile.qemu` with Ubuntu's `qemu-system-x86`). [own_program.md](own_program.md).

**Tests:** in QEMU 8.2.2 the screen (header, framebuffer, "no card", **NO CARD**) and the exception path (a page fault
at 1 TiB: vector 14, CR2, RIP inside the image, every register, **FAULT**), and the framebuffer's GiB through its own
page directory. On rig 2 under the driver: the loader refuses while i915 drives the display, loads with
`--allow-i915` and unloads; holders (LA73 step 4a's kernel) on all nine cards; **the program's card code, hosted,
launched the prepared kernel on every card: 9 of 9, all 1,280 outputs identical to the run under the driver**; the
image loaded with the holders' fields and unloaded; rig 2 left with no holder, no image and no module. The first
hosted try stopped at mapping BAR1 from its start (the kernel refuses it while a holder runs): the hosted run maps
only BAR1's USERD area now. `own.bin` md5 `e2061d26de36bd8cf4382ecb08d1cb7e`. The switch itself waits for the owner
at rig 2's console.

## 2026-12-04 10:48–12:20: the long-context steps r19 did not reach recorded (LA89)

**What:** four censuses of Miner Llama on rig 1 with r19's settings ([census.md](census.md), "The steps r19 did not
reach"): r20a (2,038 prompt tokens, 4·509+2, and a 2,096-token reply), r20b and r20c (2,611 and 2,343 tokens, 4k+3) and
r20d (16,346 tokens, 4·4086+2), the lengths chosen from the engine's sparse-attention rule and top-k choice and counted
beforehand with `tok_oracle`; 21,518,033 launches, every parameter block, allocation and upload. `census_rule_check.py`
now checks the 1-token passes too; new tools `reply_rows.py` (a reply's ids read off the embedding rows) and
`vocab_pieces.py` (token texts from the vocabulary).

**Result:** every step came where the rules say. 1-token passes take CUB's argsort from R 576 (position 2,047: +2
launches a QSA layer) to R 4,096, still in one tile at 4,096 items, and the 1-row radix top-k from R 4,160 (position
16,383: +7 a layer). The 2-token last prompt pass is sparse at every view (r18c's was already); the 3-token one is
dense at view 2,560 and sparse at 2,816. The radix top-k's `block_cols` and `blocks_per_row` step at R 1,600, 2,112,
2,368 and 3,136 as min(⌈R/1,024⌉, 64) and ⌈R/(256·bpr)⌉·256 give. LA84's rule holds on every card of every run (no list
change off an R or V step, no new field inside a list); 164 lists a card over eight runs
([tables/census_r20_lists.tsv](tables/census_r20_lists.tsv)). The four replies are kept as checked ids
([tables/census_r20_replies.json](tables/census_r20_replies.json)); r20b's could not be checked from its text (the model
drew `/std` + `lib` where the tokenizer splits `/` + `stdlib`) and was read off the rows.

**Not recorded:** CUB's single-tile limit (not reached: the 1-row path leaves CUB at R 4,096), `blocks_per_row` past 4
in passes of 2+ tokens, views past 16,640.

## 2026-12-04 10:15–12:15: launch lists for any position, from templates and rules (LA85)

**What:** `list_rules.py` cuts every pass of censuses r15, r18a, r18b, r18c and r19 into the port's list form (per card:
each launch with its parameter block and its pointers as buffer and offset, the copies and fills, the hop launches,
the input places, the results), lines the passes of each kind up, and explains each field that moves by a rule of the
pool tables' rows R, the cache view V (and P2(R), ⌈R/256⌉, min(R/16, 20)), the server's pass number k or the input
copy; kinds recorded at one position take the rules of the 4-token and 1-token kinds' matching launches. It writes 72
templates (8 kinds, 9 cards) with 5,968 rules as `p106/lists/gp10x_lists_tpl.inc.gz`, which
`00-engine/kernels/sm61/gp10x_lists.asm` patches per pass ([list_rules.md](list_rules.md)).

**Found:** the server moves to its next input copy on every graph it builds (each warm-up and prompt pass, and a reply
pass whose list differs from the one before), so the reply's copy steps with R and V (census r18a: copies 3, 0, 1, 2,
3 at positions 999, 1,023, 1,024, 1,279, 1,280); 2-token passes attend with the sparse decode kernels; the model
loader's pinned staging buffers are freed without a logged free and a card's buffer takes their addresses later (the
first cut took four cards' key-cache pointers for host memory: the comparison with `layer_list.py` showed it).

**Test** (the build image): the module's list for every pass and card within the rules' reach against the recorded
one: 11,547 of 11,547 (r19's prompt to position 2,040 among them: the 4-token rules hold to 512 pool rows and a view of
2,048 with no new rule; its 605 later passes left out); 16 passes at the rules' edges as expected; templates F, M, L4
and D against `layer_list.py --cublas-router` on r15's windows 1 to 4: 0 entries differ in 36 lists (141 routers); 28
masked padding slots read by no instruction of their 27 kernels; negative control (a new copy every pass): 8,415 of
11,547, refused. `check_all.sh` runs it as `lists`. **PASS.**

**Not covered:** positions from 2,047 on (more than 512 pool rows: the top-k's cap, CUB for 1-token passes, the
sparse kernel for 4-token passes past 3,840 cells, recorded in census r19; 1-token passes between 576 and 1,024 rows
not yet), and a 2-token pass ending on a 256-cell step: the module returns -1 there.

## 2026-12-04 12:19: our own program after the switch, PASS with no Linux (LA90 step 1)

Rig 2 booted once without i915 (the firmware's framebuffer kept), the dry run passed (9 of 9 cards, the prepared
kernel through each doorbell, 1,280 outputs, 0 differ), then `handover16.sh` switched into `own.bin` instead of a
Linux kernel. The screen showed PASS: our own program, with no Linux and no NVIDIA driver, set the nine cards up and
ran Miner Llama's kernel on each through its doorbell, the outputs as under the driver. [own_program.md](own_program.md),
"The switch".

## 2026-12-04 11:55–12:50: the chat program's hold and resume, and its dry run under the driver (LA94)

**What:** LA79's hold and resume on `gp10x_chat`'s own command line, so a message can be typed after the switch.
`gp10x_chat --hold <state file> <first shard> <start state>` takes no message: the setup (the model, every record,
the start state), the state written at `.setup_done`, the cards held. `gp10x_chat --resume <state file> <first shard>
"<message>" [--seed N] [--max-tokens N]` re-makes the holder's state from the file and the cards (its report on
stderr), then runs the text side on its own arguments (render, tokenize, options, plan) and goes on from
`.setup_done`. The holder never runs the text side nor the input code's setup, so their state is still zero after the
restore, as in a new process. A message refused after the resume touches no card. The change is one appended block in
`gen_chat.py`; the seams are unchanged. Write-up: [chat.md](chat.md), "The hold and the resume".

**Test** (`tests/chat/check_chat_resume.sh`, in `check_all.sh` as `chat_resume`): no card; a state file written as
`gp10x_hold_save` writes one for a holder that set up no card (`resume_state.py`), with stale paths, plan, start time
and hold flag planted in its image. The state range holds every `.data`/`.bss` symbol of the program (18,701,552 bytes,
175 symbols; only `gp10x_resume`'s own 34 after it). After the resume, `--inputs` for r15's message gives the prompt's
1,042 card-inputs and the reply's 207 card-passes byte for byte the census's; the run after the resume plans r15's
message (64 tokens, 16 passes, seed 42, at most 24 tokens), does not hold, and goes on to the input code; options in
any order; a 53-token message refused before the input code; `--hold` takes no message and goes to the setup; wrong
argument counts give the usage; a state of another build and a file that is no state are refused (steps 2 and 1).
**PASS.** `check_all.sh`: 35 of 35 pass (and LA85's `lists`, which landed meanwhile, on the rebased tree).

**The dry run under the driver** (rig 1, 12:15–12:22; binary md5 `abbc9ae9d47066517bd58abaf423fdf1`, 10,571
instructions, none outside the Celeron's): the holder (`--hold`, no message) loaded the model (268,481 ms) and census
r15's start state and wrote its state (19,897,066 bytes, 2,933 mappings); a second process `--resume`d with r15's
message on its own command line: 2,866 of 2,866 card-memory mappings made again with the holder's fingerprints, the
channels idle at the put counters, the message planned 1,118 ms after its start, then **24 of 24 tokens Miner
Llama's** on stdout, exit 0, 33.6 s from start to end (663 ms a reply token; one run, CPU copies, not a speed
measurement). The holder stopped afterwards, no GPU process left. **PASS.** Next: the same after the switch on rig 2,
the message typed after the kexec.

## 2026-12-04 12:30–13:30: the reply in our own program, built and tested up to the switch (LA90 step 2)

**What:** `own.bin` now runs the reply test itself after the switch, the very binary that held the cards under the
driver, from that holder's state ([own_program.md](own_program.md), "Step 2"): the loader (`own_load --reply`) hands
the program's image over at its link address and a blob of files beside own.bin as kexec segments (the holder's state
file, the program file for its own hash check, the prompt's 1,042 input files, the 391 rows of shards 1 and 3 the
reply reads, from `handover_rows.py`, and the model's token texts); own.bin sets the cards up as step 1 does, then
enters the program with `--resume`, and its system calls go to a layer (`own_layer.asm`): files from the blob, the
cards' sysfs BAR files mapped through the program's page tables, fresh memory from RAM the loader lists, stdout on the
screen, the clock from the TSC; each card's temperature read every quarter second of calls (stop at 70 C); at its exit
an end screen with the tokens as text and PASS or FAIL. Hosted, the loader runs the same program in its own process
with Linux's system call user dispatch: every system call raises SIGSYS, whose handler calls the same layer.

**Tests:**
- **QEMU** (`qemu_reply_test.sh`): a stand-in program checked each kind of call (11 of 11) and ended on the reply's text
  and PASS; the reply test from LA79's dry run with its holder's state resumed through the layer (state, its own hash,
  `.data`/`.bss`) and stopped at its first card, which QEMU lacks (FAIL, as it should). Step 1's bench unchanged (NO
  CARD, the fault screen, the framebuffer in its own page directory).
- **Rig 2 under NVIDIA's driver** (the switch script's dry run): the reply test with the port's own start state
  (`gp10x_reply_fresh`, rig 2's input layout) held; the hosted preflight resumed it through the layer (2,866 of 2,866
  card-memory mappings made again through BAR1 and matching the holder's fingerprints, every channel idle at the
  holder's put counter) and stopped before its first pass; the image loaded with its three segments and unloaded;
  then **the hosted reply: 24 of 24 tokens Miner Llama's**, "The user wants a short Python function that adds two
  numbers. This is simple. I'll provide a concise function and a", in 30.5 s (13,581 system calls through SIGSYS); **its 207 card-passes of reply
  inputs, made from the rows handed over in RAM, byte for byte LA79's run** (which matched Miner Llama's uploads). The
  program exits 1 there: its hop compare, with the port's own start state, compares against the receiving card's
  zeroed buffer (LA96, as LA86's rig 1 run); the end screen's verdict is the reply.

**Not covered before the switch:** the layer's page tables over the rig's real BARs (the mappings themselves are the
hosted run's), the program in ring 0 on the rig, the end screen on the rig's display; the switch needs the owner at the
console.

## 2026-12-04 13:27: the whole reply in our own program after the switch, PASS with no Linux (LA90 step 2)

The reply test held under the driver with the port's own start state, the hosted preflight passed, and the kexec went
into `own.bin` instead of a Linux kernel. The end screen showed PASS: our own program resumed the reply test from the
state handed over in memory and served it from RAM, and the nine cards wrote Miner Llama's 24 tokens with no Linux
kernel and no NVIDIA driver. [own_program.md](own_program.md), "Step 2's switch".

## 2026-12-04 12:55–14:35: launch lists past position 2,047 (LA95)

**What:** LA85's lists stopped at 512 pool rows. Censuses r19 and r20a-d recorded what follows: past 512 rows some
fields stop growing (the indexer keeps 512 pools: the top-k's `n_top` and 2-D copy, `n_kv_max` 2,051, the sparse
counts pointer are rules of min(R, 512)) and the engine changes kernels where R and V cross its own bounds (the sparse
attention from 20V ≥ 9n(4·min(R, 512)+3), CUB's argsort for 1-token passes from 513 rows, the radix top-k for 2+ rows
from 1,025 and for 1 row from 4,097). `list_rules.py` now gives each pass a kind of (shape, attention, top-k), as
`fasp_rule_takes` and `top_k_pick` pick them: fifteen kinds, 135 templates, 12,547 rules, with the quantities min(R,
512), the sparse kernel's splits by tokens, and the radix top-k's `blocks_per_row` and `block_cols`. Kinds recorded at
one or two positions (the prompt tails, the 1-token radix pass) take each field's rule from the same kernel in a kind
recorded over a wide range, with the token factor ([list_rules.md](list_rules.md), "Past position 2,047").
`gp10x_lists.asm` computes the attention and the top-k from n, R and V and looks the kind up (219 instructions); its
call is LA85's, with kinds 8 to 14 added and 11 quantities in the state. The generator streams the logs and reads the
runs in parallel (the nine censuses: 9.5 min, 2.4 GB).

**Found:** a kind recorded at two positions can take a pointer that moves with R for an input copy by chance (L2's
sparse pointers, 32R + 24, at copies 1 and 3 and R 64 and 512 fit a stride of 7,168): every recorded pass still
matched, so only the rule review showed it; the copies' tensors now come only from kinds recorded at three or more
positions. `n_pick` and the indexer go on growing past 512 rows; `n_top`, `sk1-3` and the top-k's copy do not.

**Test** (the build host and image): the module's list for every pass and card of the nine censuses against the
recorded one: 90,144 of 90,144 (r19 10,062, r20a 23,463, r20b 6,462, r20c 5,859, r20d 37,368, and LA85's 11,547 as
before); 41 passes at the kinds' edges and the stops as expected; the kinds recorded at two positions made without
one and checked on it: 270 of 270 card-passes; DC fitted to R ≤ 1,088 and made at 4,096, MX fitted without its 4-block
range (R 3,136-4,096) and without its 3-block range and made there: 18,684 of 18,684; masked padding unchanged (28 slots, 27 kernels, read by
no instruction); negative control refused (71,253 of 90,144); F, M, L4 and D templates still `layer_list.py`'s r15 records (0 entries
differ in 36 lists); `check_all.sh` 36 of 36 (`lists` 638 s, the lists made again from the nine censuses in the build image; run before two last edits, `loo`'s held-out ranges and `check_lists.sh` writing gen's output to a file, after which `check_lists.sh` with `LISTS_WORK` and `LISTINGS` passed again on the committed tree). **PASS.**

**Not covered:** s + n > 16,383 for 2 to 4 tokens (the radix top-k's 5 blocks a row for 2+ rows, not recorded), s + n >
16,639 for 1 token (past r20d's last view), the prompt's last 4-token pass from a view of 3,840 (no census ended a 4k
prompt there), a 2-token pass ending on a 256-cell step below 2,048: -1. QUEUES LA101 records them.

## 2026-12-04 12:25–14:15: the chat program with both seams filled, every reply Miner Llama's (LA87)

**What:** `gp10x_chat` with the port's own start state (LA86, `gp10x_fresh.asm`) and each pass's launch list made for
its shape and position from the card's template (LA85, `gp10x_lists.asm`), through the seams of
`p106/chat/gp10x_chat_seams.inc`; the program's records are the 54 templates the chat runs, and a prompt of any length up
to 2,047 tokens is cut as the server's `-ub 4` cuts it (the last pass the 1 to 4 tokens left). New
`lists_kinds.py` gives every template's input kinds: each input lands in one of the server's input slots, the same in
every kind of pass, whose kind census r15 checked; the constants come from the censuses (card 8's sampler integer is
the pass's last row: 3, 2, 1, 0). No file of Miner Llama's run is read at run time, only the shards; the start state
argument became optional ([chat.md](chat.md), "The seams, filled").

**Test, the desk** (the build image): every input of every pass of censuses r15, r18a, r18b, r18c and r19 within the
lists' reach against what the port's input code makes (11,457 passes' positions, pool ranges and table updates, 22,914
cache rows, 467 draws byte for byte; the rows by size; one constant per kind, card and slot); `--inputs` for r15's
message (1,042 of 1,042 prompt card-inputs, 207 of 207 reply card-passes byte for byte, as before) and for the messages
of r18a, r18b, r18c and r20a (36,361, 5,160, 4,772 and 32,463 card-inputs byte for byte Miner Llama's uploads, the rows
by size): `check_chat_inputs.sh`. LA94's `check_chat_resume.sh` updated (the plan's new line; the refused message is now
one past the lists' reach). `check_all.sh` on this change before LA95 landed: all 36 checks pass; after the rebase on LA95 (its module and templates, the chat limited to kinds 2 to 7): `lists`, `chat_inputs` (with the censuses) and `chat_resume` again: pass (`lists` 90,144 of 90,144 card-passes; `chat_inputs` with `lists_kinds.inc` made again from LA95's templates the same and the four tails; `chat_resume` with the refusal at 2,047). **PASS.**

**Test, rig 1** (one process per message, nothing else on the cards, seed 42, `--max-tokens` as each census request):
r15 24 of 24 tokens Miner Llama's, r18c 59 of 59 (ending at the same end of turn), r18b 64 of 64 (a 1-token last
prompt pass), r18a 320 of 320 (a 999-token prompt, a 3-token last pass), r20a 10 of 10 (2,038 tokens, to the lists'
end at position 2,047; see below). Model 268.5–269.0 s; the
prompt about 95 ms a token, the reply 326–338 ms a token (Miner Llama with the census's launch logger on: 16.7–24.9 and
71–87 ms). **PASS.**

**Found:** r20a's first run parted at its sixth token (the port 16561, Miner Llama 10033). LA85's module against
census r20a's recorded lists: 4,680 of 4,689 card-passes; the 9 others the 2-token last prompt pass at 2,036, whose
sparse attention took 20 splits where Miner Llama took 10: LA85 had carried the 1-token rule min(R/16, 20) to the
2-token pass, and Miner Llama's `fasp_pick_splits` gives min(R/16, ⌈20/n⌉), the same up to R 160 (so no earlier census
showed it). With that rule in the module the build's r20a is 10 of 10. LA95, pushed meanwhile, made the same
correction (its quantity 5) and checks census r20a among its nine, so this change takes LA95's module and generator as
they are.

**Not covered:** positions from 2,048 on (LA95), several messages in one process (LA97); the candidates and logits at
r20a's first parting (not recorded on Miner Llama's side; the cause was found in the lists).

## 2026-12-04 13:50–15:30: the n-gram table read from the encrypted SSD by our own program (LA91, QEMU)

**What:** after the switch, `own.bin` reads Flash-Next's n-gram table from the rig's SSD itself
([own_disk.md](own_disk.md)). `tools/table_map.py` maps the table's file to the drive's own sectors under Linux with
read-only steps (FIEMAP and `filefrag -v`, `dmsetup table` without keys, the partition's start, the LUKS2 header, the
AHCI port, the GGUF headers for the n-gram layout); `own_load --disk` hands the map over with the volume key, which comes
from `cryptsetup luksDump --dump-volume-key` through a pipe only (the loader's memory locked; no file, no log). After the
switch `own/own_ahci.asm` takes the AHCI controller over and reads only (IDENTIFY, READ DMA EXT, READ FPDMA QUEUED: every
other command refused in the one function that builds commands), checking the drive's serial, model and size against
the map first; `own/own_xts.asm` decrypts as dm-crypt's `aes-xts-plain64` does, only the blocks a read needs;
`own/own_disk.asm` serves the layer's preads of the table from an 8 MiB page cache, asks for a token's 16 rows together
as soon as the program reads the token's row of `token_embd` and the next token's ahead from a draft list, compares
every row Linux read with the disk's, and serves those rows from RAM if the disk fails (the verdict then FAIL).

**Tests:**
- **AES-XTS against Linux's dm-crypt** on two test disks built as the rig's (LUKS2 on a partition at an odd sector, LVM
  with the table's volume in two segments, ext4; 512-byte crypt sectors with the key in the keyring, and 4096-byte
  sectors): 255 of 255 sectors of each decrypted as dm-crypt's, whole and in parts; the controls (IV one off, the key's
  halves swapped, the IV in sector units) differ on every sector. In `check_all.sh` as `own_xts` (8 sectors each).
- **Read-only:** `ah_issue` offered all 256 ATA command codes on a fake port: 253 refused without touching it, the three
  reads issued with the write bit clear; the source writes the issue registers, the command byte and the command
  header only there (`own_readonly`).
- **QEMU** (`own/qemu_disk_test.sh`, `own_disk` in `check_all.sh` with `DISK_IMAGES`): an ICH9 AHCI controller with the
  test disk; a stand-in reads the table as the reply test reads Flash-Next's (per token its `token_embd` row, then its 16
  rows by `gp10x_ple_rows`), 2,000 rows at random, rows after `posix_fadvise`, a read across the end. NCQ (512 disk),
  READ DMA EXT after an HBA reset (4096 disk), the guard (a write asked of the driver: refused), no draft, and hosted (the
  loader's raw reads): every row right, the 104 rows "Linux read" the same, a token's 16 rows asked together and the next
  ahead (23 of 24 draft guesses right, one wrong on purpose). Controls: a changed row (1 differ, FAIL), another disk's
  serial (IDENTIFY only, not one read, FAIL). QEMU's own trace of the drive: from own.bin only IDENTIFY and reads; the
  disk images unchanged. LA90's benches unchanged (NO CARD, the fault screen, the reply stand-in's 11 calls, PASS).

- **On rig 1, read-only** (idle; the same hardware and disk layout as rig 2): `table_map.py --ple` on shard 3 in 1.3 s:
  246 extents (FIEMAP = `filefrag -v`), one LVM segment, the key in the kernel's keyring (named, not read), the LUKS2
  header as dm-crypt's table; every extent inside the LUKS payload; the n-gram layout from the GGUF headers exactly the
  reply build's.

**Not covered:** the driver on the rig's controller and the real key: the rig tests (a disk-only dry run under Linux,
then the switch) need the owner's OK for the key and the owner at the console to type the passphrase.

## 2026-12-04 13:58–16:00: the keyboard in our own program, built and tested in QEMU (LA93)

**What:** after the switch, `own.bin`'s layer answers the program's `read(0, ...)` with a line typed on the rig's USB
keyboard ([own_keyboard.md](own_keyboard.md)). `own/own_xhci.asm` takes the xHCI controller over from the state the
kexec leaves (PCI D0 and bus mastering, the firmware's ownership, halt, reset, its own device context array,
scratchpad buffers, command ring and event ring, interrupts off and the event ring polled), looks at the USB 2 ports
only (the USB 3 ports, where the rig's model sticks are, are never touched), handles hubs (their TTs for low and full
speed devices), leaves anything but a boot keyboard unconfigured (descriptors read, slot disabled), and sets the boot
keyboard up (Configure Endpoint, SET_CONFIGURATION, SET_PROTOCOL boot, SET_IDLE 0, 32 report transfers queued).
`own/own_kbd.asm` turns the boot reports into keys (US layout, Shift, Ctrl, Caps Lock, a held key's repeat) and edits a
line on the framebuffer console (prompt, cursor, arrows, Home/End, Backspace/Delete, history, Ctrl-U/K/C/D); a read
returns at most one line with its newline, as a terminal in canonical mode does. USB is touched only at the program's
first read of stdin after the switch: the reply test and every hosted run are unchanged.

**Test, QEMU** (`own/qemu_kbd_test.sh`; `qemu-xhci`, `usb-kbd`, keys through the monitor's `sendkey`; the test program
`own/qemu_kbd_echo.asm` reads its stdin through the layer 7 bytes at a time and prints each line back): four lines
typed (Shift and punctuation; editing with Left, Backspace and End; Up for the history; Caps Lock and a key held 1.5 s)
came back byte for byte, Ctrl-D ended the input, the program exited 0 and the end screen showed **PASS**, in four runs:
the keyboard on a root port (high speed), behind a full speed hub, beside two USB sticks (the SuperSpeed one on a USB 3
port never touched, the full speed one on the hub left unconfigured; QEMU's trace from own.bin's controller reset on:
no mass-storage request to either), and with the controller's registers moved above 4 GiB before use, where rig 2's
firmware puts them. `check_all.sh` builds own.bin (`own_build`) and runs the bench (`own_keyboard`, where QEMU is
installed): all 38 checks pass on the tree with LA95's lists (in the QEMU image, with every input given); with LA91's
disk driver merged in, `own_build`, `own_keyboard`, LA91's three checks and LA90's QEMU benches pass again.

**Rig 2, read only:** its controller (Intel Sunrise Point-LP, xHCI 1.00, registers above 4 GiB, 32-byte contexts, 34
scratchpad pages, USB 2 ports 1..12, USB 3 ports 13..16 with the sticks) and its keyboard (HP 03f0:6941, low speed,
on root port 4, a boot interface with 8-byte reports every 10 ms) are within what the driver handles. The switch with
the owner typing at the rig is next.

## 2026-12-04 13:00–15:15: the chat loop, every reply of a chat token for token Miner Llama's (LA97)

**What:** `gp10x_chat --chat`: the model loaded once (or the cards resumed once: `--resume <state> <shard> --chat`),
then messages typed one after another, each reply streamed as it is drawn, multi-turn. Each turn's prompt is the whole
conversation rendered as Miner Llama's server renders the request a chat client sends, the earlier replies sent back
with their reasoning, which Flash-Next's template keeps (`preserve_thinking` unset counts as true). The cards keep the
tokens the server keeps: its text reuse (`LLAMA_SERVER_TEXT_REUSE=1`), then the hybrid memory's rule (only a prompt
that extends all of them keeps them; else the whole prompt from position 0 with the cards and the pool tables' host
copy as they are, as its `seq_rm` leaves them: no start state made again). The passes continue the server's pass
numbers and input copies (the lists' walk saved and restored around each plan, `gp10x_lists_save`/`_restore`; the seam
no longer resets it at position 0). Ctrl-C ends a reply, `/reset`, `/quit`, Ctrl-D; `--seed` for every turn or a fresh
seed each turn. New `gp10x_chat_conv.asm` (the conversation, the split, the decision, the terminal),
`p106/chat/gp10x_chat_loop.inc`, one block in `gen_chat.py`; `chat_piece_sp` in the text side. Write-up:
[chat.md](chat.md), "The chat loop".

**Test, the desk** (the build image, `check_chat_loop.sh`, in `check_all.sh` as `chat_loop`): every token's text with
special tokens on as libllama's (248,320 of 248,320); 300 generated chats rendered byte for byte as the prompt oracle
renders the client's request and tokenized id for id as Miner Llama (299, 161,157 tokens; 1 refused by both); the
cache decision on 615 cases as the server's code transcribed (205 keep, 410 run again, 197 take cached ids by text);
line reading; Ctrl-C at the prompt; the reply on a terminal; the chat with no card; the recorded rig 1 chat's three prompts byte for byte the server's and its kept
and fed counts; 4 controls caught. `check_all.sh` on this code over LA87's commit: 37 of 37 pass (LA91's and LA93's
checks, which touch no chat file, landed after). **PASS.**

**Test, rig 1** (seed 42 each turn, at most 200 tokens a reply, the messages piped): Miner Llama's server (the preset
without the draft, `-ub 4 --ubatch-taper off --ctx-checkpoints 0`, no logger) on "Write a short Python function that
adds two numbers.", "Now make it add three numbers.", "What does it return for 1, 2 and 3?": replies of 59, 53 and 67
tokens; it kept 0, 120 and 191 tokens and fed 62, 19 and 26. The port: the same counts kept and fed, **59 of 59, 53 of
53 and 67 of 67 tokens Miner Llama's**; the same after a hold and a `--resume ... --chat` under the driver; and with a new conversation (`/reset`) before
turn 4 the server and the port both processed it again from position 0 (the port's cards as they were) and all five
replies were Miner Llama's (59, 53, 67, 59, 41); the committed tree's build (on LA87's and LA95's pushes) ran the
five turns again: the same.
Ctrl-C 4 s into turn 2 stopped it after 8 tokens and turn 3 went on (146 kept: the cut reply kept as sent back).
Model 268.7 s; reply 316–325 ms a token, CPU copies (not a speed measurement).

**What did not work at first:** the server's parser also ends the reasoning at a `<tool_call>` that comes before any
`</think>` (7 of 60 generated chats rendered otherwise); a line over 131,072 bytes was taken when its newline came in
the same read; the check script's `set --` overwrote its chat count; `render_prompt` loses what it had not flushed
when it refuses a request in a batch, so the check takes only complete records and asks for the next one alone.

**Not covered:** positions from 2,048 on (LA95: the chat stops cleanly where the lists end); a reply cut inside a
UTF-8 character (the server would send U+FFFD back); a real terminal on the rig (the rig runs piped their messages; the
terminal's display and Ctrl-C at the prompt are desk checks).

## 2026-12-04 15:50–16:30: the MTP draft recorded and read; the draft model on card 8 (LA40, rig 1)

**What:** the reference for the port's draft (Miner Llama v5 with its MTP draft as the preset runs it) and the draft
model's file on its card. [draft.md](draft.md).

**The prompt's cut with the draft:** the server keeps a `llama_decode` call's last 4 tokens in one micro-batch (their
recurrent states go into four rollback slots) and asserts micro-batches of more than 4 tokens, so a prompt can no
longer be read 4 tokens a pass in one call; but the rule is per call, so calls of 8 tokens (`-b 8 -ub 5`) are cut
4 + 4, and the draft's catch-up reads each call in 4-token passes with `--spec-draft-n-ubatch 4`.

**Test 1, the censuses (rig 1):** r21a (`-ub 5`: twelve 5-token passes, then 4) and r22a, r22b, r22c (`-b 8 -ub 5
--spec-draft-n-ubatch 4`), seed 42, every parameter block, allocation and upload, the server's own line per verify step
(`LLAMA_SPEC_DUMP`). r22a: 64 prompt tokens, 60 generated, 20 steps, 39 of 60 drafts accepted, 40.38 ms a token with
the logger on; r22b: 999 and 320 (to position 1,318), 104 steps, 214 of 312, 43.04 ms; r22c: 65 and 49, 13 steps, 35 of
39, 34.40 ms. The references: `tables/census_draft_r22.json`.

**Test 2, the passes (`census_draft.py`):** card 8's draft passes are on their own stream and start with their token
rows' gather. A step: three 1-token drafting passes (116 launches with the shortlisted head, 112 with the full one), the
4-token verify pass (on cards 0 to 7 the same list as a middle prompt pass; card 8 adds the head and four rows'
sampling: 240), the draft's 4-token catch-up (43). Without the draft against with it (r18b, r22a, kernels and shapes
of a middle prompt pass): cards 1 to 7 the same; card 0 stores the per-layer embedding's convolution state in four
slots; card 8 carries every row through the last layer and stores the rows' hidden states for the draft. Every list
change in r22a and r22b falls on a pool-row or cache-view step (76 in r22b), but the drafting passes' head grid as the
shortlist grows (6). Inside a list: in verify and draft passes only the hop's number and padding; in prompt passes the
rotating input copies, the hop's slot and card 8's hidden-row half (per call).

**Test 3, 5-token passes (r21a):** no BF16 product goes to cuBLAS (as many `mul_mat_vec_bf16_pascal` launches as at 4
tokens); the quantized products move to `mul_mat_kcol` and the generic `mul_mat_vec_q`, all in the census; the router
takes cuBLAS's order for 5-63 tokens (LA75). So 5-token passes need templates, not LA77.

**Test 4, the draft model (`gp10x_load.asm`'s `LD_DRAFT`, `gp10x_load_test -d`):** at the desk (`check_load.sh`) a
draft-like file of the real draft's 34 names: every tensor on card 8 at `census_tensors.draft_layout`'s offset, every
byte read back, 5 paddings zeroed, the target's bases kept; three negative controls refused (its token embeddings after
its head; card 7; its base written over the target's). On rig 1 the real file: 34 of 34 at `draft_layout`'s offsets
(the layout r22a's 2,554 pointers into the draft buffer all start a tensor of), 2,686,492,672 bytes read back equal,
upload 38,478 ms. **PASS.**

**Not yet:** the draft and verify lists as templates and rules, the step in `gp10x_chat --draft`, the run against r22
(draft.md, "What is left").
## 2026-12-04 13:58–16:25: a token's time on the port, 313 → 52.6 ms (LA99, rig 2)

**What:** a timeline of the chat program's passes (TSC stamps in a ring, `-DTIMELINE`, `tools/speed/timeline.py`)
showed where 313 ms a token went on rig 2: 240 ms of a reply pass was the CPU writing launch slots into card memory
(140 ms of it reading each QMD field back across the card's PCIe link), the cards ran ~60 ms, and only after the CPU had
built everything. Then, measured after each step: the QMD built on the stack; slots built in host memory and written
only where they differ from a host shadow; the push buffer handed over after every launch; 2-D copies on the copy
engine; a keep-alive block on each card between its parts of a pass (the driver held every card at 1,354 MHz; with it
1,860–1,911); the prompt's next pass's token rows asked of the kernel ahead, a reply pass's 17 rows at once; every list's
slots written before the first pass; a card's inputs and hop in as one copy batch. Merged with LA87 (the templates'
lists, the port's own start state) before the last two measurements. Details and every number: [speed.md](speed.md).

**Tests:** every run on rig 2 answered r15's message with Miner Llama's 24 tokens (seed 42), including the experiment
runs except the two that hung on purpose (no data-cache invalidation, no wait for idle). The final build, two runs:
**52.74 and 52.61 ms a token**, prompt 1,361 and 1,349 ms; Miner Llama v5 with the same settings on rig 2: 62.11 ms a
token in a server's first request with CUDA graphs (52.01 later), 72.05 with graphs off (60.44 later); its prompt 1,272
and 1,041 ms (627 and 604 later). `check_all.sh` 36 of 36 on the first fix set and on the tree with the keep-alive (before the merge with
LA87); on the merged tree 31 checks passed (the launch code's among them) before the run was stopped on the owner's
word, none failed; the rest is the main session's suite. The pushed tree also takes LA93's, LA97's (the chat loop) and
LA40's commits, merged after the measurements: built (plain, and with `-DTIMELINE -DEXPERIMENTS`), not run on a rig.

**What did not work:** dropping the shader-data and texture-data cache invalidation, or every wait for idle, hangs a
pass (some kernels poll memory); the QMD's membars and per-launch release cost under 0.5 ms; chained dependent grids
(QMD 2.1's dependent-QMD fields) run correctly but gain nothing while a chain waits for its building.

## 2026-12-04 16:08–17:30: a super simple network in our own program (LA103)

**What:** after the switch, a laptop on a cable can reach `own.bin` ([own_network.md](own_network.md)): an RTL8111/8168
driver (`own/own_r8168.asm`, written from the 8168E-VL's register behaviour: the chip and its PHY taken over from the
state Linux leaves, the PHY reset and powered on, polled rings in own.bin's memory) under upstream llm.asm's NIC seam,
with upstream's network stack included unchanged (`own/own_net.asm`: ARP, IPv4, ICMP, UDP and its DHCP client, TCP;
its e1000 driver too, for QEMU). The address, safely: upstream's DHCP client first (a lease from the home router when
the rig is on its switch); only when no DHCP server answers within 6 s (a cable straight to a laptop) own.bin serves
one address itself (10.106.6.1 the rig, 10.106.6.2 the first computer that asks; the mask only, no router, no DNS; a
NAK for any other address asked for; serving stops for good when any other DHCP server answers). Ping answered, the
gateway pinged after a lease. A console on TCP port 8080: the newest connection is the console, its lines are the
program's stdin through the layer and the program's output goes back to it; a disconnect is not the end of input,
Ctrl-D alone is; without a program own.bin echoes each line itself. `own_load --net` (hosted: `--net-dev`, the chip
held through VFIO with own.bin's image in its IOMMU domain at its own address).

**Test, QEMU** (`own/qemu_net_test.sh`, an e1000; `own/net_peer.py` the other end, a pcap of every frame on the tap):
four runs PASS on both ends: QEMU's user network (a lease, the gateway pinged, the console through a port forward); a
router on a tap (the lease taken, ping answered, no DHCP reply of own.bin's own); a laptop on a tap with no server
(silent during its wait, then OFFER 10.106.6.2 without router or DNS 8.1 s after its first DISCOVER, NAK for another
network's address, ACK, ping, a renewal ACKed, and no more offers once a second server's OFFER appeared); the echo
program through the layer with its stdin and stdout on the console. Each with the console checks (lines, a line in
pieces, two in one segment, a reconnect, a takeover, 12 s idle, Ctrl-D).

**Test, rig 2 hosted under Linux** (the chip moved to vfio-pci for 31 s by a script that put r8169 back by itself): the
real RTL8168E-VL (XID 2c9; its PHY found powered down, reset and on), 1000 Mbit/s full duplex, a DHCP lease from the
home router in 3.8 s, the gateway 3 of 3 echo replies; a computer on the same network: ping 3 of 3 and every console
check: **PASS**. The switch with the owner's laptop on a cable is next.

## 2026-12-04 17:10–18:20: the chat in our own program, built and tested up to the switch (LA100)

**What:** after the switch `own.bin` runs the chat program itself ([own_program.md](own_program.md), "LA100: the
chat"): `gp10x_chat --resume <state> <first shard> --chat`, unchanged (LA97's loop, LA99's speed, LA95's lists, LA86's
start state), resumed from its holder's state through the layer, its stdin and stdout the network console (LA103),
the n-gram table read from the SSD by own.bin's driver (LA91), the first shard's header (the vocabulary, merges and
template, 10,967,904 bytes) and all 248,320 rows of `token_embd` (273,152,000 bytes) handed over in RAM, each card's
temperature watched. New in the layer (`own/own_chat.asm`): `ppoll`/`poll` on the console, Ctrl-C as `rt_sigpending`'s
answer (the console's connection going away during a reply, which is Ctrl-C in `nc`, or a line holding only Ctrl-C),
`rt_sigtimedwait`, `getrandom` (RDRAND), `dup`/`dup2`, the header copied into the program's mapping of the shard, the
preflight stopping at the chat's "resumed" line (the resumed chat starts LA99's keep-alive block on every card before its
prompt). Hosted (`own/own_chat_load.c`): `--con-port` (the console on 127.0.0.1), `--host-file` (the table through
Linux). The loader puts own.bin above the program's image when that reaches past 64 MiB (the chat's: 70 MB).

**Test, at the desk** (hosted, no card; `own/chat_desk_test.sh`): the chat's text code (`conv_desk --dry`) through the
layer with its console on a TCP port: LA97's messages, 2,292 bytes of output byte for byte as under Linux; a stand-in
for the chat's other calls (`own/qemu_chat_int.asm`): `getrandom`, `dup`, `dup2`, `TCGETS`, a reply stopped by a dropped
connection and one by a `^C` line. **PASS.**

**Test, QEMU** (`own/qemu_net_test.sh`'s new `chat` and `chatint` runs, an e1000): the same through own.bin's network
console: the text code's output byte for byte as under Linux; the stand-in's reply stopped by a dropped connection and
by a `^C` line. **PASS** (both). The other own.bin benches (LA103's network runs, LA93's keyboard, LA90's, LA91's disk) pass with
the new image.

**Test, rig 2 under the driver** (the switch script's dry run; hosted, the console on 127.0.0.1, the table through
Linux): the holder held, the preflight remade 3,642 of 3,642 card mappings and stopped before the cards, the image with
the chat and the network loaded (own.bin at 0x4400000, the blob 339,681,280 bytes, 3,618 MiB of RAM left for the
program) and unloaded; **the hosted chat, seed 42: turn 1 59 of 59, turn 2 53 of 53, turn 3 67 of 67 reply ids Miner
Llama's** (LA97's three-turn reference), the kept and fed tokens as the server's, 412 to 413 ms a token (every copy
through the CPU after a resume: QUEUES LA81); a fourth turn stopped by closing the connection, a new connection got the
prompt, `/quit`: exit 0, **PASS** (100.5 s). A second dry run with the final image and no seed (each turn's seed from `getrandom`): three turns, the second stopped by a `^C` line, `/quit`: PASS. The switch, with the owner at the console for the disk's
passphrase and at `nc`, is next.

## 2026-12-04 17:15–18:50: the copies on the copy engines after a resume, and the keep-alive (LA81, LA108; rig 1)

**What:** a resumed process (LA79's `gp10x_resume`, used by `gp10x_chat --resume` and by our own program after the
switch) made every copy with the CPU, because the copy channel's push buffer and semaphore were in the holder's system
memory; the chat resumed took 663 ms a token. Now `gp10x_hold_save` allocates per card a 2 MiB copy area in card memory
mapped for the CPU (its address in the state file's header); the resume makes it the card's `GPU_INIT_PB_VA` (push
buffer +0, semaphore +0x8000, two bounce buffers), and `dma_any` runs on the copy engine through it: card to card at
once, host memory through the bounce buffers (16-byte non-temporal stores in, streaming loads out); a card without an
area keeps the CPU's copies (`g_copy_cpu`). In the chat (`gen_chat.py`, LA81 block): inputs and hop in staged in the
area (`dma_stage`) and sent as one batch, 2-D copies on the copy engine, the keep-alive made by the holder for every
card (its word now in card memory) and started after a resume, the word set back to 0 at each process's first block.
Card memory, so the same code under the driver and after the switch; no page table touched, no driver call
([resume.md](resume.md)).

**Test** (rig 1 under the driver; census r15's message, seed 42, 24 tokens; hold, then resume while it holds, against
the same build not resumed): every run 24 of 24 tokens Miner Llama's, every resumed run 9 of 9 cards on their copy
engines. With r15's token rows kept in the page cache during the load (rig 1's first shard is on a USB disk; cold rows
cost ~10 ms a reply pass, up to ~50 resumed): **resumed 58.78 and 60.83 ms a token, not resumed 58.39 and 61.96**; the
final build resumed 58.74; prompts 1,822–1,954 against 1,355–1,364 ms. With the rows from the disk: resumed 70.70 and
65.43, not resumed 60.70 and 54.78. The cards in the resumed passes: P0, 1,860–1,911 MHz, 4,006 MHz memory. Timelines:
the resumed hop out 30.78 ms a prompt pass and 6.88 a reply pass (1.71 and 0.49 not resumed), the rest the same; a probe
build read card 0's copy area through BAR1 at 12 MB/s with streaming loads (11 with four lines in flight, 3 with 8-byte
loads): the prompt's hops read back are the ~520 ms left. Desk: `chat_resume` PASS on the final tree; 13,344
instructions, none outside the Celeron's. **PASS.**

## 2026-12-04 19:10–19:40: the chat after the switch on rig 1; the keyboard when the network does not come up

**What:** LA100's switch (`handover20.sh`) on rig 1 with the LA81 build: the first switch set up all nine cards,
resumed the chat with its copies on the copy engines (9 of 9) and passed the disk's check (368 of 368 rows), but the
network chip did not come up (0 frames), so the chat read the end of input at once and the run said FAIL. Rig 1's chip
has its registers above 4 GiB (0x2ff2104000), unlike the hosted test's path; the failing step's line scrolled away.
`netc_start` now falls back to the keyboard: with no chip, `OWN_F_NET` is cleared and the program's stdin is the rig's
USB keyboard, its stdout the screen ([own_network.md](own_network.md)).

**Test:** own.bin built; `qemu_kbd_test.sh`, `qemu_net_test.sh` (slirp, layer, chat, chatint), `qemu_reply_test.sh`
pass. Rig 1, second switch with it: the owner chatted at the rig's keyboard ("it worked"). **PASS** (the network after
the switch on rig 1: open).
