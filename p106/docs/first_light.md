# First light on a P106 rig: the kit and how to read it

**What it is (2026-12-03):** everything the port can do without a card, packed for the first session on a rig
(QUEUES row LA13): four test programs for nine cards, one of Miner Llama's compiled kernels run with real data, three
timing programs (LA23), the model load and the n-gram table bench for the model step, the host-cost bench (LA14), a
runner that runs them under a time limit and says in plain terms what failed, and NVIDIA's status names. On the fake
driver the whole kit passes (with the model step on a 149-tensor, three-shard model), a refused class is reported as
the step and status it is, and a card that never runs its channel is reported as a hang at the semaphore wait it is
(`p106/rig/check_first_light.sh`, which also scans every program in the kit, as linked, for instructions the
Celeron lacks: none).

## Build, copy, run

```sh
# on the build host, in the p106 build image (OGKM: open-gpu-kernel-modules 580.178.04; CUBINS: the carved cubins)
OGKM=... CUBINS=... KIT_REV=$(git rev-parse --short HEAD) p106/rig/build_first_light.sh out/
# copy out/first_light.tar.gz to the rig, check its md5, unpack, then as root:
./first_light/first_light.sh
```

Each step runs with `-v`, so `gpu_init` reports every step on stderr; a step that does not finish in 60 s
(`LIMIT=...`) is stopped. The log `first_light_<time>.log` keeps every line.

| Step | Program | What passing shows |
|---|---|---|
| 1 | `gp10x_driver_test` | the 580 driver takes the Pascal call sequence (objects, USERD map, channels); `GPPut` kicks a channel; the copy engine moves 64 KiB through VRAM and back; a QMD 2.1 launch of the smoke kernel completes (its release semaphore arrives) and its output is right (`out[tid] = tid * 3 + 7`: the hand-assembled machine code, the constant bank's parameters and the stack pointer all work) |
| 2 | `gp10x_multi_test` | nine cards in one process: one client, one UVM address space, a context per card; a round trip and a launch on each; 64 KiB through all nine with the CPU between |
| 3 | `gp10x_hop_test` | the CPU-free hop: a host buffer of card *i* shared with card *i*+1 (system-memory duplicate), each card waiting on the one before's semaphore; then its time, 20 runs at Flash-Next's decode hop size (10,880 bytes) and 20 at 64 KiB, each checked ([hops.md](hops.md)) |
| 3b | `pcie_bw` | each card's PCIe bandwidth through its copy engine, 8 MiB each way with the data checked, then all cards at once ([loader.md](loader.md)) |
| 4 | `gp10x_fill_test` | one of Miner Llama's compiled kernels run with real data: `fill_kernel<float>` (cubin 124) found by its name in the module image, launched over 65,536 floats of VRAM, and every value read back (on the fake driver the kernel does not run, so the dry run expects "not written") |
| 4b | `gp10x_unary_test` | one of Miner Llama's compiled arithmetic kernels on real inputs: `unary_op_kernel<&op_relu_sqr, float>` (cubin 51) over 65,536 floats of mixed signs and magnitudes, every output compared with the CPU's `max(x, 0)²`, bit for bit; its parameters placed by the table `kernel_params.py` reads from the cubin and the fork's declaration ([kernel_meta.md](kernel_meta.md)) |
| 4c | `gp10x_scale_test` | one with a 4-D index: `scale_f32<float>` (cubin 34) over a 64 × 6 × 5 × 34 tensor written into rows padded to 72 floats, through three fast-division constants (`uint3` at offsets 28, 40, 52) and six strides; every value where the CPU puts it and the padding untouched. Its check and CPU reference (and step 4b's) are exercised on the fake driver by builds that emulate the kernels from their own parameter blocks (`tests/fakerm/check_kernel_tests.sh`) |
| 4d | `gp10x_quant_test` | the activation quantizer every quantized matrix product starts from: `quantize_q8_1` (cubin 30) on Flash-Next's row length (rows of 2,560 with 2,500 values: a partial and an all-zero block per row; 4 × 3 × 2 rows; a fast-division constant), 69,120 output bytes. The fork builds with `-use_fast_math`, so the kernel divides by an approximate reciprocal (`MUFU.RCP`); the check takes d and d·sum bit for bit and every q exactly, except within the reciprocal's error of a rounding boundary, where either neighbour passes. 744 planted exact ties (d = 4) are counted; the line says how many the card rounded the other way (0 if its reciprocal of 4 is exact). Self-tested like 4b and 4c |
| 5 | `sm61_timing` | the latencies of 14 fixed-latency instructions on the card, by correctness (QUEUES LA23, [instruction_timing.md](instruction_timing.md)) |
| 6 | `sm61_vtiming` | the time a dependent step of MUFU, conversions, POPC, FLO, SHFL, BAR and the loads takes (shared memory; VRAM and host memory through L2 and L1), by the clock; the load chains read words holding their own address, so none can fault |
| 7 | `sm61_throughput` | how many instructions per clock each pipe sustains with 1,024 threads per SM (FFMA, FADD, IADD, XMAD, IDP.4A, LOP3, SHL, MUFU, LDS, SHFL) |
| 7b | `launch_cost` | what one launch costs when a push buffer replays a list of them, back to back and with waits ([launch_graph.md](launch_graph.md)) |
| 8 (with `MODEL=<first shard>`) | `gp10x_load_test` | the Swift files placed on the nine cards as Miner Llama places them and every tensor read back from VRAM against the file (LA31r; `LOAD_LIMIT`, 3600 s by default) |
| 9 (with `MODEL`) | `table_reads` | what one token's 16 n-gram table rows cost from the SSD: the row numbers alone, cold page faults, asking ahead with `madvise` as Miner Llama does, warm ([table_reads.md](table_reads.md)); no card involved |

Step 4 reads back what a compiled kernel computed. Steps 5–7 print numbers to copy into the timing notes (they pass
when they print them); step 9 prints per-token percentiles. `run_host_costs.sh` (LA14) is in the kit too, run on its
own as root ([host_costs.md](host_costs.md)): `./first_light/run_host_costs.sh ./first_light/host_costs`. The module tests of the fake-driver suite (every kernel of two
cubins launched once) stay out of the kit: they pass zero parameters, which on a card would make kernels read address
0 and kill the channel.

## Reading a failure

| Report | Meaning | First suspect |
|---|---|---|
| `failed at step N: <what>; RM said <NV_ERR_...>` | `gpu_init` stopped at that driver call, and the driver's status says why (`nv_status.tsv`, NVIDIA's own names) | the struct or class for that call ([driver_gp10x.md](driver_gp10x.md)); steps 1–8: the device files and UVM; 23–31: channels and USERD |
| `HUNG ... gpu_init step 35` (or 36) | the compute (copy) channel never ran its first push buffer: its semaphore never arrived | the USERD mapping and its in-page offset, the `GPPut` write, the GPFIFO entry format, the channel group's schedule |
| `HUNG ... none` | `gpu_init` finished; the test's own wait hung | the launch (QMD) or the copy for that step: compare with what the fake driver checked |
| `exit N` with other output | a test's own check failed (e.g. `copy mismatch`, `release0 not written`) | the data path of that step |

## What the first run decides

Open points that only a card answers, each tied to a step: whether the 580 driver accepts upstream's call order
without a version check (step 1); `QMD_VERSION` fields zero or 2.1, the stack pointer's start value, constant bank 0's
unknown offset `0x10c` (step 1, then a smoke-kernel readback); the USERD mapping on real BAR1 memory (step 1); one
UVM address space with nine GPUs (step 2); the system-memory duplicate across two P106s (step 3); the `vprintf` stub
(step 4, only if a kernel aborts).

## First light on a rig (2026-12-03, rig 2: nine P106-090, driver 580.178.04, stock clocks, just booted)

Every program of the kit run by hand, one at a time, the kernel log checked after each.

| Step | Result |
|---|---|
| 1 `gp10x_driver_test` | **passed the first time:** all 36 `gpu_init` steps against the real driver, a 64 KiB round trip through the copy engine, the hand-assembled smoke kernel launched and its output right |
| 2 `gp10x_multi_test` | nine cards in one process, a round trip and a launch on each, data chained through all nine: passed |
| 3 `gp10x_hop_test` | the CPU-free hop through nine cards, every run checked: 10,880 bytes (one token at the decode hop size) 1,106 µs a run through nine cards, **138 µs a hop** (least run 1,092 µs); 64 KiB 746 µs a hop. Miner Llama v5's staged ring takes 126.7 µs for one token's hop measured alone on rig 1 (C140 in `llms-on-crypto-mining-rigs`, `docs/data/2026-11-28_hop_speedup`) |
| 3b `pcie_bw` | each card 188 MB/s host to VRAM (card 4: 199) and 212–213 MB/s back, every byte checked; all nine at once 788 and 792 MB/s in two runs |
| 4 `gp10x_fill_test` | 65,536 values read back: right |
| 4b `gp10x_unary_test` | relu² on 65,536 values, each equal to the CPU's bit for bit |
| 4c `gp10x_scale_test` | scale_f32 with a 4-D index, 65,280 values where the CPU puts them, padding untouched |
| 4d `gp10x_quant_test` | quantize_q8_1, all 69,120 bytes right; the 744 planted exact ties all rounded as an exact division would, so `MUFU.RCP` of 4 is exact |
| 5 `sm61_timing` | **IADD, FFMA, XMAD, IDP.4A, ISCADD, FADD.FTZ: 6 cycles** (the smallest stall that gives the right count). The eight "identity + IADD" pairs say 1 cycle, which only shows the design cannot measure them: an identity step leaves R0 unchanged, so a stale read looks like a fresh one (redone the same morning, 09:44: each step writes R2 from R0 and the IADD computes R0 = R2 + 1; MOV, PRMT, SEL, IMNMX, LOP.OR, BFE and SHL: **6 cycles** each; LOP3 left out, the encoder accepting no form of it that does not read the destination) |
| 6 `sm61_vtiming` | a dependent step: MUFU RCP/RSQ/SQRT/SIN 13.0 cycles, EX2 14.6, LG2 13.7, COS 12.0; POPC 14.6; FLO 13.0; I2F then F2I 26.0; SHFL.IDX 24.0; BAR.SYNC 10.7; LDS 24.0; LDG.E from VRAM 73.2 and from host memory 57.6 (through L2), LDG.E.CI 82.4 and 82.1 |
| 7 `sm61_throughput` | per SM per clock with 1,024 threads: FFMA 98.4 and 98.2 (two runs), FADD 98.3 and 98.5, IADD 98.2 and 98.8, XMAD 97.2 and 98.3, IDP.4A 97.5 and 97.8, LOP3 98.4 and 99.1, SHL 62.5 and 63.0, MUFU.RCP 31.6 and 31.7, LDS 31.3 and 31.4, SHFL.IDX 31.0 and 31.0 |
| 7b `launch_cost` | from one push buffer: the first launch 15 µs, each more **5.5 µs** back to back and 6.6 µs with a wait for idle after each (the same with and without the cache bits below) |

**Two faults found, both mine, both fixed (fork, the next commit):**
- **The variable-latency kernels declared no barrier** while one of them runs `BAR.SYNC 0`: the card stopped it with
  Xid 13 "Illegal Instruction Parameter" (warp error 0x0b) on card 0, and the program waited 90 s for a semaphore that
  never came. The card recovered by itself: the next programs ran on it, memory back to 0. Fix: one barrier declared.
- **Launches after the first read the first one's parameters:** the descriptor (QMD) and constant bank 0 sit at the same
  address launch after launch, and the CPU rewrites them in place; the SMs kept the old constants, so every timing
  kernel wrote its result over the first one's. Fix: every launch sets the QMD's invalidate bits for the constant,
  shader-data and texture-data caches (as Mesa's Kepler launch does). Single-launch tests could not show it.

**The model step (LA31r), 2026-12-03:** the first load of the release file (Swift Qwen3.8-Flash-Next Pascal Q2 GGUF, two
weight shards on rig 2's USB sticks, which read 420 and 208 MB/s in large reads) read only 14 MB/s and was stopped. Not
the disk: the loader ran one CPU core flat, copying each chunk into its staging buffer, which was allocated uncached for
the CPU. With the staging buffers (and the test's read-back buffers) allocated cached (`GPU_ALLOC_CACHED`, as upstream's
engine does for its host buffers; the copy engine's reads snoop the caches) the load reads ~140–184 MB/s, the copy
engine's rate to one card, since the loader fills the cards one at a time in file order. The loader also asks the
kernel to read the mapped file ahead (`gguf_willneed`), which alone did not help.

**The model step passed (09:49–09:57, rig 2, the cached loader):** all 1,224 tensors of Swift Qwen3.8-Flash-Next
Pascal Q2 GGUF (pmix-q2-fast), 37,470,389,760 bytes, placed on the nine cards as Miner Llama places them and every one
read back from VRAM equal to the file, in 8:03 (483 s) for the upload and the full read-back together; 411 s of user
time (the CPU spins while it waits for the copy engine); peak resident memory 3.0 GiB, nearly all of it pages of the
memory-mapped shards (reclaimable, but worth dropping behind the cursor on a 4 GB host). No kernel-log error. That was
my own Pascal file, not the one v5's preset runs (a slip in choosing the folder: both sit in the rig's Flash-Next
folder); the preset's file followed:

**The preset's file (10:12–10:20, rig 2, kit `bb5337da`'s loader):** the maker's Swift GSQ-RCO Q2_0 that Miner Llama
v5's preset loads (`PRESET_MODEL`): all 1,224 tensors, 37,465,638,400 bytes on the cards, every one read back equal,
in 7:38 (459 s), 408.86 s of user time, peak resident memory 3,122,016 kB (3.0 GiB). No kernel-log error, the cards
back to 0 MiB after.

**The hop in chunks (10:00, rig 2):** the decode size (10,880 bytes) through nine cards with each hop cut into chunks,
every chunk released and acquired on its own semaphore value: whole hops 1,108 µs a run (138 µs a hop), 2 chunks 759
µs (94), 4 chunks 638 µs (79), 8 chunks 612 µs (76), 20 runs each, every run's bytes checked. In this chain every card
copies in and out, so chunks also pipeline across cards, which a decode (a card's compute between two hops) cannot;
the fair comparison with Miner Llama's 126.7 µs for one hop alone is a single hop, timed next (LA33r).

**One hop alone (10:05, rig 2, kit `bb5337da`):** the same test built for two cards (`gp10x_hop2_test`, card 0 to card
1), three loads, against the nine-card chain in the same minute. A whole one-token hop (10,880 bytes) takes **122.6 µs**:
a two-card run takes 247 µs in all three loads and a nine-card run 1,105, and the seven extra hops cost
(1,105 − 247) / 7. A whole four-token verify hop (43,520 bytes) takes **444.6 µs** ((4,008 − 896) / 7; the two-card
run 897, 896 and 896 µs in the three loads). Both are the bytes at card 0's measured link speed (188 MB/s in, 212 out:
109.1 and 436.3 µs) plus 13.5 and 8.3 µs for the semaphore and the copy starts. Miner Llama v5's staged hop of the same
bytes takes 126.7 µs for one token (2 chunks) and 336.9 µs for four tokens (4 chunks, the preset's `GGML_CUDA_HOP_CHUNKS`).
So the hop without the CPU costs the same as Miner Llama's at one token: the x1 link's bytes are the floor, not the
CPU. At four tokens Miner Llama's chunks win, because card *i*'s copy out and card *i*+1's copy in overlap.

Chunks in the two-card run gained less than that overlap promises: 896, 742, 687 and 670 µs a run for 1, 2, 4 and 8
chunks at 43,520 bytes (the copies alone predict 873, 654, 545 and 491 µs plus the fixed cost). In this test card 0
also copies the source in before each chunk goes out and card 1 copies each chunk on to the output, in the same
channel, so each card's channel carries twice a hop's copies. A hop-only run (card 0's chunks already in VRAM, card 1's
check after the clock) is the number that settles what chunked hops give without the CPU (QUEUES LA47).

**The hop alone (10:08, rig 2, kit `e7cc29ce`, `gp10x_hopo_test`):** built with `-DHOP_ONLY`, each timed run puts new
bytes in card 0's VRAM before the clock, times card 0's copy out, the semaphore and card 1's copy in (the host's
submission of both push buffers and its wait on the last semaphore included, as in Miner Llama's bench), and copies
card 1's VRAM out after the clock to check every byte. Mean of 20 runs, three loads:

| hop | whole | 2 chunks | 4 chunks | 8 chunks | Miner Llama v5 (C140) |
|---|---|---|---|---|---|
| one token, 10,880 bytes | 129, 129, 129 µs | **110, 110, 110** | 122, 122, 121 | 147, 147, 147 | 126.7 (2 chunks), 130.2 (4) |
| four tokens, 43,520 bytes | 456, 457, 457 | 362, 362, 362 | **323, 324, 324** | 331, 332, 330 | 377.7 (2 chunks), 336.9 (4) |

So the hop without the CPU is faster than Miner Llama's staged ring at its own best chunk counts: 110 against 126.7 µs
at one token (−16.7 µs) and 323, 324 and 324 against 336.9 µs at four tokens (−13 µs, the preset's 4 chunks). On a
verify pass's eight hops that is est. 0.1 ms: a small gain, the hop is not where the port wins. 8 chunks lose to 4
because each chunk costs est. 7 µs beyond its bytes (the four-token hop's bytes at 8 chunks, the slower copy in plus
one chunk out, predict 257 µs and the fixed part 20); the copy channel's semaphore acquire retry is the suspect (QUEUES
LA48).

**A launch replayed from the census (10:40, rig 2, kit `3ee91c50`, `gp10x_replay_test`):** launch 1 of a verify pass
on card 0, the hyper-connection mixer's fused norm `rms_norm_f32<float, 1024, 1, true, true, false, false, float>`
(llama-server.22), launched by the port with the parameter block exactly as Miner Llama's census recorded it (228
bytes: 2,560 columns, 4 rows of 4 channels, the strides, eps, the weights' fast-division constants), only its three
pointers moved to the test's buffers (x, dst and the weights). All 40,960 outputs within 1e-5 of the CPU's double
computation, in both of two runs; the negative control (the CPU's weights row taken by channel instead of row) is
refused at float 2,560. It is the first of the 2,690 launches of a verify pass done the way the port will do them all
(census.md, "A verify pass as a replay table").

**The second launch replayed (10:50, rig 2, kit `a95d3e9f`, `gp10x_replay_mmv_test`):** launch 2 of the same pass, the
mixer's BF16 product `mul_mat_vec_bf16_pascal<32, 4, 4, false>` (llama-server.13) with its 52-byte census block (320
rows of 10,240 BF16 weights, 4 token columns), only the weights, the activations and dst moved to the test's buffers:
all 1,280 sums within 1e-5 of the sum of their terms' magnitudes from the CPU's double sums, in both of two runs; the
negative control (the CPU taking the next row's weights) refused at float 0. `gp10x_replay_test` passed again in the
same minute.

**The upload alone (10:34–10:52, `gp10x_load_test -n`, the preset's file):** rig 2 202,558 ms (3:22.6, 37.47 GB, about
185 MB/s); rig 1 268,536 ms (4:28.5). Miner Llama's own upload of the same file on rig 1 took about 281 s (the census
run's allocation log: its first weight buffer allocated at 0.02 s, the K/V cache, which follows the upload, at
281.04 s). So the port's load is as fast as Miner Llama's on the same rig and both are bound by the drives, which is
what LA46 (filling the cards in parallel) has to beat.

**A third launch kind (10:56–10:57, rig 2, kit `419c33cd`, `gp10x_replay_silu_test`):** launch 4, the SiLU
`unary_op_kernel<&op_silu, float>` (llama-server.51) with its 20-byte census block (k = 1,280, done in place in the
census; here from one buffer into another), the CPU's value x / (1 + expf(-x)) with glibc's expf (`gp10x_expf`): all
1,280 within 1e-5, in both of two runs; the negative control (the CPU computing x / (1 + expf(x))) refused at float 0.
The kernel's name in the cubin carries a build hash the census drops, so `replay_block.py --cubin` takes the exact
name from the cubin. (The first build crashed on the host, not the card: an SSE `xorps` with an unaligned memory
operand in the CPU's check, which the fake driver never reached because no kernel writes there; fixed with an integer
sign flip.)

**The broadcast add and multiply (11:02, rig 2, kit `a8c6a3ef`, `gp10x_replay_add_test`, `gp10x_replay_mul_test`):**
launches 11 and 13, `k_bin_bcast<op_add>` adding `blk.0.ssm_dt.bias` and `k_bin_bcast<op_mul>` multiplying by
`blk.0.ssm_a` (llama-server.107), each with its 152-byte census block (a [4, 48] activation and a 48-value vector
broadcast over its rows, the fused pointer pack at offset 144 moved too): all 192 values bit for bit the CPU's `addss`
and `mulss`, in both of two runs each; the negative control (the CPU taking the vector's next value) refused at float 0.
With the norm, the BF16 product and the SiLU passing again in the same minute, five launch kinds of a verify pass now
run on the port from Miner Llama's own parameter blocks.

**The BF16 product's other instances (11:04, rig 2, kit `f27c620c`):** the replay test now takes its shape from the
census's block (`replay_block.py` defines every 4-byte word; the test checks at assembly time that the rows and columns
are contiguous), so the same test replays launches 5 (`<8, 4, 4>`, `blk.0.hc_attn_up`, 10,240 rows of 320 weights),
10 (`<128, 2, 4>`, `blk.0.ssm_alpha`, 48 rows of 2,560) and 22 (`<128, 1, 4>`, `blk.0.hc_attn_inject`, 4 rows of
10,240): every sum within 1e-5 of the CPU's, in both of two runs each. That makes eight of the verify pass's 87 kernel
instances replayed from the census, covering 796 of its 2,690 launches (113 of card 0's 342).

**The sigmoid and the scale (11:06–11:07, rig 2, kits `ebed04d1` and `5273b1f0`):** the unary test takes k from the
block and its op at build time: launch 15, `unary_op_kernel<&op_sigmoid, float>`, every value within 1e-5 of
1 / (1 + expf(-x)); launch 3, `scale_f32` (in the census 0.25 x + 0 over 1,280 values, in place), every value bit for
bit the CPU's float; both in two runs each, and the kit's own scale test (its own parameters) passing in the same
minute. Ten of the pass's 87 kernel instances replayed now, covering 1,005 of its 2,690 launches (140 of card
0's 342).

**The activation quantizer (11:11, rig 2, kit `7c4b5f6a`, `gp10x_replay_quant_test`):** `gp10x_quant_test` built with
`-DREPLAY` takes the shape, the grid, the kernel's name and the parameter block from launch 7 of the census's pass
(`quantize_q8_1`: 4 rows of 2,560 values, contiguous; checked at assembly time against the grid the test would compute)
and moves only x and vy: all 11,520 output bytes right (each block's d and d · sum exactly the CPU's halves, every q
roundf(x / d) within the reciprocal's error; 124 q at an exact tie, none rounded the other way), in both of two runs;
the test's own shape passed again in the same minute. Eleven of the pass's 87 kernel instances replayed now, covering
1,317 of its 2,690 launches (177 of card 0's 342).

**The hyper-connection mixer's input (11:16, rig 2, kit `3dcb470e`, `gp10x_replay_hcpre_test`):** launch 6,
`dsv4_hc_pre_f32<true>` (llama-server.122) with its 116-byte census block (2,560 values, 4 streams, 4 tokens,
contiguous, scale 0.25), only x, the gate weights and dst moved: every one of the 10,240 outputs within 1e-5 of
0.25 · Σ x · sigmoid(w) (glibc's expf for the sigmoid), in both of two runs; the negative control (the CPU leaving out
the last stream) refused at float 0. Twelve of the pass's 87 kernel instances replayed now, covering 1,413 of its
2,690 launches (189 of card 0's 342).

**The hyper-connection mixer's output (11:19, rig 2, kit `4a12bee8`, `gp10x_replay_hcpost_test`):** launch 23,
`dsv4_hc_post_f32<false, true>` (llama-server.122) with its 176-byte census block (2,560 values, 4 streams, 4 tokens,
no mixing matrix, gate scales 0.25 in and 2 out), only x, the residual, post and dst moved: all 40,960 outputs within
1e-5 of x · 2 · sigmoid(0.25 · post) + residual, in both of two runs; the negative control (the CPU leaving out the
residual) refused at float 0. Thirteen of the pass's 87 kernel instances replayed now, covering 1,509 of its 2,690
launches (201 of card 0's 342).

**The MoE's weighted sum (11:21, rig 2, kit `d9bc943c`, `gp10x_replay_moered_test`):** launch 35,
`moe_weighted_reduction_f32` (llama-server.21) with its 44-byte census block (2,560 values, 10 experts a token, 4
tokens), only the experts' outputs, the router weights and dst moved: all 10,240 outputs within 1e-5 of the sum of
w · out over the token's experts, in both of two runs; the negative control (the CPU leaving out the last expert)
refused at float 0. Fourteen of the pass's 87 kernel instances replayed now, covering 1,557 of its 2,690 launches (207
of card 0's 342).

**The Gated DeltaNet output's gated norm (11:24, rig 2, kit `b557e2e9`, `gp10x_replay_gnorm_test`):** launch 19,
`gated_rms_norm_f32` (llama-server.128) with its 116-byte census block (192 rows of 128: 48 heads × 4 tokens), only x,
the norm weights `blk.0.ssm_norm`, the gate and dst moved: all 24,576 outputs within 1e-5 of
x / sqrt(mean(x²) + eps) · w · sigmoid(z), in both of two runs; the negative control (the CPU leaving out the gate)
refused at float 0. Fifteen of the pass's 87 kernel instances replayed now, covering 1,593 of its 2,690 launches (212
of card 0's 342). What is left needs longer CPU references: the quantized products with their dequantization, the
F32 router product and its top-k, the Gated DeltaNet recurrence and convolution, the indexer and attention.

**Eight more of Miner Llama's kernels replayed, each with its negative control (12:55–12:57, rig 2, kit `5ec2122e`,
`replays/replays.sh`):** the RMS norm test now takes its sizes from the census block, so it replays the 32-thread
norm (launch 195: 2 rows of 128, the indexer's key norm) and the 128-thread one (launch 202: 24 heads of 256 over 4
tokens, x read with a row stride of 512, the attention's query norm) besides launch 1, and the unary test the
softplus (launch 12), the log (card 8's 2609), the square root (59) within 1e-5, and the absolute value (57), the sign
(56) and the step (card 8's 2603) bit for bit. Every test passed in both of two runs and every negative control was
refused. The square root first failed bit for bit at one of its 16 values, a last bit off
(`0x406c1087` against the correctly rounded `0x406c1086`): Miner Llama's CUDA code is built with `-use_fast_math`, so
its `sqrtf` is the approximate one; it is now checked within 1e-5 like the other approximate functions. 23 of the
pass's 87 kernel instances replayed, 1,692 of its 2,690 launches (224 of card 0's 342).

**The MoE's expert products replayed (13:06, rig 2, kit `115b34aa`, `replays/replays.sh`):** Miner Llama's Q2_0
product for several tokens at once, `mul_mat_vec_q2_0_pascal_mtok` (llama-server.132), with its census blocks and
only the pointers moved: launch 32, up and gate (640 rows of 2,560 weights per expert) fused with SwiGLU for 4 tokens
× 10 experts; launch 118, the same kernel with the shared expert in its extra block row; launch 34, the down rows
(2,560 of 640 weights, each token-expert entry with its own activations). The test fills 64 experts with random Q2_0
blocks and the activations with random Q8_1 blocks, and picks the expert ids so that the kernel's groups (the
entries that share an expert) come in sizes 1, 2, 3 and 4, with one slot skipped (id -1, whose rows must be exactly
0). Every output agrees with the CPU's double-precision sum (within 1e-5 of the sum of its terms' magnitudes, carried
through the SwiGLU), in both of two runs each; each negative control (the CPU taking the neighbouring expert)
refused. 25 of the pass's 87 kernel instances replayed, 1,788 of its 2,690 launches (236 of card 0's 342).

**The router's choice and the shared expert's gate replayed (13:14, rig 2, kit `a3237e52`):** `topk_moe_cuda<512>`
(launch 30, llama-server.48): per token the softmax over 512 experts' logits, the 10 most probable in order, their
probabilities divided by their sum. The logits are a permutation of 512 values 1/64 apart per token, so the expected
ids are exact: every id equal to the CPU's, every weight within 1e-5 of it, nothing written past a token's 10 ids.
`mul_mat_vec_f<float, float, 4, 256>` (launch 46, llama-server.14): the F32 row `ffn_gate_inp_shexp` times each of 4
tokens, within 1e-5 of the sum of its terms' magnitudes. Both passed in both of two runs; both negative controls
refused (the top-k's: the CPU leaving out the division by the sum; the product's: the next token's activations). 27
of the pass's 87 kernel instances replayed, 1,884 of its 2,690 launches (248 of card 0's 342).

Where the router's logits come from: no launch of the census reads `ffn_gate_inp` (F32, 2,560 × 512), and no
recorded launch writes the top-k's input between the last kernel that reads that buffer (launch 28) and the top-k
(launch 30). Miner Llama's dispatch explains it: `ggml_cuda_should_use_mmvf` takes an F32 product on compute 6.1 only
for at most 3 tokens, and a verify pass has 4, so the router's product goes to cuBLAS's SGEMM. cuBLAS reaches the
driver through `cuGetProcAddress`, which `launch_log.c` does not interpose, so those launches (one or more a layer)
are not in the census's 2,690. The port does not need cuBLAS for it: Miner Llama's own `mul_mat_vec_f` with 4 tokens
(launch 46's kernel) computes the same product with 512 rows, in another summation order, so the logits may differ in
their last bits; QUEUES LA56 checks that (and a census that also logs `cuGetProcAddress`'s launches confirms what
cuBLAS ran).

**Seven small element-wise kernels replayed (13:27, rig 2, kit `302dd055`, `gp10x_replay_elem_test.asm`):** the
float-to-int copy `cpy_scalar_contiguous<float, int>` (launch 67, truncated as `int32_t(x)`), the half-to-float copy
(70), `fill_kernel<float>` and `<half>` (185, 211: every value the block's, nothing past k), the gated sigmoid and
SiLU `unary_gated_op_kernel` (224, 331: op(x[j0]) · g[j1] with the block's n and offsets, within 1e-5) and
`op_clamp_kernel<float>` (58: the block's bounds, 1e-6 and +inf, over its 4-D strides), all bit for bit except the
gated two. Every test passed in both of two runs and every negative control was refused. 34 of the pass's 87 kernel
instances replayed, 2,011 of its 2,690 launches (265 of card 0's 342).

**The fifth BF16 product instance (13:58, rig 2, kit `cc9e9f6d`):** `mul_mat_vec_bf16_pascal<128, 4, 4>` (launch
184, the indexer's key projection of layer 3) with the BF16 replay test: every sum within 1e-5 of the CPU, in both of
two runs; the negative control refused. All 25 replays of the kit's `replays/` passed again. With the layer replay
([layer_replay.md](layer_replay.md)), 51 of the pass's 87 kernel instances are checked, 2,292 of its 2,690 launches
(312 of card 0's 342).
