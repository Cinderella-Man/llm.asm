# The P106's instruction latencies, measured on the card (QUEUES LA23)

**What (2026-12-03):** `p106/tools/sm61/gen_timing.py` writes timing kernels with the port's own sm_61 macros;
`p106/bench/sm61_timing.asm` runs the fixed-latency ones and `p106/bench/sm61_vtiming.asm` the variable-latency ones;
all are in the first-light kit. The kernels are checked here (every one
reads back through `nvdisasm` as the instructions and stalls intended); the latencies come from the rig.

## Method: latency by correctness

Pascal does not hold back an instruction whose fixed-latency input is not ready: the stall count in the control word
is the only guard. So per instruction and per stall s = 1..15, one single-thread kernel (210 in all) runs a chain issued
s cycles apart, in one of two shapes:

- **Counting chains** (IADD, FFMA, XMAD, IDP.4A, ISCADD, FADD.FTZ): 48 dependent steps `R0 = R0 op ...`, each adding 1
  when it reads the new `R0`. The result is right (48, or 49.0 from 1.0 for the float ones) only when s is at least
  the latency.
- **Identity steps paired with IADD** (MOV, PRMT, SEL, IMNMX, LOP.OR, LOP3, BFE, SHL): 24 times, the instruction
  rewrites `R0` with its own value at stall s, then `IADD R0 += 1` issues 15 cycles later (safe for any IADD). The
  IADD reads the identity step's result, so the count is right (24) only when s covered the identity step's latency;
  with a short s the IADD reads `R0` before the identity step has written it, and the late write throws the add away.

The smallest right s is the latency. Each kernel also reads the clock (`CS2R SR_CLOCKLO`) around its chain, so the
report shows that the chain took about 48 × s (or 24 × (s + 15)) cycles. The program prints, per instruction, the
results by stall and `<op> latency <n> cycles`; the instruction names come from a table the generator writes beside
the kernels, so a new instruction needs no change to the program.

Every operand stays inside what the learned encoder saw in Miner Llama's code: its guards refuse the rest at assembly
time. That shaped the set: plain FADD was seen only predicated, so FADD.FTZ stands in; IMNMX takes `min(R0, R0)`
because its immediate form was seen only below 2048; LOP3 uses LUT 0x5E with both other inputs zero (the learned LUTs
all have bits 1–4 and 6 set, and 0x5E passes `a` through when `b = c = 0`); BFE takes 31 bits from bit 0 (a length
of 32 is outside the learned field). SHF.R.W was seen only shifting by 16 under a real predicate, which gives no
identity on one register, so it waits for a form of its own (QUEUES LA23, the rest of its list).

## Checks here (`p106/bench/check_timing.sh`)

| Check | Result |
|---|---|
| the 210 kernels read back by `nvdisasm -b SM61` | each counting chain has 48 steps at exactly its stall; each paired chain 24 identity steps at its stall, each followed by an IADD at 15; every kernel ends in `EXIT` |
| the hazard checker's learned distances (the least ptxas used in Miner Llama's code) | IADD → IADD 2 cycles, FFMA → FFMA 6, XMAD → XMAD 6, IDP → IDP 2, ISCADD → ISCADD 2, FADD.FTZ → FADD.FTZ 2 |
| the program on the fake driver | 210 launches, none run, "nothing written" (exit 3), as expected |
| host ISA | 176 instructions, none outside the Kaby Lake Celeron's |

What worked and what didn't on the way: the first version (45 kernels, three instructions) passed as it stood; the
extension first failed at assembly on five operand choices outside the learned guards (FADD unpredicated, BFE length
32, IMNMX immediate 0x7FFFFFFF, LOP3 LUT 0xF0, SHF.R.W by 0), which is the guards doing their job: an encoding the
encoder never saw is refused rather than guessed. Four were replaced as above, SHF.R.W was dropped.

The learned distances of 2 cycles for IADD, IDP and ISCADD, against the usual 6 for Maxwell-class integer adds, are
exactly what the card should settle: a learned minimum is what ptxas did (perhaps with a reader that reads late), not
what the hardware needs. When the rig has measured them, the hazard checker's rules take the measured values where
they differ. MUFU, conversions, shared and global loads and barriers are variable-latency and are timed with the
clock instead (below).

## Variable-latency instructions: the time a dependent step takes

A variable-latency result is guarded by the card's scoreboard, not by a stall count: the producer sets a write
barrier, and a reader that waits on it is held until the result is written. So there is no smallest safe stall to
find; what matters for scheduling is how long a dependent step takes. Per instruction, two single-thread kernels run a
chain of 16 and of 32 dependent steps, each step waiting on barrier 0 (set by the step before) and setting it again,
issued 2 cycles apart; the clock is read before the chain and after it (the second read waits for the last step).
`(clock for 32 − clock for 16) / 16` is the time a step takes: the clock reads' own cost and anything the first step
pays once (a cold cache line) cancel.

| Instruction | Chain |
|---|---|
| MUFU.RCP, RSQ, SQRT, EX2, LG2, SIN, COS | `R0 = f(R0)` |
| POPC, FLO.U32 | `R0 = f(R0)` |
| I2F.F32.S32 then F2I.S32.F32.TRUNC | the round trip a step (two instructions) |
| SHFL.IDX | from lane 0, the only thread |
| BAR.SYNC 0 | one warp: the barrier's own cost |
| LDS.U.32 | `R0 = shared[R0]`, word 0 holding 0 |
| LDG.E, LDG.E.CI (VRAM) | `R2 = [R2:R3]`, the word holding its own address's low half: L2 hits (.E) and L1 hits (.E.CI) after the first |
| LDG.E, LDG.E.CI (host memory) | the same word in host memory: what reading mapped host memory costs (the mailbox hop polls it) |

The loads chase a pointer that points to itself, written by the host before the launches, so every load reads the
address it was given; none can fault, and the load chains run last in the kit in case one does. The program prints
`<op> <x.y> cycles a step (clock for 16 steps: a, for 32: b; result r)`.

| Check (`p106/bench/check_timing.sh`, `check_vtiming.py`) | Result |
|---|---|
| the 34 kernels read back by `nvdisasm` | each chain has its 16 or 32 steps between the clock reads, every step setting barrier 0 and waiting on it (the barrier chain sets none), the second clock read waiting for the last step |
| the hazard checker (rules learned from Miner Llama's code) | 0 findings |
| control: the same kernels with the chain's waits removed | refused: 878 findings (784 reads before the write barrier's wait, 94 writes) |
| the program on the fake driver | 34 launches, none run, "nothing written" (exit 3) |
| host ISA | 186 instructions, none outside the Kaby Lake Celeron's |

## Throughput with many warps

Latency says how long one dependent step takes; scheduling also needs how many independent instructions each pipe
takes per clock. `gen_timing.py --throughput` writes one kernel per instruction (FFMA, FADD.FTZ, IADD, XMAD, IDP.4A,
LOP3, SHL; MUFU.RCP, LDS, SHFL.IDX), run by `sm61_throughput.asm` as one block of 1,024 threads per SM (5 blocks).
Each thread computes its output slot from its thread and block ids, then runs independent chains of 32 steps: 8 chains
for the fixed-latency instructions, issued a cycle apart (so each chain's next step comes 8 cycles later, past every
learned latency), or 6 chains on their own scoreboards for the variable-latency ones; it stores its two clock readings.
Per block the program takes the first start and the last end over its threads, and from the median block prints
`<op> <x.y> per clock per SM (thread-instructions; block cycles: …)`. On Pascal one would expect 128 FFMA a clock per
SM (four 32-wide schedulers), fewer for XMAD and IDP.4A, 16 or 32 for MUFU; the rig says.

| Check (`check_timing.sh`, `check_ttiming.py`) | Result |
|---|---|
| the 10 kernels read back by `nvdisasm` | every chain step between the clock reads (8 × 32 or 6 × 32), the variable-latency ones each setting and waiting on its own scoreboard, the output slot from S2R first |
| the hazard checker and the dual-issue checker | 0 findings |
| control: the fixed-latency kernels as one dependent chain at stall 1 | refused: 1,785 findings (reads before the fixed latency) |
| the program on the fake driver | 10 launches, none run, "nothing written" (exit 3) |
| host ISA | 206 instructions, none outside the Kaby Lake Celeron's |

Left for LA23: SHF (no identity form in what the encoder learned) and register-bank conflicts (they cost time, not
correctness; LA51's profiles will show where they matter).
