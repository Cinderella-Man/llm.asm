# The P106's instruction latencies, measured on the card (QUEUES LA23)

**What (2026-12-03):** `p106/tools/sm61/gen_timing.py` writes timing kernels with the port's own sm_61 macros and
`p106/bench/sm61_timing.asm` runs them; both are in the first-light kit. The kernels are checked here (every one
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
clock instead (QUEUES LA23, the rest of its list).
