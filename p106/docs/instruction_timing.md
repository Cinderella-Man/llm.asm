# The P106's instruction latencies, measured on the card (QUEUES LA23)

**What (2026-12-03):** `p106/tools/sm61/gen_timing.py` writes timing kernels with the port's own sm_61 macros and
`p106/bench/sm61_timing.asm` runs them; both are in the first-light kit. The kernels are checked here (every one
reads back through `nvdisasm` as the instructions and stalls intended); the latencies come from the rig.

## Method: latency by correctness

Pascal does not hold back an instruction whose fixed-latency input is not ready: the stall count in the control word
is the only guard. So per instruction (IADD, FFMA, XMAD) and per stall s = 1..15, one single-thread kernel runs 48
dependent instructions `R0 = R0 op ...`, each adding 1 when it reads the new `R0`, issued s cycles apart. The result
is right (48, or 49.0 for FFMA from 1.0) only when s is at least the latency, so the smallest right s is the latency.
Each kernel also reads the clock (`CS2R SR_CLOCKLO`) around its chain, so the report shows that the chain took about
48 × s cycles. The program prints, per instruction, the results by stall and `<op> latency <n> cycles`.

## Checks here (`p106/bench/check_timing.sh`)

| Check | Result |
|---|---|
| the 45 kernels read back by `nvdisasm -b SM61` | each has 48 chain instructions at exactly its stall, and an `EXIT` |
| the hazard checker's learned distances (the least ptxas used in Miner Llama's code) | IADD → IADD 2 cycles, FFMA → FFMA 6, XMAD → XMAD 6 |
| the program on the fake driver | 45 launches, none run, "nothing written" (exit 3), as expected |
| host ISA | 174 instructions, none outside the Kaby Lake Celeron's |

The learned IADD distance of 2 cycles against the usual 6 for Maxwell-class integer adds is exactly what the card
should settle: a learned minimum is what ptxas did (perhaps with a reader that reads late), not what the hardware
needs. When the rig has measured them, the hazard checker's rules take the measured values where they differ.
More instruction classes (LOP3, SHF, PRMT, IDP.4A, MUFU, conversions, the memory loads and barriers named in LA23)
follow the same pattern; variable-latency ones are timed with the clock instead.
