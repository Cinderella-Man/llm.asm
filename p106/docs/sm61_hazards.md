# Checking Pascal (sm_61) schedules for hazards

**Result (2026-12-03):** `p106/tools/sm61/sched.py` learns Pascal's scheduling rules from the code NVIDIA's compiler
scheduled (Miner Llama v5's 9,939,852 sm_61 instructions) and checks any kernel's control words against them. On the
deliberately broken schedules of the negative controls it finds every break (3,000 of 3,000 in each of three kinds);
on correct compiler output it raises 910 false alarms in 9,939,852 instructions (0.009 %), and 2,640 in 5,212,878
(0.05 %) on code it did not learn from. It is the safety net for kernels edited by
hand, the port's main speed lever; without a card it is the only check of a schedule before a P106 runs it.

## What a Pascal schedule must get right

Pascal does not stall on register dependencies by itself; the control word of each 32-byte bundle tells it how
([sm61_encoding.md](sm61_encoding.md)):

| Rule | Hazard if broken |
|---|---|
| a fixed-latency result (integer and float arithmetic, moves, compares) is read only enough cycles later, counted as the stall cycles in between | the reader gets the old value |
| a variable-latency result (memory, special registers, MUFU, conversions, doubles) sets a write barrier, and its readers wait on that barrier | the reader gets the old value |
| an instruction that reads its sources after it issues (memory addresses and store data) sets a read barrier, and overwriting those sources waits on it | the instruction reads the new value |
| a variable-latency result is not overwritten before it lands | the late write clobbers the new value |

## What the compiler's code taught (and the checker now models)

Each of these was found by checking held-out code, seeing false alarms, and reading the code that raised them:

1. **Readers differ.** A memory or SFU instruction reads its operands a few cycles after it issues, and a store reads
   its data later than its address. So a latency belongs to a (producer, reader) pair: FFMA's result feeds another
   FFMA after 6 cycles but a store's data after 2. Readers are classed by opcode, and a store's data registers
   (`STG:data`) apart from its address registers.
2. **Producers differ by form.** `MOV` from a constant bank and `MOV` between registers have different latencies, so a
   producer is keyed three ways, most specific first: its form (opcode, modifiers, operand shapes), its opcode with
   modifiers, its base opcode. A pair seen too rarely (under 5 times) falls back to the producer's smallest
   well-sampled latency minus how much sooner the reader class reads (its "lateness").
3. **Barriers count.** Several loads may set the same write barrier and one wait retires them all;
   `DEPBAR.LE SBn, k` retires all but the newest k.
4. **Operations of one kind complete in order.** A load set without a barrier is covered by the barrier of the next
   load of the same kind; and a later operation of the same in-order memory queue (shared: `LDS`, `STS`, `ATOMS`;
   global: `LDG`, `STG`, `ATOM`, `RED`, `LD`, `ST`; local: `LDL`, `STL`) cannot overtake an earlier one, so it may
   overwrite registers that one still reads or is about to write.
5. **Some variable-latency results are timed, not fenced.** ptxas sometimes leaves a barrier off a conversion or a
   load and simply waits long enough; those instances get their own latency table (`~` keys).
6. **Predicates exclude.** A producer under `@P0` and a reader under `@!P0` never both run.
7. **A reader that waits on any barrier** may lean on that wait for time, so fixed-latency distances are learned and
   checked only for readers that wait on nothing.

The analysis is per straight-line block (a branch target or a control-flow instruction ends one); nothing is assumed
outstanding at a block's start, which can miss a hazard that crosses a branch but never invents one there.

8. **A pair may lower a latency, not raise it.** A (producer, reader) pair learned from a few far-apart samples
   overstates what the reader needs; such pairs raised most of the false alarms on held-out code. So the latency a
   check uses is the producer's general latency (minus the reader's lateness), lowered to the pair's own minimum where
   that is smaller (`--pair-mode min`, the default).

## Results

Learned from the even-numbered cubins, checked on them (in-sample) and on the odd-numbered ones (held-out, the
stand-in for new code); then learned from all 206 cubins (the committed rules) and checked on all of them. A finding
on compiler-scheduled code is a false alarm.

| Rules | Code | Instructions | Findings | Rate |
|---|---|---|---|---|
| even cubins | even cubins (in-sample) | 4,726,974 | 331 | 0.007 % |
| even cubins | odd cubins (held-out) | 5,212,878 | 2,640 | 0.05 % |
| all cubins (committed) | all cubins | 9,939,852 | 910 | 0.009 % |

The 910: 485 reads before a write-barrier wait, 332 overwrites before a write-barrier wait, 81 variable-latency
results read without a barrier, 7 reads before a fixed latency, 5 overwrites before a read-barrier wait. The first
three are places where ptxas keeps a result safe by a means the checker does not model yet (a barrier set in another
block, a predicate pattern wider than one predicate register, an order that holds for a reason other than the
in-order queues); the held-out excess (1,956 of its 2,640 are fixed-latency reads) is ptxas placing readers closer
than anything seen in the other half of the code.

**Negative controls** (rules learned from the even cubins, schedules from the odd ones, each changed in one place
that the checker passed unchanged; `sched.py mutate`):

| Break | Caught |
|---|---|
| one stall cycle taken off before a fixed-latency reader that sat exactly at its learned distance | 3,000 of 3,000 |
| a reader of a barrier-guarded result loses its wait on that barrier | 3,000 of 3,000 |
| an overwrite of a source still under a read barrier loses its wait on it | 3,000 of 3,000 |

**How the numbers moved** (held-out findings with even-cubin rules; each step a fix for the false alarms read at the
step before):

| Step | In-sample | Held-out |
|---|---|---|
| pair latencies from each result's first reader only | 698 | 4,628 |
| from every reader until the register is rewritten | 372 | 10,731 |
| as above, pairs need 200 samples to count | 702 | 8,422 |
| from every reader, a pair may only lower the producer's latency (committed) | 331 | 2,640 |

## How to use it

```sh
# in the p106 build image; listings are nvdisasm -hex -c outputs, one *.txt per cubin
python3 -I p106/tools/sm61/sched.py learn listings rules.json                 # or use the committed rules
python3 -I p106/tools/sm61/sched.py check p106/tools/sm61/model/sched_rules.json.gz listings_of_my_kernel
python3 -I p106/tools/sm61/sched.py mutate rules.json listings out.json       # the negative controls
```

The committed rules (`p106/tools/sm61/model/sched_rules.json.gz`) are learned from all 206 cubins. Measured
latencies from a P106 (QUEUES row LA23) will replace learned ones where they differ: a learned minimum is what ptxas
did, not necessarily what the hardware needs.

## Dual issue (2026-12-03, `p106/tools/sm61/dual.py`)

**Result:** the dual-issue rules learned from Miner Llama v5's code pass all of it (9,939,852 instructions, 0
findings); learned on half the modules they raise 46 false alarms in the other half's 5,212,878 instructions, and catch
12,000 of 12,000 broken pairs of four kinds.

**What ptxas does.** A stall count of 0 with the yield bit set marks a pair that issues in one cycle; nvdisasm draws
braces around exactly those (142,511 of 142,511 in the first 60 modules). In all 1,139,356 pairs of Miner Llama's code:
the first is an arithmetic or logic operation (46 opcodes: FFMA, IADD, IDP, XMAD, LOP3, ISETP, MOV, HMUL2 ...), the
second a memory, shuffle, conversion, special-function, barrier or control operation (24 units: shared, global and
local memory, LDC, SHFL, MUFU, POPC, FLO, F2F, F2I, I2F, I2I, S2R, B2R, BAR, MEMBAR, DEPBAR, BRA, BRK, PBK, SSY, SYNC,
RET, EXIT); a pair starts in any of a bundle's three slots, so it can span two bundles; the second never reads what the
first writes and is never itself stall 0; stall 0 without the yield bit occurs only on NOPs. F2F and I2F appear on both
sides.

**The check** (`dual.py check <rules> <listings>`) flags: stall 0 without the mark (not a NOP); a pair with nothing
after it; three in one issue; a pair whose first opcode or second unit ptxas never put in a pair; a second that reads
the first's result. Pairs are allowed as any learned first with any learned second: requiring the exact pairs seen
raised 6,197 held-out false alarms (a pair like ISET + POPC that the other half never showed), while the hardware's
rule, as far as this code shows it, is one operation for the arithmetic pipes beside one for the others.

| Test (`p106/tests/check_dual.sh`, in `check_all.sh`) | Result |
|---|---|
| learned on the even modules, checked on the odd (held out) | 46 false alarms in 5,212,878 instructions (all an HMUL2 first, which the even half never paired) |
| control: the second of a pair made stall 0 too | caught 3,000 of 3,000 |
| control: a pair's yield bit cleared | caught 3,000 of 3,000 |
| control: the second rewritten to read the first's result | caught 3,000 of 3,000 |
| control: two arithmetic operations made a pair | caught 3,000 of 3,000 |
| the committed rules (`model/dual_rules.json`, from all modules) on all the code | 0 findings |

Register-bank conflicts and the throughput of each pipe are not checked; they cost time, not correctness, and LA23's
rig run and LA51's profiles are where they show.
