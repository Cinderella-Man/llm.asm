#!/usr/bin/env python3
"""Timing kernels for the P106's instructions (QUEUES LA23), written with the sm_61 macros.

  gen_timing.py <out.asm>              the fixed-latency kernels (sm61_timing.asm runs them)
  gen_timing.py --variable <out.asm>   the variable-latency kernels (sm61_vtiming.asm runs them)
  gen_timing.py --throughput <out.asm> the throughput kernels (sm61_throughput.asm runs them)

Pascal does not interlock fixed-latency results: the stall count in each instruction's control word is all that keeps
a dependent instruction from reading the old value. So a chain of dependent instructions issued with stall s gives the
right result only when s is at least the instruction's latency, and the smallest s that does is the latency, measured
on the card itself. Per instruction and per stall 1..15, one kernel: one thread loads its operands, reads the clock,
runs a chain, reads the clock again and stores R0 and both clock values at its output (constant bank 0's first
parameter). Counting instructions (IADD, FFMA, XMAD, IDP.4A, ISCADD, FADD) run 48 dependent steps that each add 1 when
they read the new R0; the others (MOV, PRMT, SEL, IMNMX, LOP.OR, BFE, SHL) run 24 value-carrying steps, each followed
by IADD R0 = R2 + 1, the step having written R2 from R0: the count is right only when the step's stall covered its
latency. The image: the
kernels at 256-byte steps, the instruction names, then a table of (offset, instruction, stall, expected R0).

Variable-latency instructions (MUFU, conversions, POPC, FLO, SHFL, loads, the barrier) have no fixed latency to find:
the card's scoreboard holds a reader until the result is written. Each is timed as a chain of dependent steps, every
step waiting on the scoreboard the step before set (write barrier 0, wait mask 1), at 16 and at 32 steps; the clock
difference between the two, divided by 16, is the time a dependent step takes (load-to-use for loads), with the clock
reads' own cost and the first step's cold miss cancelled. Loads chase a pointer that points to itself (in shared
memory, in VRAM and in host memory, the last two through both L2 (.E) and L1 (.E.CI)), so every load reads the
address it was given and none can fault. Kernels at 2,048-byte steps; table: (offset, instruction, steps, 0).
"""
import sys

CHAIN = 48
F49 = 0x42440000                                # 1.0f + 48 = 49.0f
# counting chains: each step adds 1 to R0 when it reads the new R0 (name, setup R0/R1/R2, step, expected)
CHAINS = [
    ("IADD", (0, 1, 0), "IADD__RRR 7, 0, 0, 0, 1", CHAIN),
    ("FFMA", (0x3F800000, 0x3F800000, 0x3F800000), "FFMA__RRRR 7, 0, 0, 0, 1, 2", F49),
    ("XMAD", (0, 1, 1), "XMAD__RRRR 7, 0, 0, 0, 1, 2", CHAIN),
    ("IDP.4A", (0, 1, 1), "IDP_4A_S8_S8__RRRR 7, 0, 0, 1, 2, 0", CHAIN),        # R0 = R1 . R2 + R0 = R0 + 1
    ("ISCADD", (0, 1, 0), "ISCADD__RRRI 7, 0, 0, 0, 1, 0", CHAIN),              # R0 = (R0 << 0) + R1
    ("FADD.FTZ", (0x3F800000, 0x3F800000, 0), "FADD_FTZ__RRR 7, 0, 0, 0, 1", F49),   # plain FADD was learned only predicated
]
# value-carrying steps paired with IADD: each step writes R2 from R0 (MOV, PRMT, SEL, IMNMX, LOP.OR, LOP3, BFE, SHL, all
# giving R0's value), and the IADD after it, issued s cycles later, computes R0 = R2 + 1. When s covers the step's
# latency the IADD reads the new R2 and the count reaches 24; when it does not, it reads the R2 of the iteration before
# and the count stalls. (The first design had each step rewrite R0 itself: an identity leaves R0 unchanged, so a stale
# read could not be told from a fresh one, and every pair said 1 cycle on a P106, 2026-12-03.) The operands stay inside
# what the learned encoder saw in Miner Llama's code (its guards refuse the rest): SHF.R.W was seen only shifting by 16
# under a real predicate, so it waits for a form of its own; LOP3 too: the only form it accepts here reads the
# destination register (b = c = R2), which would change the value
PAIRS = [
    ("MOV", "MOV__RR 7, 0, 2, 0"),
    ("PRMT", "PRMT__RRIR 7, 0, 2, 0, 0x3210, 1"),                               # bytes 3,2,1,0 of R0
    ("SEL", "SEL__RRRP 7, 0, 2, 0, 1, 7"),                                      # PT: the first operand
    ("IMNMX", "IMNMX__RRRP 7, 0, 2, 0, 0, 7"),                                  # min(R0, R0)
    ("LOP.OR", "LOP_OR__RRR 7, 0, 2, 0, 255"),                                  # R0 | RZ
    ("BFE", "BFE__RRI 7, 0, 2, 0, 0x1f00"),                                     # 31 bits from bit 0 (R0 stays small)
    ("SHL", "SHL__RRI 7, 0, 2, 0, 0"),
]
OPS = [(n, i, setup, step, want, None) for i, (n, setup, step, want) in enumerate(CHAINS)] + \
      [(n, len(CHAINS) + i, (0, 1, 0), ident, CHAIN // 2, "IADD__RRR 7, 0, 0, 2, 1") for i, (n, ident) in enumerate(PAIRS)]


def ctrl(*fields):
    return "    S61_CTRL " + ", ".join(f"S61C({st},{y},{wr},{rd},{wt},{ru})" for st, y, wr, rd, wt, ru in fields)


def kernel(name, setup, step, s, pair=None):
    plain = (6, 1, 7, 7, 0, 0)
    lab = "k_" + name.lower().replace(".", "_") + f"_s{s}"
    L = [f"{lab}:", f"%define S61_KBASE {lab}"]
    # out pointer and operands (fixed-latency moves, stall 6 each), then the first clock read
    L += [ctrl(plain, plain, plain),
          "    MOV__RC 7, 0, 8, 0, 0x140", "    MOV__RC 7, 0, 9, 0, 0x144", f"    MOV32I__RI 7, 0, 0, {setup[0]:#x}"]
    L += [ctrl(plain, plain, (15, 1, 7, 7, 0, 0)),
          f"    MOV32I__RI 7, 0, 1, {setup[1]:#x}", f"    MOV32I__RI 7, 0, 2, {setup[2]:#x}",
          "    CS2R__RSR_CLOCKLO 7, 0, 6"]
    # the chain: 16 bundles of 3 dependent steps, each issued s cycles after the one before
    if pair is None:
        seq = [(step, s)] * CHAIN
    else:
        seq = [(step, s), (pair, 15)] * (CHAIN // 2)
    for b in range(0, CHAIN, 3):
        part = seq[b: b + 3]
        L += [ctrl(*[(st, 1, 7, 7, 0, 0) for _, st in part])] + ["    " + m for m, _ in part]
    # the second clock read after the chain has surely finished, then the stores
    L += [ctrl((15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0)),
          "    NOP 7, 0", "    CS2R__RSR_CLOCKLO 7, 0, 7", "    NOP 7, 0"]
    L += [ctrl((2, 1, 7, 0, 0, 0), (2, 1, 7, 1, 0, 0), (2, 1, 7, 2, 0, 0)),
          "    STG_E__MRR 7, 0, 8, 0", "    STG_E__MRpnR 7, 0, 8, 4, 6", "    STG_E__MRpnR 7, 0, 8, 8, 7"]
    L += [ctrl((15, 1, 7, 7, 0x7, 0), (15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0)),
          "    EXIT 7, 0", "    NOP 7, 0", "    NOP 7, 0", "%undef S61_KBASE"]
    return L


# variable-latency chains: (name, R0/R1 setup, step(s) on the result register, result register, setup kind)
VSTEP = 16
VOPS = [
    ("MUFU.RCP", (0x3F800000, 0), ["MUFU_RCP__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.RSQ", (0x3F800000, 0), ["MUFU_RSQ__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.SQRT", (0x3F800000, 0), ["MUFU_SQRT__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.EX2", (0, 0), ["MUFU_EX2__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.LG2", (0x3F800000, 0), ["MUFU_LG2__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.SIN", (0, 0), ["MUFU_SIN__RR 7, 0, 0, 0"], 0, None),
    ("MUFU.COS", (0, 0), ["MUFU_COS__RR 7, 0, 0, 0"], 0, None),
    ("POPC", (1, 0), ["POPC__RR 7, 0, 0, 0"], 0, None),
    ("FLO.U32", (1, 0), ["FLO_U32__RR 7, 0, 0, 0"], 0, None),
    ("I2F+F2I", (1, 0), ["I2F_F32_S32__RR 7, 0, 0, 0", "F2I_S32_F32_TRUNC__RR 7, 0, 0, 0"], 0, None),
    ("SHFL.IDX", (5, 0), ["SHFL_IDX__PRRII 7, 0, 7, 0, 0, 0, 0x1f"], 0, None),
    ("BAR.SYNC", (0, 0), ["BAR_SYNC__I 7, 0, 0"], 0, "bar"),
    ("LDS", (0, 0), ["LDS_U_32__RMR 7, 0, 0, 0"], 0, "shared"),
    ("LDG.E vram", (0, 0), ["LDG_E__RMR 7, 0, 2, 2"], 2, "vram"),
    ("LDG.E.CI vram", (0, 0), ["LDG_E_CI__RMR 7, 0, 2, 2"], 2, "vram"),
    ("LDG.E host", (0, 0), ["LDG_E__RMR 7, 0, 2, 2"], 2, "host"),
    ("LDG.E.CI host", (0, 0), ["LDG_E_CI__RMR 7, 0, 2, 2"], 2, "host"),
]


def vkernel(lab, setup, steps, res, kind, n):
    plain = (6, 1, 7, 7, 0, 0)
    L = [f"{lab}:", f"%define S61_KBASE {lab}"]
    par = {"vram": 0x148, "host": 0x150}.get(kind, 0x148)
    L += [ctrl(plain, plain, plain),
          "    MOV__RC 7, 0, 8, 0, 0x140", "    MOV__RC 7, 0, 9, 0, 0x144", f"    MOV32I__RI 7, 0, 0, {setup[0]:#x}"]
    L += [ctrl(plain, plain, plain),
          f"    MOV__RC 7, 0, 2, 0, {par:#x}", f"    MOV__RC 7, 0, 3, 0, {par + 4:#x}", f"    MOV32I__RI 7, 0, 1, {setup[1]:#x}"]
    # shared memory: word 0 holds 0, so LDS R0, [R0] reads 0 for ever; the store reads R0 late (read barrier 1), and
    # the clock waits for it, so the chain starts after it
    if kind == "shared":
        L += [ctrl((6, 1, 7, 1, 0, 0), (15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0x2, 0)),
              "    STS__MRR 7, 0, 0, 0", "    NOP 7, 0", "    CS2R__RSR_CLOCKLO 7, 0, 6"]
    else:
        L += [ctrl((15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0)),
              "    NOP 7, 0", "    NOP 7, 0", "    CS2R__RSR_CLOCKLO 7, 0, 6"]
    # the chain: every step waits for the step before (barrier 0) and sets barrier 0 itself; the barrier sets none
    step_ctrl = (2, 1, 7, 7, 0, 0) if kind == "bar" else (2, 1, 0, 7, 0x1, 0)
    seq = [m for _ in range(n) for m in steps]
    while len(seq) % 3:
        seq.append(None)
    for b in range(0, len(seq), 3):
        part = seq[b: b + 3]
        L += [ctrl(*[step_ctrl if m else (1, 1, 7, 7, 0, 0) for m in part])] + ["    " + (m or "NOP 7, 0") for m in part]
    # the second clock read waits for the last step
    L += [ctrl((15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0x1, 0), (15, 1, 7, 7, 0, 0)),
          "    NOP 7, 0", "    CS2R__RSR_CLOCKLO 7, 0, 7", "    NOP 7, 0"]
    L += [ctrl((2, 1, 7, 0, 0, 0), (2, 1, 7, 1, 0, 0), (2, 1, 7, 2, 0, 0)),
          f"    STG_E__MRR 7, 0, 8, {res}", "    STG_E__MRpnR 7, 0, 8, 4, 6", "    STG_E__MRpnR 7, 0, 8, 8, 7"]
    L += [ctrl((15, 1, 7, 7, 0x7, 0), (15, 1, 7, 7, 0, 0), (15, 1, 7, 7, 0, 0)),
          "    EXIT 7, 0", "    NOP 7, 0", "    NOP 7, 0", "%undef S61_KBASE"]
    return L


def vmain(out):
    L = ["; sm61 variable-latency timing kernels: GENERATED by p106/tools/sm61/gen_timing.py --variable, do not edit",
         "%include \"sass_sm61_forms.inc\"", "", "section .rodata", "align 2048, db 0",
         "global vtiming_kernels, vtiming_table, vtiming_count, vtiming_ops, vtiming_names", "vtiming_kernels:"]
    table = []
    for oid, (name, setup, steps, res, kind) in enumerate(VOPS):
        for n in (VSTEP, 2 * VSTEP):
            lab = "v_" + name.lower().replace(".", "_").replace("+", "_").replace(" ", "_") + f"_n{n}"
            L += ["align 2048, db 0"] + vkernel(lab, setup, steps, res, kind, n)
            table.append((lab, oid, n))
    L += ["align 2048, db 0", "vtiming_kernels_end:", "align 8, db 0", "vtiming_ops: dq " + str(len(VOPS)), "vtiming_names:"]
    for name, *_ in VOPS:
        L.append(f"    db \"{name}\", 0" + ", 0" * (15 - len(name)))
    L += ["vtiming_count: dq " + str(len(table)), "vtiming_table:"]
    for lab, oid, n in table:
        L.append(f"    dq {lab} - vtiming_kernels")
        L.append(f"    dd {oid}, {n}, 0, 0")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"{len(table)} kernels")


# throughput: many warps, independent chains (8 for fixed latency, issued 1 cycle apart so each chain's next step is 8
# cycles later; 6 for variable latency, each on its own scoreboard), every thread storing its two clock readings
TSTEP = 32
TOPS = [
    ("FFMA", (0x3F800000, 0), "FFMA__RRRR 7, 0, {r}, {r}, 1, 2", False),
    ("FADD.FTZ", (0, 0), "FADD_FTZ__RRR 7, 0, {r}, {r}, 1", False),
    ("IADD", (1, 0), "IADD__RRR 7, 0, {r}, {r}, 1", False),
    ("XMAD", (1, 1), "XMAD__RRRR 7, 0, {r}, {r}, 1, 2", False),
    ("IDP.4A", (1, 1), "IDP_4A_S8_S8__RRRR 7, 0, {r}, 1, 2, {r}", False),
    ("LOP3", (0, 0), "LOP3_LUT__RRRRI 7, 0, {r}, {r}, 2, 2, 0x5e", False),
    ("SHL", (0, 0), "SHL__RRI 7, 0, {r}, {r}, 0", False),
    ("MUFU.RCP", (0x3F800000, 0), "MUFU_RCP__RR 7, 0, {r}, {r}", True),
    ("LDS", (0, 0), "LDS_U_32__RMR 7, 0, {r}, {r}", True),
    ("SHFL.IDX", (0, 0), "SHFL_IDX__PRRII 7, 0, 7, {r}, {r}, 0, 0x1f", True),
]


def tkernel(lab, setup, step, variable):
    plain = (6, 1, 7, 7, 0, 0)
    chains = 6 if variable else 8
    L = [f"{lab}:", f"%define S61_KBASE {lab}"]
    # the thread's output slot: out + (blockIdx.x * 1024 + threadIdx.x) * 16
    L += [ctrl(plain, plain, (1, 1, 0, 7, 0, 0)),
          "    MOV__RC 7, 0, 8, 0, 0x140", "    MOV__RC 7, 0, 9, 0, 0x144", "    S2R__RSR_TID_X 7, 0, 3"]
    L += [ctrl((1, 1, 1, 7, 0, 0), (6, 1, 7, 7, 0x3, 0), plain),
          "    S2R__RSR_CTAID_X 7, 0, 4", "    ISCADD__RRRI 7, 0, 5, 4, 3, 10", "    SHL__RRI 7, 0, 5, 5, 4"]
    L += [ctrl(plain, plain, plain),
          "    IADD__R_CCRR 7, 0, 8, 8, 5", "    IADD_X__RRR 7, 0, 9, 9, 255", f"    MOV32I__RI 7, 0, 1, {setup[0]:#x}"]
    init = [f"    MOV32I__RI 7, 0, 2, {setup[1]:#x}"] + [f"    MOV32I__RI 7, 0, {10 + c}, {setup[0]:#x}" for c in range(chains)]
    if variable and "LDS" in step:
        init = [f"    MOV32I__RI 7, 0, 2, {setup[1]:#x}"] + [f"    MOV32I__RI 7, 0, {10 + c}, 0" for c in range(chains)]
    seq = [(m, plain) for m in init]
    if variable and "LDS" in step:
        seq += [("STS__MRR 7, 0, 10, 10", (6, 1, 7, 0, 0, 0))]      # shared word 0 = 0; the clock waits for it
    seq += [("CS2R__RSR_CLOCKLO 7, 0, 6", (15, 1, 7, 7, 0x1 if variable and "LDS" in step else 0, 0))]
    for k in range(TSTEP):
        for c in range(chains):
            m = "    " + step.format(r=10 + c)
            seq.append((m.strip(), (1, 1, c, 7, 1 << c, 0) if variable else (1, 1, 7, 7, 0, 0)))
    seq += [("CS2R__RSR_CLOCKLO 7, 0, 7", (15, 1, 7, 7, 0x3F if variable else 0, 0)), ("NOP 7, 0", (15, 1, 7, 7, 0, 0))]
    seq += [("STG_E__MRR 7, 0, 8, 6", (2, 1, 7, 0, 0, 0)), ("STG_E__MRpnR 7, 0, 8, 4, 7", (2, 1, 7, 1, 0, 0)),
            ("STG_E__MRpnR 7, 0, 8, 8, 10", (2, 1, 7, 2, 0, 0)), ("EXIT 7, 0", (15, 1, 7, 7, 0x7, 0))]
    while len(seq) % 3:
        seq.append(("NOP 7, 0", (15, 1, 7, 7, 0, 0)))
    for b in range(0, len(seq), 3):
        part = seq[b: b + 3]
        L += [ctrl(*[c for _, c in part])] + ["    " + m.strip() for m, _ in part]
    L.append("%undef S61_KBASE")
    return L


def tmain(out):
    L = ["; sm61 throughput kernels: GENERATED by p106/tools/sm61/gen_timing.py --throughput, do not edit",
         "%include \"sass_sm61_forms.inc\"", "", "section .rodata", "align 4096, db 0",
         "global ttiming_kernels, ttiming_table, ttiming_count, ttiming_names", "ttiming_kernels:"]
    for name, setup, step, variable in TOPS:
        lab = "t_" + name.lower().replace(".", "_")
        L += ["align 4096, db 0"] + tkernel(lab, setup, step, variable)
    L += ["align 4096, db 0", "ttiming_kernels_end:", "align 8, db 0", "ttiming_names:"]
    for name, *_ in TOPS:
        L.append(f"    db \"{name}\", 0" + ", 0" * (15 - len(name)))
    L += ["ttiming_count: dq " + str(len(TOPS)), "ttiming_table:"]
    for name, setup, step, variable in TOPS:
        lab = "t_" + name.lower().replace(".", "_")
        L.append(f"    dq {lab} - ttiming_kernels")
        L.append(f"    dd {6 if variable else 8} * {TSTEP}, 0, 0, 0")     # thread-instructions a thread
    open(out, "w").write("\n".join(L) + "\n")
    print(f"{len(TOPS)} kernels")


def main():
    if sys.argv[1] == "--throughput":
        return tmain(sys.argv[2])
    if sys.argv[1] == "--variable":
        return vmain(sys.argv[2])
    L = ["; sm61 timing kernels: GENERATED by p106/tools/sm61/gen_timing.py, do not edit", "%include \"sass_sm61_forms.inc\"",
         "", "section .rodata", "align 256, db 0", "global timing_kernels, timing_table, timing_count", "timing_kernels:"]
    table = []
    for name, oid, setup, step, want, pair in OPS:
        for s in range(1, 16):
            L += ["align 256, db 0"] + kernel(name, setup, step, s, pair)
            table.append(("k_" + name.lower().replace(".", "_") + f"_s{s}", oid, s, want))
    L += ["timing_kernels_end:", "align 8, db 0", "global timing_ops, timing_names", "timing_ops: dq " + str(len(OPS)),
          "timing_names:"]
    for name, oid, setup, step, want, pair in OPS:
        label = name + ("+IADD" if pair else "")
        L.append(f"    db \"{label}\", 0" + ", 0" * (15 - len(label)))       # 16 bytes a name
    L += ["timing_count: dq " + str(len(table)), "timing_table:"]
    for label, oid, s, want in table:
        L.append(f"    dq {label} - timing_kernels")
        L.append(f"    dd {oid}, {s}, {want:#x}, 0")
    open(sys.argv[1], "w").write("\n".join(L) + "\n")
    print(f"{len(table)} kernels")


if __name__ == "__main__":
    main()
