#!/usr/bin/env python3
"""Timing kernels for the P106's fixed-latency instructions (QUEUES LA23), written with the sm_61 macros.

  gen_timing.py <out.asm>

Pascal does not interlock fixed-latency results: the stall count in each instruction's control word is all that keeps
a dependent instruction from reading the old value. So a chain of dependent instructions issued with stall s gives the
right result only when s is at least the instruction's latency, and the smallest s that does is the latency, measured
on the card itself. Per instruction and per stall 1..15, one kernel: one thread loads its operands, reads the clock,
runs a chain, reads the clock again and stores R0 and both clock values at its output (constant bank 0's first
parameter). Counting instructions (IADD, FFMA, XMAD, IDP.4A, ISCADD, FADD) run 48 dependent steps that each add 1 when
they read the new R0; the others (MOV, PRMT, SEL, IMNMX, LOP, LOP3, BFE, SHL) run 24 identity steps, each followed
15 cycles later by IADD R0 += 1, which counts only when the identity step's stall covered its latency. The image: the
kernels at 256-byte steps, the instruction names, then a table of (offset, instruction, stall, expected R0).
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
# identity steps paired with IADD R0 += 1 (issued 15 cycles after, safe): the count is right (24) only when the IADD
# reads the identity step's new R0, i.e. when its stall s covers the identity instruction's latency. The operands stay
# inside what the learned encoder saw in Miner Llama's code (its guards refuse the rest): SHF.R.W was seen only
# shifting by 16 under a real predicate, so it waits for a form of its own
PAIRS = [
    ("MOV", "MOV__RR 7, 0, 0, 0"),
    ("PRMT", "PRMT__RRIR 7, 0, 0, 0, 0x3210, 1"),                               # bytes 3,2,1,0 of R0
    ("SEL", "SEL__RRRP 7, 0, 0, 0, 1, 7"),                                      # PT: the first operand
    ("IMNMX", "IMNMX__RRRP 7, 0, 0, 0, 0, 7"),                                  # min(R0, R0)
    ("LOP.OR", "LOP_OR__RRR 7, 0, 0, 0, 255"),                                  # R0 | RZ
    ("LOP3", "LOP3_LUT__RRRRI 7, 0, 0, 0, 2, 2, 0x5e"),                         # LUT 0x5E with b = c = 0: the first input
    ("BFE", "BFE__RRI 7, 0, 0, 0, 0x1f00"),                                     # 31 bits from bit 0 (R0 stays small)
    ("SHL", "SHL__RRI 7, 0, 0, 0, 0"),
]
OPS = [(n, i, setup, step, want, None) for i, (n, setup, step, want) in enumerate(CHAINS)] + \
      [(n, len(CHAINS) + i, (0, 1, 0), ident, CHAIN // 2, "IADD__RRR 7, 0, 0, 0, 1") for i, (n, ident) in enumerate(PAIRS)]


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


def main():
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
