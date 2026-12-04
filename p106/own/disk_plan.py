#!/usr/bin/env python3
"""LA91: the plan for qemu_disk_reply (the stand-in that reads the n-gram table as the reply test reads it) and a holder's
state for it (own_load --reply needs one; it carries only the stand-in's own hash), from a disk map with its "ple" line
(p106/tools/table_map.py --ple) and a token file ("context" and "feed" lines, as handover_rows.py --draft writes).

  disk_plan.py <map> <tokens> <qemu_disk_reply> <plan out> <state out> [--random N] [--pause-us N] [--real]

--real: the table is a real one (Flash-Next's): the stand-in counts its reads instead of checking each row's bytes
(own.bin checks them against the rows Linux read and handed over). --pause-us: the stand-in's pause after each token
(the cards' time for a pass), default 5000. --random: rows read at random after the tokens, default 2000.
"""
import struct
import sys


def main():
    args = sys.argv[1:]
    opts = {"--random": 2000, "--pause-us": 5000}
    real = False
    while "--real" in args:
        args.remove("--real")
        real = True
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = int(args[i + 1])
            del args[i:i + 2]
    if len(args) != 5:
        raise SystemExit(__doc__)
    map_path, tok_path, prog_path, plan_out, state_out = args
    ple = None
    for line in open(map_path):
        if line.startswith("ple "):
            ple = line.split()[1:]
    if not ple:
        raise SystemExit(f"{map_path}: no ple line (table_map.py --ple)")
    emb_path, eo, er, en, tab_path, po, pr, pn, ng, per, eos = ple[:11]
    eo, er, en, po, pr, pn, ng, per, eos = map(int, (eo, er, en, po, pr, pn, ng, per, eos))
    nh = (ng - 1) * per
    rest = [int(x) for x in ple[11:]]
    mult, offs, voc = rest[:ng], rest[ng:ng + nh], rest[ng + nh:ng + 2 * nh]
    if len(voc) != nh:
        raise SystemExit("the ple line is short")
    ctx, feed = [], []
    for line in open(tok_path):
        if line.startswith("context"):
            ctx = [int(x) for x in line.split()[1:]]
        elif line.startswith("feed"):
            feed = [int(x) for x in line.split()[1:]]
    if len(ctx) != ng - 1 or not feed:
        raise SystemExit(f"{tok_path}: needs {ng - 1} context tokens and the fed tokens")
    rec = struct.pack("<IIII", ng, per, eos, 0) + struct.pack("<8Q", *(mult + [0] * (8 - ng))) + \
        struct.pack("<64I", *(offs + [0] * (64 - nh))) + struct.pack("<64I", *(voc + [0] * (64 - nh)))
    pause = opts["--pause-us"] | (0x80000000 if real else 0)
    plan = b"LA91PLAN" + struct.pack("<QQQQQIIII", eo, er, po, pr, pn, len(ctx), len(feed), opts["--random"], pause)
    plan += emb_path.encode().ljust(256, b"\0") + tab_path.encode().ljust(256, b"\0") + rec
    plan += struct.pack(f"<{len(ctx) + len(feed)}I", *(ctx + feed))
    open(plan_out, "wb").write(plan)
    h = 0xcbf29ce484222325
    for b in open(prog_path, "rb").read():
        h = ((h ^ b) * 0x100000001b3) & ((1 << 64) - 1)
    hdr = b"LA79HOLD" + struct.pack("<QQQQQQQQQQQQQQ", 1, h, 0x401000, 0x402000, 4096, 4096, 4096, 0, 4096, 0, 4096, 0, 0, 1)
    open(state_out, "wb").write(hdr + bytes(4096 - len(hdr)))
    print(f"disk_plan: {len(feed)} tokens after {len(ctx)} of context, {nh} rows a token, {opts['--random']} at random, "
          f"pause {opts['--pause-us']} us{', a real table (rows counted)' if real else ''}")


if __name__ == "__main__":
    main()
