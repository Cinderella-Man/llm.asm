#!/usr/bin/env python3
"""Scheduling hazards in Pascal (sm_61) machine code: learn the rules from compiler output, then check code.

Pascal leaves dependency safety to the schedule in each bundle's control words (sass61.CTRL_FIELDS):
  - a fixed-latency result may be read only enough cycles later (the stall counts in between);
  - a variable-latency result (memory, special registers, conversions ...) is signalled by a write barrier, and a
    reader must wait on it;
  - an instruction that keeps reading its sources after it issues (stores, memory addresses) sets a read barrier, and
    overwriting those sources must wait on it;
  - barriers count: several producers may set one, a wait retires them all, DEPBAR.LE retires all but the newest n.

  sched.py learn  <listings dir> <rules.json> [--split even|odd|all]
  sched.py check  <rules.json[.gz]> <listings dir> [--split even|odd|all] [--json] [--min-pair N] [--pair-mode M]
  sched.py mutate <rules.json[.gz]> <listings dir> <out.json>     negative controls

The committed rules, learned from all of Miner Llama v5's sm_61 code, are model/sched_rules.json.gz
(p106/docs/sm61_hazards.md).

Listings are `nvdisasm -hex -c` outputs (one file per cubin, *.txt). The analysis is per basic block (a branch target
or a control-flow instruction ends a block); at block edges nothing is assumed outstanding, which can miss a hazard
that crosses a branch but never flags a correct one for that reason.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass61  # noqa: E402

NO_DEST = {"ST", "STG", "STS", "STL", "RED", "BRA", "BRX", "JMX", "JMP", "SSY", "SYNC", "PBK", "BRK", "PCNT", "CONT",
           "PRET", "RET", "CAL", "JCAL", "EXIT", "BAR", "MEMBAR", "DEPBAR", "NOP", "BPT", "KIL", "CCTL", "CCTLL",
           "SETCRSPTR", "SETLMEMBASE", "R2B", "VOTE.ANY"}
BLOCK_END = {"BRA", "BRX", "JMX", "JMP", "SYNC", "BRK", "CONT", "RET", "EXIT", "PRET", "CAL", "JCAL", "SSY", "PBK",
             "PCNT", "KIL", "BPT"}
REG = re.compile(r"(?<![\w.])R(\d+|Z)\b")
PRED = re.compile(r"(?<![\w.])P([0-6])\b")


def width(opcode):
    mods = opcode.split(".")
    if "128" in mods:
        return 4
    if "64" in mods or opcode.startswith(("DADD", "DMUL", "DFMA", "DMNMX", "DSET")) or ".F64" in opcode:
        return 2
    return 1


def regs_of(op, n):
    out = []
    for m in REG.finditer(op):
        if m[1] == "Z":
            continue
        r = int(m[1])
        out += [f"R{r + k}" for k in range(n)]
    return out


def defs_uses(text):
    """Instruction text -> (defs, uses) as sets of 'R12', 'P3', 'CC'. An approximation good enough for scheduling."""
    guard, opcode, ops = sass61.parse_instruction(text)
    base = opcode.split(".")[0]
    defs, uses = set(), set()
    if guard and guard[-1] != "T":
        uses.add(f"P{guard[-1]}")
    w = width(opcode)
    if base in ("ISETP", "FSETP", "PSETP", "DSETP", "HSETP2", "LEPC"):
        for op in ops[:2]:
            defs |= {f"P{p}" for p in PRED.findall(op)}
        rest = ops[2:]
    elif base in NO_DEST or opcode in NO_DEST or not ops:
        rest = ops
    else:
        first = ops[0]
        if first.startswith("P") and base in ("R2P", "PSET", "SHFL", "VOTE"):
            defs |= {f"P{p}" for p in PRED.findall(first)}
            rest = ops[1:]
            if base == "SHFL" and rest and REG.match(rest[0].lstrip("-|~!")):
                defs |= set(regs_of(rest[0], 1))
                rest = rest[1:]
        else:
            defs |= set(regs_of(first, w if base.startswith(("LD", "ATOM", "TEX", "DADD", "DMUL", "DFMA", "F2F", "I2F", "F2I"))
                                or ".64" in opcode or ".128" in opcode else 1))
            if ".CC" in first:
                defs.add("CC")
            rest = ops[1:]
    store_w = w if base in ("ST", "STG", "STS", "STL", "RED", "ATOM", "ATOMS") else 1
    for op in rest:
        if op.startswith("["):
            inner = op
            n = 2 if (".E" in opcode.split(".") or ".E." in opcode or opcode.endswith(".E")) and base in (
                "LDG", "STG", "LD", "ST", "RED", "ATOM") else 1
            uses |= set(regs_of(inner, n))
        else:
            uses |= set(regs_of(op, store_w if base in ("ST", "STG", "STS", "STL") else 1))
            uses |= {f"P{p}" for p in PRED.findall(op)}
    if ".X" in opcode.split(".") or opcode.startswith("IADD.X") or ".X." in opcode:
        uses.add("CC")
    return defs, uses


STORES = {"ST", "STG", "STS", "STL", "RED", "ATOM", "ATOMS"}


def store_data(text):
    """Registers a store reads as data (outside the address brackets): read later than the address."""
    guard, opcode, ops = sass61.parse_instruction(text)
    if opcode.split(".")[0] not in STORES:
        return set()
    w = width(opcode)
    out = set()
    for op in ops:
        if not op.startswith("[") and REG.search(op):
            out |= set(regs_of(op, w))
    return out


UNITS = {"LDS": "smem", "STS": "smem", "ATOMS": "smem",
         "LDG": "gmem", "STG": "gmem", "ATOM": "gmem", "RED": "gmem", "LD": "gmem", "ST": "gmem",
         "LDL": "lmem", "STL": "lmem"}


def unit(text):
    """Memory operations that one in-order queue serves; any other opcode is its own unit."""
    k = klass(text)
    return UNITS.get(k, k)


def guard_of(text):
    m = re.match(r"^@(!?)P([0-6])\s", text)
    return (m[2], m[1] == "!") if m else None


def producer_keys(text):
    """Most to least specific: the form (opcode, modifiers, operand shapes), the opcode with modifiers, the base."""
    form = sass61.form_of(text)[0]
    op = sass61.parse_instruction(text)[1]
    return ["F:" + form, "O:" + op, "B:" + op.split(".")[0]]


def reader_class(text, reg):
    base = klass(text)
    return base + ":data" if base in STORES and reg in store_data(text) else base


def blocks(func):
    """Yield lists of (addr, text, ctrl) straight-line blocks."""
    ins = [(a, t, c) for a, t, w, c in sass61.instructions(func) if t is not None]
    targets = set(func.get("labels", {}).values())
    cur = []
    for a, t, c in ins:
        if a in targets and cur:
            yield cur
            cur = []
        cur.append((a, t, c))
        op = sass61.parse_instruction(t)[1].split(".")[0]
        if op in BLOCK_END:
            yield cur
            cur = []
    if cur:
        yield cur


def klass(text):
    return sass61.parse_instruction(text)[1].split(".")[0]


def listing_files(d, split):
    fs = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt"))
    if split == "even":
        return fs[0::2]
    if split == "odd":
        return fs[1::2]
    return fs


def full(text):
    return sass61.parse_instruction(text)[1]


def learn(src, dst, split="all"):
    """Rules from compiler-scheduled code.

    An opcode (with its modifiers) that ever sets a write barrier is variable-latency; one that never does is
    fixed-latency, and for each (producer opcode, reader base opcode) pair the smallest stall distance to a reader
    that waits on nothing is its latency (memory and SFU readers take their operands later, so the pair matters).
    """
    with_bar, without_bar = collections.Counter(), collections.Counter()
    pair_min, pair_n = {}, collections.Counter()
    blocks_seen = []
    for path in listing_files(src, split):
        funcs = sass61.parse_listing(open(path).read())
        for f in funcs.values():
            for blk in blocks(f):
                info = [(t, sass61.ctrl_decode(c), *defs_uses(t)) for a, t, c in blk]
                for t, cd, d, u in info:
                    if d:
                        (with_bar if cd["wr"] != 7 else without_bar)[full(t)] += 1
                blocks_seen.append(info)
    variable = {k for k, n in with_bar.items() if n}
    for info in blocks_seen:
        for i, (t, cd, d, u) in enumerate(info):
            if not d or cd["wr"] != 7:
                continue                 # barrier-less instances only: fixed opcodes, and variable ones ptxas times
            tilde = "~" if full(t) in variable else ""
            keys = [tilde + k for k in producer_keys(t)]
            g = guard_of(t)
            dist, live = 0, set(d)
            for j in range(i, len(info)):
                if j > i and live & info[j][3]:        # every reader until the register is written again
                    gj = guard_of(info[j][0])
                    excl = g and gj and g[0] == gj[0] and g[1] != gj[1]
                    if info[j][1]["wait"] == 0 and not info[j][0].startswith("DEPBAR") and not excl:
                        for r in live & info[j][3]:
                            rc = reader_class(info[j][0], r)
                            for key in keys:
                                pair_n[(key, rc)] += 1
                                pair_min[(key, rc)] = min(pair_min.get((key, rc), dist), dist)
                dist += info[j][1]["stall"]
                if j > i:
                    live -= info[j][2]
                    if not live or dist > 200:
                        break
    # Producer latency P (per key): the smallest of its well-sampled pair minimums. Reader lateness L: how much
    # sooner than P a reader class has been seen reading, over well-sampled base-level pairs. A pair seen too rarely
    # needs max(0, P - L) at the most specific producer key that has well-sampled evidence.
    P = {}
    by_key = collections.defaultdict(list)
    for (key, rc), m in pair_min.items():
        if pair_n[(key, rc)] >= 50:
            by_key[key].append(m)
    for key, ms in by_key.items():
        P[key] = min(ms)
    L = collections.defaultdict(int)
    for (key, rc), m in pair_min.items():
        if pair_n[(key, rc)] >= 50 and key.lstrip("~").startswith("B:") and key in P:
            L[rc] = max(L[rc], P[key] - m)
    pairs = {f"{key}|{rc}": m for (key, rc), m in pair_min.items() if pair_n[(key, rc)] >= 5}
    counts = {f"{key}|{rc}": pair_n[(key, rc)] for (key, rc) in pair_min if pair_n[(key, rc)] >= 5}
    rules = {"variable": sorted(variable), "pairs": pairs, "pair_n": counts, "producer": P,
             "reader_lateness": dict(L)}
    json.dump(rules, open(dst, "w"), indent=1, sort_keys=True)
    print(f"learned {len(rules['pairs'])} producer-reader latencies, {len(rules['producer'])} producer keys, "
          f"{len(rules['variable'])} variable-latency opcodes")
    return rules


DEPBAR_RE = re.compile(r"DEPBAR\.LE\s+SB(\d)\s*,\s*(0x[0-9a-f]+|\d+)")


def load_rules(path):
    import gzip
    return json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))


MIN_PAIR = 5    # a (producer, reader) pair needs this many samples to count
PAIR_MODE = "min"


def latency(rules, text, rc, tilde=""):
    """Stall cycles a reader of class rc needs after the instruction `text` (None: no evidence)."""
    keys = [tilde + k for k in producer_keys(text)]
    general = None
    for k in keys:
        if k in rules["producer"]:
            general = max(0, rules["producer"][k] - rules["reader_lateness"].get(rc, 0))
            break
    for k in keys:
        m = rules["pairs"].get(f"{k}|{rc}")
        if m is not None and rules.get("pair_n", {}).get(f"{k}|{rc}", MIN_PAIR) >= MIN_PAIR:
            # PAIR_MODE "min": a pair seen only at long distances says little, so it may lower the producer's general
            # latency but not raise it; "override": the pair's own minimum stands
            return m if PAIR_MODE == "override" or general is None else min(m, general)
    return general


def check_block(blk, rules, findings, where):
    """Check one straight-line block; append findings (kind, where, addr, text, detail).

    Barriers count: every instruction that sets write barrier b adds an entry, a wait on b retires them all, and
    DEPBAR.LE SBb, n retires all but the newest n. A variable-latency result set without a barrier is covered either
    by the next barrier set by the same opcode (operations of one kind complete in order) or by enough stall cycles
    (ptxas times some of them). A producer and a reader under opposite senses of one predicate never both run.
    """
    variable = set(rules["variable"])
    info = [(a, t, sass61.ctrl_decode(c), *defs_uses(t)) for a, t, c in blk]
    pending_w = collections.defaultdict(list)   # barrier -> [[producer index, registers, issue cycle or None]]
    pending_r = collections.defaultdict(list)   # barrier -> [[producer index, registers not to overwrite yet]]
    waiting = collections.defaultdict(list)     # base opcode -> [[producer index, registers, issue cycle]]
    ready_at = {}                               # register -> (issue cycle, producer index)
    cycle = 0

    def exclusive(pi, t):
        g, gj = guard_of(info[pi][1]), guard_of(t)
        return bool(g and gj and g[0] == gj[0] and g[1] != gj[1])

    def timed(pi, t, r, since):
        lat = latency(rules, info[pi][1], reader_class(t, r), "~")
        return lat is not None and cycle - since >= lat

    for i, (a, t, cd, d, u) in enumerate(info):
        for b in range(6):
            if cd["wait"] >> b & 1:
                pending_w.pop(b, None)
                pending_r.pop(b, None)
        m = DEPBAR_RE.search(t)
        if m:
            b, keep = int(m[1]), int(m[2], 0)
            pending_w[b] = pending_w[b][len(pending_w[b]) - keep:] if keep else []
            pending_r[b] = pending_r[b][len(pending_r[b]) - keep:] if keep else []
        for b, entries in pending_w.items():
            for pi, regs, since in entries:
                for r in regs & u:
                    if exclusive(pi, t) or (since is not None and timed(pi, t, r, since)):
                        continue
                    findings.append(("read before write barrier wait", where, a, t,
                                     f"{r}: barrier {b} set at 0x{info[pi][0]:x}"))
        for op, entries in waiting.items():
            for pi, regs, since in entries:
                for r in regs & u:
                    if exclusive(pi, t) or timed(pi, t, r, since):
                        continue
                    findings.append(("variable-latency result read without a barrier", where, a, t,
                                     f"{r} from 0x{info[pi][0]:x} ({op})"))
        for r in u:
            if r in ready_at and cd["wait"] == 0:   # a reader that waits may lean on the wait, as in learning
                c0, pi = ready_at[r]
                if exclusive(pi, t):
                    continue
                lat = latency(rules, info[pi][1], reader_class(t, r))
                if lat is not None and cycle < c0 + lat:
                    findings.append(("read before fixed latency", where, a, t,
                                     f"{r} from 0x{info[pi][0]:x} ({full(info[pi][1])}) ready {c0 + lat - cycle} cycles later"))
        for b, entries in pending_w.items():
            for e in entries:
                hit = e[1] & d
                if hit and not exclusive(e[0], t) and unit(info[e[0]][1]) != unit(t) \
                        and not (e[2] is not None and all(timed(e[0], t, r, e[2]) for r in hit)):
                    findings.append(("write before write barrier wait", where, a, t,
                                     f"barrier {b} set at 0x{info[e[0]][0]:x}"))
                e[1] = e[1] - d
        for b, entries in pending_r.items():
            for pi, regs in entries:
                # a later operation of the same in-order memory queue cannot overtake the read
                if regs & d and not exclusive(pi, t) and unit(info[pi][1]) != unit(t):
                    findings.append(("write before read barrier wait", where, a, t,
                                     f"barrier {b} set at 0x{info[pi][0]:x}"))
        for r in d:
            ready_at.pop(r, None)
        for entries in waiting.values():
            for e in entries:
                e[1] = e[1] - d
        ck = klass(t)
        if cd["wr"] != 7:
            pending_w[cd["wr"]].extend(waiting.pop(ck, []))
            pending_w[cd["wr"]].append([i, set(d), None])
        elif d and full(t) in variable:
            waiting[ck].append([i, set(d), cycle])
        elif d:
            for r in d:
                ready_at[r] = (cycle, i)
        if cd["rd"] != 7:
            pending_r[cd["rd"]].append([i, {r for r in u if r.startswith("R")}])
        cycle += cd["stall"]


def check(rules_path, src, split="all", as_json=False, files=None):
    rules = load_rules(rules_path)
    findings, n_ins, n_blocks = [], 0, 0
    for path in files or listing_files(src, split):
        funcs = sass61.parse_listing(open(path).read())
        for name, f in funcs.items():
            for blk in blocks(f):
                n_blocks += 1
                n_ins += len(blk)
                check_block(blk, rules, findings, f"{os.path.basename(path)}:{name[:60]}")
    kinds = collections.Counter(x[0] for x in findings)
    if as_json:
        print(json.dumps([dict(kind=k, where=w, addr=a, text=t, detail=d) for k, w, a, t, d in findings][:2000]))
    else:
        print(f"checked {n_ins} instructions in {n_blocks} blocks: {len(findings)} findings")
        for k, n in kinds.most_common():
            print(f"  {n:8d}  {k}")
        for k, w, a, t, d in findings[:12]:
            print(f"  {k}: {w} 0x{a:x}: {t}  ({d})")
    return findings


def mutate(rules_path, src, out, split="odd", per_kind=3000):
    """Negative controls: break correct schedules three ways and count how often check_block notices.

    stall: a fixed-latency result's first reader (waiting on nothing) sits exactly at the learned distance; one cycle
           is taken off a stall in between.
    wait:  a reader of a barrier-guarded result loses the wait on that barrier.
    war:   an instruction that overwrites a source still under a read barrier loses the wait on it.
    Only blocks the checker passes unchanged are used.
    """
    rules = load_rules(rules_path)
    variable = set(rules["variable"])
    tried, caught = collections.Counter(), collections.Counter()

    def run(blk):
        f = []
        check_block(blk, rules, f, "m")
        return f

    def with_ctrl(blk, j, **chg):
        b2 = [list(x) for x in blk]
        c = sass61.ctrl_decode(b2[j][2])
        for k, v in chg.items():
            c[k] = v(c[k])
        b2[j][2] = sass61.ctrl_encode(c)
        return b2

    for path in listing_files(src, split):
        if min(tried[k] for k in ("stall", "wait", "war")) >= per_kind:
            break
        funcs = sass61.parse_listing(open(path).read())
        for f in funcs.values():
            for blk in blocks(f):
                if run(blk):
                    continue
                info = [(a, t, sass61.ctrl_decode(c), *defs_uses(t)) for a, t, c in blk]
                for i, (a, t, cd, d, u) in enumerate(info):
                    k = full(t)
                    if tried["stall"] < per_kind and cd["wr"] == 7 and d and k not in variable:
                        dist = 0
                        for j in range(i, len(info)):
                            if j > i and d & info[j][4]:
                                lat = min((x for x in (latency(rules, t, reader_class(info[j][1], r))
                                                       for r in d & info[j][4]) if x is not None), default=None)
                                if lat is not None and dist == lat and lat > 0 and info[j][2]["wait"] == 0:
                                    m = next(x for x in range(j - 1, i - 1, -1) if info[x][2]["stall"] > 0)
                                    tried["stall"] += 1
                                    caught["stall"] += any(x[0] == "read before fixed latency"
                                                           for x in run(with_ctrl(blk, m, stall=lambda v: v - 1)))
                                break
                            dist += info[j][2]["stall"]
                            if j > i and info[j][3] & d:
                                break
                    if tried["wait"] < per_kind and cd["wr"] != 7 and d:
                        b = cd["wr"]
                        for j in range(i + 1, len(info)):
                            if info[j][2]["wait"] >> b & 1:
                                if d & info[j][4]:
                                    tried["wait"] += 1
                                    caught["wait"] += any(x[0] == "read before write barrier wait"
                                                          for x in run(with_ctrl(blk, j, wait=lambda v: v & ~(1 << b))))
                                break
                    if tried["war"] < per_kind and cd["rd"] != 7:
                        b, src_regs = cd["rd"], {r for r in u if r.startswith("R")}
                        for j in range(i + 1, len(info)):
                            if info[j][2]["wait"] >> b & 1:
                                if src_regs & info[j][3] and unit(info[j][1]) != unit(t):
                                    tried["war"] += 1
                                    caught["war"] += any(x[0] == "write before read barrier wait"
                                                         for x in run(with_ctrl(blk, j, wait=lambda v: v & ~(1 << b))))
                                break
    res = {k: {"tried": tried[k], "caught": caught[k]} for k in ("stall", "wait", "war")}
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(f"negative control {k}: caught {v['caught']} of {v['tried']}")
    return res


def main():
    a = sys.argv[1:]
    split = "all"
    if "--split" in a:
        split = a[a.index("--split") + 1]
    global MIN_PAIR, PAIR_MODE
    if "--min-pair" in a:
        MIN_PAIR = int(a[a.index("--min-pair") + 1])
    if "--pair-mode" in a:
        PAIR_MODE = a[a.index("--pair-mode") + 1]
    if a[0] == "learn":
        learn(a[1], a[2], split)
    elif a[0] == "check":
        f = check(a[1], a[2], split, "--json" in a)
        sys.exit(1 if f else 0)
    elif a[0] == "mutate":
        mutate(a[1], a[2], a[3])


if __name__ == "__main__":
    main()
