#!/usr/bin/env python3
"""Launch lists for any pass shape and position (LA85): every pass of a census cut into the port's list form, the
lists of one kind lined up across passes and runs, and each field that moves explained by a rule of the pass's tokens
and position; the templates and rules written for gp10x_lists.asm, and the check of that module's lists against every
recorded pass.

A pass's list (per card) is what layer_list.py makes of a snapshot window, cut by pass instead: each launch of the card
between the other cards' launches (Miner Llama's clock keep-alive left out) with its kernel, grid, block, dynamic shared
memory and parameter block, every pointer in the block a region of the card and an offset in it; the copies, 2-D copies
and fills on the card's buffers between its first and last launch, in their place. The hop's receive (cards 1-8, the
pass's first launch) and send (the last) are kept apart, as the port carries the hop itself. Regions come from the
allocation log: the card's device allocations live at the pass (not its weights, which are region -1), numbered as
census r15's snapshot numbers them (by its address order), so the lists fit the reply test's records; the runs
allocate the same buffers in the same order (checked). A pointer into another card's buffer or host memory (the hop
mailbox) is region 64 + 16·card + index or 256 + the host allocation's index. Passes past R_MAX pool rows are left out
(other lists, docs/list_rules.md "Where the rules stop").

  list_rules.py analyse <work> <kernel_named.tsv> <kernel_structs.tsv> <out dir> [runs: r15w1 r18a r18b r18c r19]
  list_rules.py gen     <work> <kernel_named.tsv> <kernel_structs.tsv> <out dir> --cubins <dir> --tensors <tsv> [runs]
  list_rules.py pads    <nvdisasm listings dir> <masks.tsv>
  list_rules.py queries <expected.tsv> <out>; stops queries <out>; stops check <harness output>
  list_rules.py check   <expected.tsv> <harness output>

<work>: the folder holding the census runs (launches.tsv, allocs.tsv, uploads/index.tsv, prompt_tokens.json; r15w1
also snap/index.tsv for the region numbering; a run without uploads/ is taken as two warm-up passes at 0 and then
passes one after another). gen writes the include, expected.tsv (each pass's list hash), rules.tsv, masks.tsv,
copies.tsv, the modules and kernels the templates need and report.txt. Standard library only.
"""
import bisect
import collections
import hashlib
import json
import os
import re
import struct
import sys

USER_LO, USER_HI = 0x100000000, 0x800000000000
KEEPALIVE = "ggml_cuda_keepalive_kernel"
MAXB = 1 << 30                                   # bigger device allocations are weights (layer_list.py --max-bytes)
FOREIGN, HOST = 64, 256                          # region numbers of other cards' buffers and of host memory
SCALAR = re.compile(r"(const )?(unsigned |signed )?(int|long|float|double|short|char|bool|size_t|uint\d+_t|int\d+_t)"
                    r"( long)*$")


def norm(name):
    name = re.sub(r"_GLOBAL__N__[0-9a-f]{8}_", "_GLOBAL__N__H_", name)
    return re.sub(r"_cu_[0-9a-f]{8}", "_cu_H", re.sub(r"_INTERNAL_[0-9a-f]{8}_", "_INTERNAL_H_", name))


def short(name):
    s = re.sub(r"\d+_GLOBAL__N__H_\d+_[A-Za-z0-9_]*?_cu_H", "", name)
    s = s[2:] if s.startswith("_Z") else s
    nested = s.startswith("N")
    s = s[1:] if nested else s
    parts = []
    while True:
        m = re.match(r"\d+", s)
        if not m:
            break
        n, d = int(m.group(0)), len(m.group(0))
        parts.append(s[d:d + n])
        s = s[d + n:]
        if not nested:
            break
    base = parts[-1] if parts else name
    m = re.search(r"(\d{1,2})(op_)", name)
    if m:
        return f"{base}:{name[m.start(2):m.start(2) + int(m.group(1))]}"
    return base


def parse_fields(cells):
    out = []
    for cell in cells.split("; "):
        m = re.match(r"(?:(\S+) )?(.+)@(\d+):(\d+)$", cell.strip())
        if m:
            out.append((m.group(1) or "?", m.group(2).strip(), int(m.group(3)), int(m.group(4))))
    return out


class Layouts:
    """Each kernel's parameters (kernel_named.tsv) and each argument struct's members (kernel_structs.tsv)."""

    def __init__(self, named, structs):
        self.k, self.cubin = {}, {}
        for line in open(named, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 4:
                self.k.setdefault(norm(f[1]), parse_fields(f[3]))
        self.s = {}
        for line in open(structs, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3:
                self.s.setdefault(f[0].split("::")[-1], parse_fields(f[2]))

    def pointer_words(self, name, nbytes):
        """-> [(offset, typed)]: the 8-byte words of a block that may hold a pointer (layer_list.py's rule)."""
        out = []
        for fn, ty, o, sz in self.k.get(name, []):
            if "*" in ty and sz == 8:
                out.append((o, True))
            elif sz >= 8 and not SCALAR.match(ty):
                out += [(w, False) for w in range((o + 7) // 8 * 8, o + sz - 7, 8)]
        return [(w, t) for w, t in out if w + 8 <= nbytes]

    def slots(self, name, nbytes):
        """-> [(offset, size, label, type)]: the block cut into its scalar members (structs by member, a struct
        without a layout by 4-byte word) and the bytes no member covers (pad, by 4-byte word or less)."""
        key = (name, nbytes)
        memo = self.__dict__.setdefault("_memo", {})
        if key not in memo:
            memo[key] = self._slots(name, nbytes)
        return memo[key]

    def _slots(self, name, nbytes):
        out, cov = [], set()
        for fn, ty, o, sz in self.k.get(name, []):
            mem = self.s.get(ty.split("::")[-1].strip())
            if mem:
                inner = set()
                for mn, mt, mo, ms in mem:
                    out.append((o + mo, ms, f"{fn}.{mn}", mt))
                    inner.update(range(o + mo, o + mo + ms))
                cov.update(inner)
            elif sz > 8 and "*" not in ty:
                for w in range(o, o + sz, 4):
                    out.append((w, min(4, o + sz - w), f"{fn}+{w - o}", "int"))
                    cov.update(range(w, min(w + 4, o + sz)))
            else:
                out.append((o, sz, fn, ty))
                cov.update(range(o, o + sz))
        o = 0
        while o < nbytes:
            if o in cov:
                o += 1
                continue
            e = o
            while e < nbytes and e not in cov and e - o < 4:
                e += 1
            out.append((o, e - o, f"pad@{o}", "pad"))
            o = e
        return sorted(out)


class Run:
    """A census run: its allocations as regions, its launches cut into passes per card, each pass's list."""

    def __init__(self, work, name, lay, numbering=None):
        self.name, self.dir, self.lay = name, os.path.join(work, name), lay
        self.read_allocs()
        self.number_regions(numbering)
        self.read_passes()

    # -- allocations ------------------------------------------------------------------------------------------
    def read_allocs(self):
        self.dev, self.host, self.ops = [], [], []       # dev: [card, addr, size, t0, t1, ordinal]
        live = {}
        nord = collections.Counter()
        for line in open(os.path.join(self.dir, "allocs.tsv"), encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) < 5:
                continue
            t, c, op = int(f[0]), int(f[1]), f[2]
            a = None
            if op in ("cudaMalloc", "cuMemAlloc", "cuMemMap"):
                a = [c, int(f[3], 16), int(f[4]), t, None, nord[c]]
                nord[c] += 1
                self.dev.append(a)
            elif op in ("cudaMallocHost", "cudaHostAlloc"):
                a = ["h", int(f[3], 16), int(f[4]), t, None, len(self.host)]
                self.host.append(a)
            if a is not None:
                # an allocation over a live one ends it: the model loader's pinned staging buffers are freed with no
                # free in the log, and a card's buffer may take their addresses later
                for b in list(live.values()):
                    if b[1] < a[1] + a[2] and a[1] < b[1] + b[2]:
                        b[4] = t
                        del live[b[1]]
                live[a[1]] = a
                continue
            elif op in ("cudaFree", "cudaFreeHost"):
                a = live.pop(int(f[3], 16), None)
                if a is not None:
                    a[4] = t
            elif op.startswith("cudaMemcpy") or op.startswith("cudaMemset"):
                self.ops.append(f)
        self.ops.sort(key=lambda f: int(f[0]))
        self.op_t = [int(f[0]) for f in self.ops]
        self.weights = {}
        for a in self.dev:
            if a[2] > MAXB and (a[0] not in self.weights or a[2] > self.weights[a[0]][2]):
                self.weights[a[0]] = a

    def number_regions(self, numbering):
        """Each card's live device buffers (not weights) at the first pass, and their numbers: by address in this
        run (the snapshot's order) when numbering is None, else numbering's (card -> [ordinal]) mapped by ordinal."""
        t_first = None
        for line in open(os.path.join(self.dir, "launches.tsv"), encoding="utf-8", errors="replace"):
            t_first = int(line.split("\t", 1)[0])
            break
        self.regs = collections.defaultdict(list)        # card -> [alloc], index = the region number
        cand = collections.defaultdict(list)
        for a in self.dev:
            if a[2] > MAXB or (a[4] is not None and a[4] < t_first):
                continue
            cand[a[0]].append(a)
        self.order = {}
        for c, al in cand.items():
            if numbering is None:
                al = sorted(al, key=lambda a: a[1])
            else:
                byord = {a[5]: a for a in al}
                if sorted(byord) != sorted(numbering[c][0]):
                    raise SystemExit(f"{self.name} card {c}: buffers {sorted(byord)}, the numbering's "
                                     f"{sorted(numbering[c][0])}")
                al = [byord[o] for o in numbering[c][0]]
                for a, sz in zip(al, numbering[c][1]):
                    if a[2] != sz:
                        raise SystemExit(f"{self.name} card {c}: buffer ordinal {a[5]} has {a[2]} bytes, not {sz}")
            self.regs[c] = al
            self.order[c] = ([a[5] for a in al], [a[2] for a in al])
        self.rnum = {}
        for c, al in self.regs.items():
            for j, a in enumerate(al):
                self.rnum[id(a)] = j
        self.iv = sorted([(a[1], a[1] + a[2], a) for a in self.dev + self.host], key=lambda x: x[0])
        self.iv_lo = [x[0] for x in self.iv]

    def where(self, v, t, card):
        """-> (region, delta) for an address at time t from card's point of view, or None."""
        j = bisect.bisect_right(self.iv_lo, v) - 1
        while j >= 0 and v < self.iv[j][0] + (1 << 36):
            lo, hi, a = self.iv[j]
            if lo <= v < hi and a[3] <= t and (a[4] is None or t < a[4]):
                if a[0] == "h":
                    return HOST + a[5], v - lo
                if a is self.weights.get(a[0]):
                    return (-1 if a[0] == card else FOREIGN - 1 - a[0]), v - lo
                r = self.rnum.get(id(a))
                if r is None:
                    return None
                return (r if a[0] == card else FOREIGN + 16 * a[0] + r), v - lo
            j -= 1
        return None

    # -- passes -----------------------------------------------------------------------------------------------
    def read_passes(self):
        lay = self.lay
        self.passes = collections.defaultdict(list)     # card -> [Pass list]
        cur, cur_card = [], None
        self.problems = []
        intern = {}
        for line in open(os.path.join(self.dir, "launches.tsv"), encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            c = int(f[1])
            if c != cur_card:
                if cur:
                    self.passes[cur_card].append(cur)
                cur, cur_card = [], c
            cur.append(f)
        if cur:
            self.passes[cur_card].append(cur)
        self.cards = sorted(self.passes)
        npass = {len(self.passes[c]) for c in self.cards}
        if len(npass) != 1:
            raise SystemExit(f"{self.name}: cards with other pass counts: "
                             f"{ {c: len(self.passes[c]) for c in self.cards} }")
        self.npass = npass.pop()
        self.lists = {}                                 # (card, pass) -> (ops tuple, hop_in, hop_out, results)
        self.nlaunch = 0
        for c in self.cards:
            for k, p in enumerate(self.passes[c]):
                p = [f for f in p if KEEPALIVE not in f[3]]
                ops, hin, hout = [], None, None
                for i, f in enumerate(p):
                    t, name = int(f[0]), norm(f[3])
                    raw = bytes.fromhex(f[8]) if len(f) > 8 else b""
                    blob, rel = bytearray(raw), []
                    for w, typed in lay.pointer_words(name, len(raw)):
                        v = struct.unpack_from("<Q", raw, w)[0]
                        if not v or not (typed or (USER_LO <= v < USER_HI and v & 3 == 0)):
                            continue
                        hit = self.where(v, t, c)
                        if hit is None:
                            if typed:
                                self.problems.append(f"{self.name} card {c} pass {k} {short(name)} word {w}: "
                                                     f"{v:#x} in no buffer")
                            continue
                        rel.append((w, hit[0], hit[1]))
                        blob[w:w + 8] = bytes(8)
                    g = tuple(int(x) for x in f[4].split(","))
                    b = tuple(int(x) for x in f[5].split(","))
                    op = ("L", name, g, b, int(f[6]), bytes(blob), tuple(rel))
                    op = intern.setdefault(op, op)
                    if "k_hop_mb_recv" in name and i == 0:
                        hin = op
                        continue
                    if "k_hop_mb_send" in name and i == len(p) - 1:
                        hout = op
                        continue
                    ops.append((t, op))
                self.nlaunch += len(p)
                t_first, t_last = int(p[0][0]), int(p[-1][0])
                lo, hi = bisect.bisect_right(self.op_t, t_first), bisect.bisect_left(self.op_t, t_last)
                for f in self.ops[lo:hi]:
                    t = int(f[0])
                    if int(f[1]) != c and not f[2].startswith("cudaMemcpy"):
                        continue
                    d = self.where(int(f[3], 16), t, c)
                    if d is None or not (0 <= d[0] < FOREIGN or d[0] == -1):
                        continue                         # not one of the card's buffers
                    n = int(f[4])
                    if f[2].startswith("cudaMemcpy") and f[7] == "1":
                        continue                         # an upload: the pass's inputs (below)
                    if f[2].startswith("cudaMemset"):
                        ops.append((t, intern.setdefault(("F", d[0], d[1], n, int(f[7]) & 0xff),
                                                         ("F", d[0], d[1], n, int(f[7]) & 0xff))))
                        continue
                    s = self.where(int(f[6], 16), t, c)
                    if s is None or not (0 <= s[0] < FOREIGN or s[0] == -1):
                        self.problems.append(f"{self.name} card {c} pass {k}: a copy into the card from "
                                             f"{int(f[6], 16):#x}, not the card's")
                        continue
                    if f[2] == "cudaMemcpy2DAsync":
                        dp, sp, w, h = (int(x) for x in f[8:12])
                        op = ("C2", d[0], d[1], s[0], s[1], n, dp, sp, w, h)
                    else:
                        op = ("C", d[0], d[1], s[0], s[1], n)
                    ops.append((t, intern.setdefault(op, op)))
                ops.sort(key=lambda x: x[0])
                # the card's results: its copies to the host after the pass, until its next launch
                res = []
                nxt = self.passes[c][k + 1][0] if k + 1 < len(self.passes[c]) else None
                t_next = int(nxt[0]) if nxt else None
                lo = bisect.bisect_right(self.op_t, t_last)
                for f in self.ops[lo:]:
                    t = int(f[0])
                    if t_next is not None and t >= t_next:
                        break
                    if f[2].startswith("cudaMemcpy") and f[7] == "2":
                        s = self.where(int(f[6], 16), t, c)
                        if s is not None and 0 <= s[0] < FOREIGN:
                            res.append((s[0], s[1], int(f[4])))
                # the pass's inputs: the card's uploads after its previous pass's last launch, up to its last launch
                t_prev = int(self.passes[c][k - 1][-1][0]) if k else -1
                pin = []
                lo, hi = bisect.bisect_right(self.op_t, t_prev), bisect.bisect_left(self.op_t, t_last)
                for f in self.ops[lo:hi]:
                    if f[2] == "cudaMemcpyAsync" and f[7] == "1":
                        d = self.where(int(f[3], 16), int(f[0]), c)
                        if d is not None and 0 <= d[0] < FOREIGN:
                            pin.append((d[0], d[1], int(f[4])))
                self.lists[(c, k)] = (tuple(o for _, o in ops), hin, hout, tuple(res), tuple(pin))
        self.read_info()

    def read_info(self):
        """Per pass: tokens (card 0's first op_repeat's grid z), first position (card 0's positions upload), kind."""
        ups = []
        idx = os.path.join(self.dir, "uploads", "index.tsv")
        for line in (open(idx) if os.path.exists(idx) else ()):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 6 and f[2] == "0":
                ups.append((int(f[1]), int(f[4]), f[5]))
        ups.sort()
        up_t = [u[0] for u in ups]
        self.n_prompt = len(json.load(open(os.path.join(self.dir, "prompt_tokens.json")))["tokens"])
        self.info = []
        prev_end = -1
        for k, p in enumerate(self.passes[0]):
            ntok = next((int(f[4].split(",")[2]) for f in p if "op_repeat" in f[3]), None)
            pos = None
            lo, hi = bisect.bisect_right(up_t, prev_end), bisect.bisect_left(up_t, int(p[0][0]))
            for t, nb, fn in ups[lo:hi]:
                if ntok and nb == 16 * ntok:
                    try:
                        v = struct.unpack(f"<{4 * ntok}i", open(os.path.join(self.dir, "uploads", fn), "rb").read())
                    except (OSError, struct.error):
                        continue
                    rng = list(range(v[0], v[0] + ntok))
                    if list(v[:ntok]) == rng and list(v[ntok:2 * ntok]) == rng \
                            and list(v[2 * ntok:3 * ntok]) == rng and not any(v[3 * ntok:]):
                        pos = v[0]
            self.info.append([ntok, pos, None])
            prev_end = int(p[-1][0])
        if not ups:                                     # no uploads kept (census r15's copy): the server's two
            s = 0                                       # warm-up passes at 0, then the passes one after another
            for k, it in enumerate(self.info):
                it[1] = 0 if k < 2 else s
                s += it[0] if k >= 2 else 0
        first = max(k for k, (n, s, _) in enumerate(self.info) if s == 0)
        for k, it in enumerate(self.info):
            n, s = it[0], it[1]
            if k < first:
                it[2] = "warm"
            elif s + n <= self.n_prompt:
                it[2] = "first" if s == 0 else ("last" if s + n == self.n_prompt else "mid")
            else:
                it[2] = "reply"


def kind_of(n, what):
    """The list kind of a pass: warm-up (2 tokens at 0), the prompt's first 4-token pass, a middle 4-token pass, the
    prompt's last pass of 4, 3 or 2 tokens, any 1-token pass (the reply's, or a 1-token prompt tail)."""
    if what == "warm":
        return "W"
    if n == 1:
        return "D"
    if what == "first":
        return "F"
    if what == "mid":
        return "M"
    if what == "last":
        return f"L{n}"
    return f"?{n}{what}"


def pool_rows(s, n):
    """The pool tables' rows the pass's graph sees: max(64, ceil((floor((s+n)/4)+1)/64)*64) (census.md, LA84)."""
    return max(64, -(-((s + n) // 4 + 1) // 64) * 64)


def cache_view(s, n):
    """The cache view: max(256, ceil((s+n)/256)*256)."""
    return max(256, -(-(s + n) // 256) * 256)


def load_runs(work, lay, names):
    ref = Run(work, names[0], lay)
    runs = [ref]
    for nm in names[1:]:
        runs.append(Run(work, nm, lay, numbering=ref.order))
    return runs


def p2(x):
    v = 1
    while v < x:
        v <<= 1
    return v


# the quantities a rule may use: of the pass's first position s, tokens n and the server's pass number k
BASIS = {
    "R": lambda n, s, k: pool_rows(s, n),
    "V": lambda n, s, k: cache_view(s, n),
    "P2R": lambda n, s, k: p2(pool_rows(s, n)),
    "R256": lambda n, s, k: -(-pool_rows(s, n) // 256),
    "K": lambda n, s, k: k,
}
BASIS_ID = {"R": 1, "V": 2, "P2R": 3, "R256": 4, "K": 5}


def fit(points):
    """points: [(n, s, k, value)] -> (basis, mul, shift, add) with value = (X * mul >> shift) + add for every point,
    or None. The simplest basis first; mul/2^shift a ratio with a power-of-two denominator."""
    from fractions import Fraction
    for bname, fn in BASIS.items():
        xs = [(fn(n, s, k), v) for n, s, k, v in points]
        if len({x for x, _ in xs}) < 2:
            continue
        (x0, v0), (x1, v1) = sorted(set(xs))[0], sorted(set(xs))[-1]
        a = Fraction(v1 - v0, x1 - x0)
        if a.denominator & (a.denominator - 1):
            continue
        b = v0 - a * x0
        if b.denominator != 1:
            continue
        if all(a * x + b == v for x, v in xs):
            return bname, a.numerator, a.denominator.bit_length() - 1, int(b)
    return None


def slot_values(lay, op):
    """-> {slot: value}: every part of a list entry that can move (grid, block, shared memory, each scalar member of
    the parameter block, each pointer's region and delta; a copy's or fill's fields)."""
    out = {}
    if op[0] == "L":
        _, name, g, b, smem, blob, rel = op
        for j, x in enumerate(g):
            out[("grid", j)] = x
        for j, x in enumerate(b):
            out[("block", j)] = x
        out[("smem",)] = smem
        relw = {w for w, _, _ in rel}
        for o, sz, lab, ty in lay.slots(name, len(blob)):
            if o in relw or o + sz > len(blob):
                continue
            out[("p", o, sz, lab, ty)] = int.from_bytes(blob[o:o + sz], "little")
        for w, r, d in rel:
            out[("rel", w)] = (r, d)
        out[("len",)] = len(blob)
    else:
        for j, x in enumerate(op[1:]):
            out[(op[0], j)] = x
    return out


def opkey(op):
    return (op[0], op[1]) if op[0] == "L" else (op[0],)


def group_passes(runs):
    groups = collections.defaultdict(list)          # (card, kind) -> [(run, k, n, s, list)]
    for r in runs:
        for k, (n, s, what) in enumerate(r.info):
            kd = kind_of(n, what)
            for c in r.cards:
                groups[(c, kd)].append((r, k, n, s, r.lists[(c, k)]))
    return groups


def analyse(runs, lay, out):
    os.makedirs(out, exist_ok=True)
    rep = []
    for r in runs:
        rep.append(f"{r.name}: {r.npass} passes, {r.nlaunch} launches, prompt {r.n_prompt}; kinds: "
                   + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
                       kind_of(n, w) for n, s, w in r.info).items())))
        for p in r.problems[:20]:
            rep.append("  problem: " + p)
        if len(r.problems) > 20:
            rep.append(f"  ... {len(r.problems)} problems")
    groups = group_passes(runs)
    for (c, kd), ps in sorted(groups.items()):
        shapes = collections.Counter(tuple(opkey(o) for o in L[0]) for _, _, _, _, L in ps)
        rep.append(f"\n== card {c} kind {kd}: {len(ps)} passes, {len(shapes)} kernel sequences "
                   f"({', '.join(str(len(s)) for s in shapes)} entries)")
        if len(shapes) > 1:
            base = shapes.most_common(1)[0][0]
            for r, k, n, s, L in ps:
                sq = tuple(opkey(o) for o in L[0])
                if sq != base:
                    rep.append(f"   other sequence: {r.name} pass {k} at {s} ({len(sq)} entries)")
            continue
        nops = len(ps[0][4][0])
        for part in ("ops", "hin", "hout", "res"):
            for i in range(nops if part == "ops" else 1):
                vals = collections.defaultdict(list)
                for r, k, n, s, L in ps:
                    op = {"ops": L[0][i] if part == "ops" else None, "hin": L[1], "hout": L[2], "res": None}[part]
                    if part == "res":
                        sv = {("res",): L[3]}
                    elif op is None:
                        continue
                    else:
                        sv = slot_values(lay, op)
                    for key, v in sv.items():
                        vals[key].append((r.name, k, n, s, v))
                name = short(ps[0][4][0][i][1]) if part == "ops" and ps[0][4][0][i][0] == "L" else \
                    (ps[0][4][0][i][0] if part == "ops" else part)
                for key, vs in vals.items():
                    dv = {v for *_, v in vs}
                    if len(dv) == 1:
                        continue
                    if key[0] == "rel":
                        regs = {v[0] for *_, v in vs}
                        pts = [(n, s, k, v[1]) for _, k, n, s, v in vs]
                        f = fit(pts) if len(regs) == 1 else None
                        what = f"regions {sorted(regs)}, {len({v[1] for *_, v in vs})} deltas"
                    else:
                        pts = [(n, s, k, v) for _, k, n, s, v in vs]
                        f = fit(pts) if all(isinstance(v, int) for v in dv) else None
                        what = f"{len(dv)} values"
                    seq = ", ".join(f"{rn}:{k}@{s}={v if key[0] != 'rel' else v[1]}" for rn, k, n, s, v in vs[:12])
                    rep.append(f"  {part} {i} {name} {key}: {what}; rule {f}; {seq}")
    with open(os.path.join(out, "analyse.txt"), "w") as fo:
        fo.write("\n".join(rep) + "\n")
    print("\n".join(rep[:400]))




# ---- the pass state: the quantities the rules use ----------------------------------------------------------------

KINDS = ["W0", "W1", "F", "M", "L4", "L3", "L2", "D"]        # the list kinds, in gp10x_lists.asm's numbering
BASES = ["", "R", "V", "P2R", "R256", "S20", "K", "CPY"]     # rule quantities, by id (0: none)
R_MAX = 512                                                  # the rules' reach (list_rules.md, "Where the rules stop")
FLAG_PROMPT, FLAG_FIRST, FLAG_LAST, FLAG_WARM = 1, 2, 4, 8


def basis_values(n, s, k, copy):
    R, V = pool_rows(s, n), cache_view(s, n)
    return {"R": R, "V": V, "P2R": p2(R), "R256": -(-R // 256), "S20": min(R >> 4, 20), "K": k, "CPY": copy}


def run_states(run):
    """Per pass: (kind, flags, basis values), the input copy by the rule: the server rotates its four input copies on
    each graph it builds, and it builds one for every warm-up and prompt pass and for a reply pass whose list differs
    from the pass before (tokens, pool rows or cache view); a reply pass with the same list reuses the graph."""
    out, copy, prev = [], 2, None
    for k, (n, s, what) in enumerate(run.info):
        kd = kind_of(n, what)
        if kd == "W":
            kd = "W0" if k == 0 else "W1"
        flags = 0 if what == "reply" else FLAG_PROMPT
        flags |= FLAG_FIRST if what == "first" else 0
        flags |= FLAG_LAST if what == "last" else 0
        flags |= FLAG_WARM if what == "warm" else 0
        R, V = pool_rows(s, n), cache_view(s, n)
        if flags & FLAG_PROMPT or prev != (n, R, V):
            copy = (copy + 1) % 4
        prev = (n, R, V)
        out.append((kd, flags, basis_values(n, s, k, copy)))
    return out


def rule_value(rule, st):
    b, mul, sh, add = rule
    return ((st[b] * mul) >> sh) + add


def fit2(points, allowed):
    """points: [(state, value)] -> (basis, mul, shift, add) fitting every point, or None (a constant: None too)."""
    from fractions import Fraction
    for b in allowed:
        xs = sorted({(st[b], v) for st, v in points})
        if len({x for x, _ in xs}) < 2:
            continue
        (x0, v0), (x1, v1) = xs[0], xs[-1]
        a = Fraction(v1 - v0, x1 - x0)
        if a.denominator & (a.denominator - 1):
            continue
        add = v0 - a * x0
        if add.denominator != 1:
            continue
        rule = (b, a.numerator, a.denominator.bit_length() - 1, int(add))
        if all(rule_value(rule, st) == v for st, v in points):
            return rule
    return None


# ---- slots: every movable part of a list item, and how to read and write it -----------------------------------

_SLOTS = {}


def item_slots(lay, op):
    """-> {slot: value} for a list item (launch, copy, 2-D copy, fill) as list_rules cuts it (memoized)."""
    got = _SLOTS.get(op)
    if got is None:
        got = _SLOTS[op] = _item_slots(lay, op)
    return got


def _item_slots(lay, op):
    out = {}
    if op[0] == "L":
        _, name, g, b, smem, blob, rel = op
        for j in range(3):
            out[("grid", j)] = g[j]
            out[("block", j)] = b[j]
        out[("smem",)] = smem
        relw = {w for w, _, _ in rel}
        for o, sz, lab, ty in lay.slots(name, len(blob)):
            if o + sz <= len(blob) and not any(w <= o < w + 8 for w in relw):
                out[("p", o, sz, lab)] = int.from_bytes(blob[o:o + sz], "little")
        for j, (w, r, d) in enumerate(rel):
            out[("rel", j)] = d
    elif op[0] in ("C", "C2"):
        out[("dd",)], out[("sd",)], out[("n",)] = op[2], op[4], op[5]
        if op[0] == "C2":
            out[("dp",)], out[("sp",)], out[("w",)], out[("h",)] = op[6:10]
    elif op[0] == "F":
        out[("dd",)], out[("n",)] = op[2], op[3]
    return out


def item_struct(op):
    """What must not move inside a list kind: the kind of item, the kernel, the pointers' words and regions, the
    copies' regions, the block's length."""
    if op[0] == "L":
        return ("L", op[1], len(op[5]), tuple((w, r) for w, r, _ in op[6]))
    if op[0] in ("C", "C2"):
        return (op[0], op[1], op[3])
    return ("F", op[1], op[4])


def set_slot(op, slot, v):
    """-> the item with one slot set."""
    op = list(op)
    if op[0] == "L":
        if slot[0] in ("grid", "block"):
            i = 2 if slot[0] == "grid" else 3
            t = list(op[i])
            t[slot[1]] = v
            op[i] = tuple(t)
        elif slot[0] == "smem":
            op[4] = v
        elif slot[0] == "p":
            o, sz = slot[1], slot[2]
            blob = bytearray(op[5])
            blob[o:o + sz] = (v & ((1 << (8 * sz)) - 1)).to_bytes(sz, "little")
            op[5] = bytes(blob)
        elif slot[0] == "rel":
            rel = list(op[6])
            w, r, _ = rel[slot[1]]
            rel[slot[1]] = (w, r, v)
            op[6] = tuple(rel)
    else:
        i = {("C", "dd"): 2, ("C", "sd"): 4, ("C", "n"): 5, ("C2", "dd"): 2, ("C2", "sd"): 4, ("C2", "n"): 5,
             ("C2", "dp"): 6, ("C2", "sp"): 7, ("C2", "w"): 8, ("C2", "h"): 9, ("F", "dd"): 2, ("F", "n"): 3}[
            (op[0], slot[0])]
        op[i] = v
    return tuple(op)


def allowed_for(slot, op):
    if slot[0] in ("rel", "dd", "sd"):
        return ["CPY", "R", "V"]
    if slot[0] == "p" and slot[3].endswith("seq0"):
        return ["K"]
    return ["R", "V", "P2R", "R256", "S20"]


# ---- the generator ---------------------------------------------------------------------------------------------

class Kind:
    """One card's list kind: the template (a recorded pass, its masked padding zeroed), the rules of its moving slots
    ({(part, index, slot): rule}; part 'op', 'hin', 'hout', 'pin'), the passes it covers."""

    def __init__(self, card, name):
        self.card, self.name, self.passes, self.rules, self.notes = card, name, [], {}, []


def masked_blob(masks, name, blob):
    m = masks.get(name)
    if not m:
        return blob
    b = bytearray(blob)
    for o, sz in m:
        b[o:o + sz] = bytes(sz)
    return bytes(b)


def mask_op(masks, op):
    if op is None or op[0] != "L" or op[1] not in masks:
        return op
    return op[:5] + (masked_blob(masks, op[1], op[5]),) + op[6:]


def find_masks(runs, lay):
    """The padding bytes that differ between passes of one list (stack bytes no member covers): kernel -> {(o, sz)}.
    They are compared as zeros; list_rules.py pads proves each unread by the kernel's machine code."""
    masks = collections.defaultdict(set)
    first = {}
    for r in runs:
        for (c, k), L in r.lists.items():
            items = list(L[0]) + [x for x in (L[1], L[2]) if x is not None]
            for op in items:
                if op[0] != "L":
                    continue
                key = (op[1], len(op[5]))
                f = first.setdefault(key, op[5])
                if f == op[5]:
                    continue
                for o, sz, lab, ty in lay.slots(op[1], len(op[5])):
                    if ty == "pad" and f[o:o + sz] != op[5][o:o + sz]:
                        masks[op[1]].add((o, sz))
    return {k: sorted(v) for k, v in masks.items()}


def gen_kinds(runs, lay, masks, report):
    """Every card's kinds with their rules, fitted over all passes of a kind (M, D: many positions) or carried over
    from M and D (kinds recorded at one position: W0, W1, F, L4, L3, L2)."""
    kinds = {}
    for r in runs:
        for k, (kd, flags, st) in enumerate(run_states(r)):
            if st["R"] > R_MAX:
                continue                                 # past the rules' reach: other lists (list_rules.md)
            for c in r.cards:
                kn = kinds.setdefault((c, kd), Kind(c, kd))
                ops, hin, hout, res, pin = r.lists[(c, k)]
                ops = tuple(mask_op(masks, o) for o in ops)
                kn.passes.append((r.name, k, flags, st, (ops, mask_op(masks, hin), mask_op(masks, hout), res, pin)))
    cards = sorted({c for c, _ in kinds})
    for (c, kd), kn in sorted(kinds.items()):
        ref = kn.passes[0][4]
        sig = lambda L: (tuple(item_struct(o) for o in L[0]),
                         item_struct(L[1]) if L[1] else None, item_struct(L[2]) if L[2] else None,
                         L[3], tuple((a, b) for a, _, b in L[4]))
        bad = [(rn, k) for rn, k, _, _, L in kn.passes if sig(L) != sig(ref)]
        if bad:
            report.append(f"card {c} kind {kd}: {len(bad)} passes with another list structure, e.g. {bad[:4]}")
            kn.bad = True
            continue
        kn.bad = False
        kn.template = ref
        kn.tstate = kn.passes[0][3]

    def parts(L):
        yield ("hin", 0), L[1]
        for i, o in enumerate(L[0]):
            yield ("op", i), o
        yield ("hout", 0), L[2]

    # the copy tensors: per card, every (region, base, stride) a fitted CPY rule names
    tensors = collections.defaultdict(set)
    for (c, kd), kn in sorted(kinds.items()):
        if kn.bad or len({p[3]["CPY"] for p in kn.passes}) < 2:
            continue
        for part, op in parts(kn.template):
            if op is None:
                continue
            allops = [L[0][part[1]] if part[0] == "op" else (L[1] if part[0] == "hin" else L[2])
                      for _, _, _, _, L in kn.passes]
            if all(o is op or o == op for o in allops):
                continue
            svs = [(p[3], item_slots(lay, o)) for p, o in zip(kn.passes, allops)]
            for slot, v0 in item_slots(lay, op).items():
                if slot[0] not in ("rel", "dd", "sd"):
                    continue
                pts = [(st, sv[slot]) for st, sv in svs]
                if len({v for _, v in pts}) > 1:
                    rule = fit2(pts, ["CPY"])
                    if rule:
                        reg = (op[6][slot[1]][1] if slot[0] == "rel" else (op[1] if slot[0] == "dd" else op[3]))
                        tensors[c].add((reg, rule[3], rule[1]))
    for c in tensors:
        ts = sorted(tensors[c])
        for (r1, b1, s1), (r2, b2, s2) in zip(ts, ts[1:]):
            if r1 == r2 and b1 + 4 * s1 > b2:
                report.append(f"card {c}: copy tensors overlap: {(r1, b1, s1)} {(r2, b2, s2)}")

    def copy_rule(c, reg, d, cp):
        for r_, base, stride in tensors.get(c, ()):
            if r_ == reg and base + cp * stride <= d < base + (cp + 1) * stride:
                return ("CPY", stride, 0, d - cp * stride)
        return None

    # 1. kinds recorded at many positions: fit every slot that moves
    for (c, kd), kn in sorted(kinds.items()):
        if kn.bad:
            continue
        L0 = kn.template
        for part, op in parts(L0):
            if op is None:
                continue
            allops = [L[0][part[1]] if part[0] == "op" else (L[1] if part[0] == "hin" else L[2])
                      for _, _, _, _, L in kn.passes]
            if all(o is op or o == op for o in allops):
                continue
            svs = [(p[3], item_slots(lay, o)) for p, o in zip(kn.passes, allops)]
            for slot, v0 in item_slots(lay, op).items():
                pts = [(st, sv[slot]) for st, sv in svs]
                if len({v for _, v in pts}) == 1:
                    continue
                rule = fit2(pts, allowed_for(slot, op))
                if rule is None:
                    report.append(f"card {c} kind {kd} {part} {short(op[1]) if op[0] == 'L' else op[0]} {slot}: "
                                  f"no rule; values " + ", ".join(f"{st['K']}@R{st['R']}V{st['V']}c{st['CPY']}={v}"
                                                                 for st, v in pts[:8]))
                    kn.bad = True
                    continue
                kn.rules[(part, slot)] = rule
        for i, (reg, d, nb) in enumerate(L0[4]):
            pts = [(p[3], p[4][4][i][1]) for p in kn.passes]
            if len({v for _, v in pts}) > 1:
                rule = fit2(pts, ["CPY"])
                if rule is None:
                    report.append(f"card {c} kind {kd} input {i}: no rule")
                    kn.bad = True
                else:
                    kn.rules[(("pin", i), ("d",))] = rule

    # 2. kinds recorded at one position: the copy and the hop's number by their rules; the slots that move with
    # the position by the 4-token list's rules (M), the factor for the tokens checked against the 1-token list (D)
    import difflib
    for (c, kd), kn in sorted(kinds.items()):
        if kn.bad:
            continue
        multi = len({(p[3]["R"], p[3]["V"]) for p in kn.passes}) > 1
        st0, L0 = kn.tstate, kn.template
        n_k = {"W0": 2, "W1": 2, "F": 4, "M": 4, "L4": 4, "L3": 3, "L2": 2, "D": 1}[kd]
        # the copy and hop number in every kind (also those with many positions, where they were fitted)
        for part, op in parts(L0):
            if op is None:
                continue
            for slot, v in item_slots(lay, op).items():
                key = (part, slot)
                if key in kn.rules:
                    continue
                reg = None
                if slot[0] == "rel":
                    reg = op[6][slot[1]][1]
                elif slot[0] in ("dd", "sd"):
                    reg = op[1] if slot[0] == "dd" else op[3]
                if reg is not None:
                    rule = copy_rule(c, reg, v, st0["CPY"])
                    if rule:
                        kn.rules[key] = rule
                elif slot[0] == "p" and slot[3].endswith("seq0") and op[0] == "L" and "hop_mb" in op[1]:
                    if v == 8 * st0["K"] + 1:
                        kn.rules[key] = ("K", 8, 0, 1)
        for i, (reg, d, nb) in enumerate(L0[4]):
            if (("pin", i), ("d",)) not in kn.rules:
                rule = copy_rule(c, reg, d, st0["CPY"])
                if rule:
                    kn.rules[(("pin", i), ("d",))] = rule
        kn.n = n_k

    def getop(L, part):
        return L[0][part[1]] if part[0] == "op" else (L[1] if part[0] == "hin" else L[2])

    def label(slot):
        return slot[3] if slot[0] == "p" else slot

    def transfer(kn, sk, loud):
        """The rules of kind sk's matching slots (kernels lined up by name) for kn's slots that have none, each with
        the factor for the tokens (1 or n/n') that gives every recorded pass of kn; loud: report a rule that fits no
        way (a slot that moves in sk but not by its rule in kn)."""
        if sk is None or sk.bad or sk is kn or kn.bad:
            return
        a = [(o[0], short(o[1]) if o[0] == "L" else "") for o in sk.template[0]]
        b = [(o[0], short(o[1]) if o[0] == "L" else "") for o in kn.template[0]]
        pairs = [(("hin", 0), ("hin", 0)), (("hout", 0), ("hout", 0))]
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                pairs += [(("op", i), ("op", j)) for i, j in zip(range(i1, i2), range(j1, j2)) if a[i] == b[j]]
        f = kn.n / sk.n
        srules = collections.defaultdict(list)
        for (part, slot), rule in sk.rules.items():
            if rule[0] not in ("CPY", "K"):
                srules[part].append((slot, rule))
        for pm, pk in pairs:
            if pm not in srules or getop(kn.template, pk) is None or getop(sk.template, pm) is None:
                continue
            svs = [(p[3], item_slots(lay, getop(p[4], pk))) for p in kn.passes]
            labels = {label(x): x for x in svs[0][1]}
            for slot, rule in srules[pm]:
                ks = labels.get(label(slot))
                if ks is None or (pk, ks) in kn.rules:
                    continue
                b_, mul, sh, add = rule
                cands = []
                for f_mul in (1, f):
                    for f_add in (1, f):
                        m2, a2 = mul * f_mul, add * f_add
                        if m2 != int(m2) or a2 != int(a2):
                            continue
                        cand = (b_, int(m2), sh, int(a2))
                        if cand not in cands and all(rule_value(cand, st) == sv[ks] for st, sv in svs):
                            cands.append(cand)
                if not cands:
                    if loud:
                        kn.notes.append(f"{pk} {ks}: {sk.name}'s rule {rule} gives no recorded value")
                        report.append(f"card {kn.card} kind {kn.name}: {kn.notes[-1]} (kept as a constant)")
                    continue
                if len(cands) > 1:
                    report.append(f"card {kn.card} kind {kn.name} {pk} {ks}: rules {cands} all fit; took {cands[0]}")
                kn.rules[(pk, ks)] = cands[0]

    for (c, kd), kn in sorted(kinds.items()):
        mk, dk = kinds.get((c, "M")), kinds.get((c, "D"))
        if kd == "M":
            transfer(kn, dk, False)
        elif kd == "D":
            transfer(kn, mk, False)
        else:
            transfer(kn, mk, True)
            transfer(kn, dk, False)
    return kinds, tensors


def build_list(kn, st):
    """The list of a kind for a pass state: the template with every rule applied (the reference the asm module
    reproduces)."""
    ops, hin, hout, res, pin = kn.template
    ops, pin = list(ops), list(pin)
    for (part, slot), rule in kn.rules.items():
        v = rule_value(rule, st)
        if part[0] == "op":
            ops[part[1]] = set_slot(ops[part[1]], slot, v)
        elif part[0] == "hin":
            hin = set_slot(hin, slot, v)
        elif part[0] == "hout":
            hout = set_slot(hout, slot, v)
        elif part[0] == "pin":
            r, d, nb = pin[part[1]]
            pin[part[1]] = (r, v, nb)
    return (tuple(ops), hin, hout, res, tuple(pin))


# ---- the lists' hash: the same in list_rules.py and lists_harness.asm --------------------------------------------

M64, FNV_OFF, FNV_PRIME = (1 << 64) - 1, 0xcbf29ce484222325, 0x100000001b3


def hash_words(b):
    h = FNV_OFF ^ len(b)
    b = b + bytes(-len(b) % 8)
    for (w,) in struct.iter_unpack("<Q", b):
        h = ((h ^ w) * FNV_PRIME) & M64
    return h


def ser_op(op, names):
    if op[0] == "L":
        _, name, g, b, smem, blob, rel = op
        nm = names.get(name, name).encode()
        out = struct.pack("<II", 0, len(nm)) + nm + struct.pack("<7I", *g, *b, smem)
        out += struct.pack("<I", len(blob)) + blob + struct.pack("<I", len(rel))
        return out + b"".join(struct.pack("<IiQ", w, r, d & M64) for w, r, d in rel)
    if op[0] == "C":
        return struct.pack("<IiiQQQ", 1, op[1], op[3], op[2] & M64, op[4] & M64, op[5])
    if op[0] == "C2":
        return struct.pack("<IiiQQQ4I", 4, op[1], op[3], op[2] & M64, op[4] & M64, op[5], op[8], op[9], op[7], op[6])
    return struct.pack("<IIiQQ", 3, op[4], op[1], op[2] & M64, op[3])


def list_hash(L, names, cache):
    ops, hin, hout, res, pin = L
    H = FNV_OFF
    items = [hin if hin is not None else ("X", 0)] + [o for o in ops if not (o[0] == "L" and
                                                                             "router_sgemm_tn" in o[1])]
    items += [hout if hout is not None else ("X", 1), ("P", pin), ("Q", res)]
    for it in items:
        h = cache.get(it)
        if h is None:
            if it[0] == "X":
                s = struct.pack("<II", 7, it[1])
            elif it[0] in ("P", "Q"):
                s = struct.pack("<II", 5 if it[0] == "P" else 6, len(it[1])) + b"".join(
                    struct.pack("<qQQ", r, d & M64, nb) for r, d, nb in it[1])
            else:
                s = ser_op(it, names)
            h = cache[it] = hash_words(s)
        H = ((H ^ h) * FNV_PRIME) & M64
    return H


def verify(runs, kinds, names, report):
    """Every recorded pass against its kind's list made by the rules: -> rows (run, pass, card, kind, n, s, flags,
    hash), and the passes that differ."""
    rows, bad, cache = [], 0, {}
    byp = {(kn.card, p[0], p[1]): p[4] for kn in kinds.values() for p in kn.passes}
    for r in runs:
        for k, (kd, flags, st) in enumerate(run_states(r)):
            n, s, _ = r.info[k]
            if st["R"] > R_MAX:
                continue
            for c in r.cards:
                kn = kinds[(c, kd)]
                rec = byp[(c, r.name, k)]
                h = list_hash(rec, names, cache)
                ok = not kn.bad and build_list(kn, st) == rec
                if not ok:
                    bad += 1
                    if bad <= 20:
                        report.append(f"DIFFERS: {r.name} pass {k} card {c} kind {kd} at {s}: "
                                      + (diff_lists(build_list(kn, st), rec) if not kn.bad else "kind has no rules"))
                rows.append((r.name, k, c, kd, n, s, flags, h, ok))
    return rows, bad


def diff_lists(a, b):
    for i, (x, y) in enumerate(zip(a[0], b[0])):
        if x != y:
            return f"op {i} {short(x[1]) if x[0] == 'L' else x[0]}: made {x[2:5] if x[0] == 'L' else x} " \
                   f"recorded {y[2:5] if y[0] == 'L' else y}" + \
                   (f"; blob bytes {[j for j in range(len(x[5])) if x[5][j] != y[5][j]][:12]} rels {x[6]} vs {y[6]}"
                    if x[0] == "L" else "")
    for j, nm in ((1, "hop in"), (2, "hop out"), (3, "results"), (4, "inputs")):
        if a[j] != b[j]:
            return f"{nm}: made {a[j] if j > 2 else a[j][6] if a[j] else None} recorded " \
                   f"{b[j] if j > 2 else b[j][6] if b[j] else None}"
    return "lengths differ"


# ---- the asm include ----------------------------------------------------------------------------------------------

def router_ops(kn, lay, tens, lay_offs, report):
    """The 4-token lists' routers (layer_list.py --cublas-router): before each topk_moe_cuda, router_sgemm_tn on the
    layer's router weights, the shared-expert gate's input and the top-k's input, in cuBLAS's order for 4 tokens.
    -> {template op index: (op, {rel index: rule})} (the router goes before that op)."""
    out = {}
    ops = kn.template[0]
    rw = {off: nm for nm, off in lay_offs.items()}
    for i, op in enumerate(ops):
        if op[0] != "L" or "topk_moe_cuda" not in op[1]:
            continue
        prev = next((o for o in reversed(ops[:i]) if o[0] == "L"), None)
        prel = {w: (r, d) for w, r, d in prev[6]} if prev else {}
        if prev and "mul_mat_vec_f" in prev[1] and prel.get(0, (0, -1))[0] == -1 and \
                re.match(r"blk\.\d+\.ffn_gate_inp\.weight$", rw.get(prel[0][1], "")):
            continue                                     # Miner Llama's own router, in the list
        j, nxt = next(((j, o) for j, o in enumerate(ops[i + 1:], i + 1) if o[0] == "L" and "mul_mat_vec_f" in o[1]),
                      (None, None))
        rx = {w: (r, d) for w, r, d in nxt[6]} if nxt else {}
        m = re.match(r"blk\.(\d+)\.ffn_gate_inp_shexp\.weight$", rw.get(rx.get(0, (0, -1))[1], "")) \
            if rx.get(0, (0,))[0] == -1 else None
        tk = {w: (r, d) for w, r, d in op[6]}
        if not m or 8 not in rx or 0 not in tk:
            report.append(f"card {kn.card} kind {kn.name}: no shared-expert gate after the top-k at op {i}")
            continue
        router = f"blk.{m.group(1)}.ffn_gate_inp.weight"
        ne0, ne1 = tens[router]["dims"][:2]
        ntok = struct.unpack_from("<i", op[5], 32)[0]
        order = 0 if ntok <= 4 else None
        if order is None:
            report.append(f"card {kn.card} kind {kn.name}: router of {ntok} tokens")
            continue
        blob = bytes(24) + struct.pack("<iiii", ne1, ntok, ne0, order)
        rel = ((0, -1, lay_offs[router]), (8,) + rx[8], (16,) + tk[0])
        rules = {}
        jx = [w for w, _, _ in nxt[6]].index(8)
        jc = [w for w, _, _ in op[6]].index(0)
        if (("op", j), ("rel", jx)) in kn.rules:
            rules[1] = kn.rules[(("op", j), ("rel", jx))]
        if (("op", i), ("rel", jc)) in kn.rules:
            rules[2] = kn.rules[(("op", i), ("rel", jc))]
        out[i] = (("L", "router_sgemm_tn", ((ne1 + 15) // 16, 1, 1), (256, 1, 1), 0, blob, rel), rules)
    return out


def kernel_map(cubins):
    """norm(kernel) -> (cubin, its exact name in the cubin): the names the port loads (layer_list.py's where_k)."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.join(here, "../sm61")]
    from elf_text import sections
    where_k = {}
    for fn in sorted(os.listdir(cubins)):
        if fn.endswith(".sm_61.cubin"):
            for nm, _ in sections(open(os.path.join(cubins, fn), "rb").read()):
                if nm.startswith(".text."):
                    where_k.setdefault(norm(nm[6:]), (fn[: -len(".sm_61.cubin")], nm[6:]))
    where_k["router_sgemm_tn"] = ("llmasm_router", "router_sgemm_tn")
    return where_k


def emit(kinds, runs, lay, where_k, tens_path, out, report):
    import census_tensors
    tens = census_tensors.read_tensors(tens_path)
    split = [6, 6, 6, 6, 5, 6, 5, 6, 3]
    tlay = census_tensors.layout(tens, split)
    ref = runs[0]
    L, D, R = [], [], []                                 # header, .data, .rodata
    knames, kname_of = [], {}
    allmods = []
    blob_lab = {}
    nrec = 0
    W = {1: "db", 2: "dw", 4: "dd", 8: "dq"}

    def kname(exact):
        if exact not in kname_of:
            kname_of[exact] = f"lt_kn{len(knames)}"
            knames.append(exact)
        return kname_of[exact]

    def blob_rows(lab, blob):
        rows = [f"{lab}:"]
        for k in range(0, len(blob), 24):
            rows.append("    db " + ", ".join(f"0x{x:02x}" for x in blob[k:k + 24]))
        return rows

    union = collections.defaultdict(set)
    recs = {}
    for c in sorted(ref.regs):
        D.append(f"lt_reg_c{c}:                             ; bytes, (no dump files), census r15's address")
        D += [f"    dq {a[2]}, 0, 0, {a[1]:#x}" for a in ref.regs[c]]
    for (c, kd), kn in sorted(kinds.items(), key=lambda x: (KINDS.index(x[0][1]), x[0][0])):
        if kn.bad:
            continue
        P = f"lt_{kd}_c{c}"
        ops = list(kn.template[0])
        routers = router_ops(kn, lay, tens, {nm: off for off, _, nm in tlay[c]}, report) \
            if kd in ("F", "M", "L4") else {}
        seq = []                                     # (kind of entry, template index or None, op, extra rules)
        for i, op in enumerate(ops):
            if i in routers:
                seq.append(("router", None, routers[i][0], routers[i][1]))
            seq.append(("op", i, op, None))
        mods, kerns, kidx = [], [], {}
        for _, _, op, _ in seq + [("hop", None, x, None) for x in (kn.template[1], kn.template[2]) if x]:
            if op[0] != "L" or op[1] in kidx:
                continue
            if op[1] not in where_k:
                report.append(f"no cubin holds {op[1][:80]}")
                kidx[op[1]] = -1
                continue
            cub, exact = where_k[op[1]]
            if cub not in mods:
                mods.append(cub)
            kidx[op[1]] = len(kerns)
            kerns.append((mods.index(cub), exact))
            union[cub].add(exact)
        for m in mods:
            if m not in allmods:
                allmods.append(m)
        patches = []                                 # (target expression, width, basis, mul, shift, add)
        rules = kn.rules
        ent, extra = [], []

        def op_rows(lab, op, part, xrules=None):
            """-> (rows of the 64-byte entry, rows of its blob and pointers) with the patches of its slots."""
            mine = {slot: rule for (p, slot), rule in rules.items() if p == part} if part else {}
            if xrules:
                mine.update({("rel", j): r for j, r in xrules.items()})
            rows, more = [f"{lab}:"], []
            if op[0] == "L":
                _, name, g, b, smem, blob, rel = op
                patched_blob = any(s[0] == "p" for s in mine)
                if patched_blob or blob not in blob_lab:
                    bl = f"{lab}_b"
                    if not patched_blob:
                        blob_lab[blob] = bl
                        R.extend(["align 8"] + blob_rows(bl, blob))
                    else:
                        more.extend(["align 8"] + blob_rows(bl, blob))
                else:
                    bl = blob_lab[blob]
                rows.append(f"    dd 0, {kidx[name]}, {g[0]}, {g[1]}, {g[2]}, {b[0]}, {b[1]}, {b[2]}, {smem}, "
                            f"{len(blob)}, {len(rel)}, 0   ; {short(name)[:40]}")
                rows.append(f"    dq {bl}, {lab}_r")
                more.append(f"{lab}_r:")
                for w, r, d in rel:
                    more.append(f"    dd {w}, {r}")
                    more.append(f"    dq {d}")
                for slot, rule in mine.items():
                    if slot[0] == "grid":
                        patches.append((f"{lab} + {8 + 4 * slot[1]}", 4) + rule)
                    elif slot[0] == "block":
                        patches.append((f"{lab} + {20 + 4 * slot[1]}", 4) + rule)
                    elif slot[0] == "smem":
                        patches.append((f"{lab} + 32", 4) + rule)
                    elif slot[0] == "p":
                        patches.append((f"{bl} + {slot[1]}", slot[2]) + rule)
                    elif slot[0] == "rel":
                        patches.append((f"{lab}_r + {16 * slot[1] + 8}", 8) + rule)
            elif op[0] == "C":
                rows.append(f"    dd 1, 0, {op[1]}, {op[3]}, 0, 0, 0, 0")
                rows.append(f"    dq {op[2]}, {op[4]}, {op[5]}, 0")
            elif op[0] == "C2":
                rows.append(f"    dd 4, 0, {op[1]}, {op[3]}, {op[8]}, {op[9]}, {op[7]}, {op[6]}")
                rows.append(f"    dq {op[2]}, {op[4]}, {op[5]}, 0")
            else:
                rows.append(f"    dd 3, {op[4]}, {op[1]}, 0, 0, 0, 0, 0")
                rows.append(f"    dq {op[2]}, 0, {op[3]}, 0")
            if op[0] != "L":
                off = {"dd": 32, "sd": 40, "n": 48, "w": 16, "h": 20, "sp": 24, "dp": 28}
                for slot, rule in mine.items():
                    patches.append((f"{lab} + {off[slot[0]]}", 8 if off[slot[0]] >= 32 else 4) + rule)
            return rows, more

        for e, (what, i, op, xr) in enumerate(seq):
            rows, more = op_rows(f"{P}_o{e}", op, ("op", i) if what == "op" else None, xr)
            ent += rows
            extra += more
        hops = {}
        for side, op in (("hin", kn.template[1]), ("hout", kn.template[2])):
            if op is None:
                hops[side] = None
                continue
            rows, more = op_rows(f"{P}_{side}", op, (side, 0))
            extra += rows + more
            own = [(j, w, r, d) for j, (w, r, d) in enumerate(op[6]) if 0 <= r < FOREIGN]
            nb = struct.unpack_from("<Q", op[5], 48)[0] if len(op[5]) >= 56 else 0
            hops[side] = (own[0] if own else None, nb)
        rec = f"{P}_rec"
        hrow = []
        for side, off in (("hin", 72), ("hout", 96)):
            h = hops[side]
            if h is None or h[0] is None:
                hrow.append("    dq -1, 0, 0")
                continue
            (j, w, r, d), nb = h
            hrow.append(f"    dq {r}, {d}, {nb}")
            rule = rules.get(((side, 0), ("rel", j)))
            if rule:
                patches.append((f"{rec} + {off + 8}", 8) + rule)
        pins = kn.template[4]
        for i, (r, d, nb) in enumerate(pins):
            rule = rules.get((("pin", i), ("d",)))
            if rule:
                patches.append((f"{P}_pin + {24 * i + 8}", 8) + rule)
        nops = len(seq)
        D.append("align 8")
        D.append(f"{rec}:                                 ; card {c}, {kd}: CR (gp10x_reply_test's 160 bytes), then "
                 "the hop launches, the patches")
        D.append(f"    dq {P}_o0, {nops}, lt_reg_c{c}, {len(ref.regs[c])}, {P}_mods, {len(mods)}, {P}_kern, "
                 f"{len(kerns)}, {P}_res")
        D += hrow
        D.append("    dq lt_norfiles")
        D.append(f"    dq {P}_pin, {len(pins)}, 0, -1")
        D.append(f"    dq {P + '_hin' if hops['hin'] else 0}, {P + '_hout' if hops['hout'] else 0}, {P}_patch, "
                 f"{len(patches)}")
        D.append("align 8")
        D += ent
        D += extra
        D.append(f"{P}_pin:                                 ; region, delta, bytes")
        D += [f"    dq {r}, {d}, {nb}" for r, d, nb in pins] or ["    dq 0, 0, 0"]
        D.append(f"{P}_res:                                 ; region, delta, bytes: the copies to the host after")
        D += [f"    dq {r}, {d}, {nb}" for r, d, nb in kn.template[3]] + ["    dq 0, 0, 0"]
        D.append(f"{P}_mods:")
        D += [f"    dq llmod_{re.sub(r'[^0-9A-Za-z]', '_', m.replace('llama-server.', ''))}" for m in mods] or \
            ["    dq 0"]
        D.append(f"{P}_kern:                                ; module, name")
        D += [f"    dq {mi}, {kname(ex)}" for mi, ex in kerns] or ["    dq 0, 0"]
        D.append(f"{P}_patch:                               ; target; width, quantity, multiplier, shift; addend")
        for tgt, w, b, mul, sh, add in patches:
            D.append(f"    dq {tgt}")
            D.append(f"    dd {w}, {BASES.index(b)}, {mul}, {sh}")
            D.append(f"    dq {add}")
        recs[(c, kd)] = rec
        nrec += 1
    L = ["; gp10x_lists_tpl.inc: every card's launch-list templates and their rules (LA85), for gp10x_lists.asm.",
         "; GENERATED by p106/tools/launch_census/list_rules.py gen from censuses " +
         ", ".join(r.name for r in runs) + "; do not edit.",
         f"%define LT_NCARD {len(ref.regs)}", f"%define LT_NKIND {len(KINDS)}", f"%define LT_RMAX {R_MAX}",
         "; kinds: " + ", ".join(f"{i} {k}" for i, k in enumerate(KINDS)),
         "; quantities: " + ", ".join(f"{i} {b}" for i, b in enumerate(BASES) if b)]
    L += [f"extern llmod_{re.sub(r'[^0-9A-Za-z]', '_', m.replace('llama-server.', ''))}" for m in allmods]
    L += ["section .rodata", "align 8"]
    L += [f'{lab}: db "{ex}", 0' for ex, lab in kname_of.items()]
    L += R
    L += ["section .data", "align 8", "lt_norfiles: dq 0",
          "lt_recs:                                ; kind-major: kind * LT_NCARD + card -> record, 0 when none"]
    for kd in KINDS:
        L.append("    dq " + ", ".join(recs.get((c, kd), "0") for c in sorted(ref.regs)))
    L += D
    with open(os.path.join(out, "gp10x_lists_tpl.inc"), "w") as fo:
        fo.write("\n".join(L) + "\n")
    with open(os.path.join(out, "modules.txt"), "w") as fo:
        fo.write("\n".join(sorted(union)) + "\n")
    for cub, ks in union.items():
        with open(os.path.join(out, f"kernels_{cub}.txt"), "w") as fo:
            fo.write("\n".join(sorted(ks)) + "\n")
    with open(os.path.join(out, "modules_stub.asm"), "w") as fo:
        fo.write("; the module symbols gp10x_lists_tpl.inc names, as empty labels, for lists_harness (no modules)\n"
                 "section .data\n" + "".join(
                     f"global llmod_{s}\nllmod_{s}: dq 0\n" for s in
                     (re.sub(r'[^0-9A-Za-z]', '_', m.replace('llama-server.', '')) for m in sorted(union))))
    return nrec


def write_rules(kinds, masks, tensors, out):
    with open(os.path.join(out, "rules.tsv"), "w") as fo:
        fo.write("card\tkind\tpart\titem\tslot\tquantity\tmultiplier\tshift\taddend\n")
        for (c, kd), kn in sorted(kinds.items(), key=lambda x: (x[0][0], KINDS.index(x[0][1]))):
            if kn.bad:
                continue
            for (part, slot), (b, mul, sh, add) in sorted(kn.rules.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
                if part[0] == "op":
                    op = kn.template[0][part[1]]
                elif part[0] in ("hin", "hout"):
                    op = kn.template[1 if part[0] == "hin" else 2]
                else:
                    op = ("pin",)
                it = short(op[1]) if op[0] == "L" else op[0]
                sl = slot[3] if slot[0] == "p" else "/".join(str(x) for x in slot)
                fo.write(f"{c}\t{kd}\t{part[0]} {part[1]}\t{it}\t{sl}\t{b}\t{mul}\t{sh}\t{add}\n")
    with open(os.path.join(out, "masks.tsv"), "w") as fo:
        fo.write("kernel\toffset\tbytes\n")
        for k, v in sorted(masks.items()):
            for o, sz in v:
                fo.write(f"{k}\t{o}\t{sz}\n")
    with open(os.path.join(out, "copies.tsv"), "w") as fo:
        fo.write("card\tregion\tbase\tstride\n")
        for c in sorted(tensors):
            for r, b, s in sorted(tensors[c]):
                fo.write(f"{c}\t{r}\t{b}\t{s}\n")


def gen(runs, lay, out, cubins, tens_path):
    os.makedirs(out, exist_ok=True)
    report = []
    for r in runs:
        for p in r.problems:
            if "a copy into the card" not in p:
                report.append("problem: " + p)
    masks = find_masks(runs, lay)
    kinds, tensors = gen_kinds(runs, lay, masks, report)
    where_k = kernel_map(cubins)
    names = {k: ex for k, (_, ex) in where_k.items()}   # the hash takes each kernel by its name in the cubin
    rows, bad = verify(runs, kinds, names, report)
    nrec = emit(kinds, runs, lay, where_k, tens_path, out, report)
    write_rules(kinds, masks, tensors, out)
    with open(os.path.join(out, "expected.tsv"), "w") as fo:
        fo.write("run\tpass\tcard\tkind\ttokens\tposition\tflags\thash\n")
        for rn, k, c, kd, n, s, fl, h, ok in rows:
            fo.write(f"{rn}\t{k}\t{c}\t{kd}\t{n}\t{s}\t{fl}\t{h:016x}\n")
    nk = collections.Counter(kd for (c, kd), kn in kinds.items() if not kn.bad)
    nr = sum(len(kn.rules) for kn in kinds.values() if not kn.bad)
    beyond = sum(1 for r in runs for _, _, st in run_states(r) if st["R"] > R_MAX)
    summary = [f"{sum(r.npass for r in runs) - beyond} passes, {len(rows)} card-passes in {len(runs)} censuses "
               f"({beyond} passes past {R_MAX} pool rows left out); "
               f"{nrec} templates ({', '.join(f'{k} {v}' for k, v in sorted(nk.items(), key=lambda x: KINDS.index(x[0])))}), "
               f"{nr} rules; {len(rows) - bad} card-passes made by the rules as recorded, {bad} differ; "
               f"masked padding: {sum(len(v) for v in masks.values())} slots in {len(masks)} kernels"]
    with open(os.path.join(out, "report.txt"), "w") as fo:
        fo.write("\n".join(summary + report) + "\n")
    print("\n".join(summary + report[:80]))
    sys.exit(1 if bad else 0)


# ---- the padding proof and the harness check ---------------------------------------------------------------------

def pads(listings, masks_tsv):
    """Each masked padding slot read by no instruction of its kernel (nvdisasm listings: no c[0x0][0x140 + offset]
    operand reaching into the slot)."""
    want = collections.defaultdict(list)
    for line in open(masks_tsv):
        f = line.rstrip("\n").split("\t")
        if f[0] != "kernel":
            want[f[0]].append((int(f[1]), int(f[2])))
    found, reads = set(), []
    for fn in sorted(os.listdir(listings)):
        txt = open(os.path.join(listings, fn), errors="replace").read()
        for m in re.finditer(r"//-+ \.text\.(\S+) -+\n(.*?)(?=//-+ \.text\.|\Z)", txt, re.S):
            name = norm(m.group(1))
            if name not in want:
                continue
            found.add(name)
            for line in m.group(2).splitlines():
                for cm in re.finditer(r"c\[0x0\]\[(0x[0-9a-f]+)\]", line):
                    a = int(cm.group(1), 16) - 0x140
                    w = 8 if re.search(r"\.64\b|DADD|DMUL|DFMA|DSETP", line) else \
                        (1 if re.search(r"\.U8|\.S8", line) else (2 if re.search(r"\.U16|\.S16", line) else 4))
                    for o, sz in want[name]:
                        if a < o + sz and a + w > o:
                            reads.append(f"{short(name)} bytes {o}-{o + sz - 1}: {line.strip()[:90]}")
    missing = set(want) - found
    for x in sorted(missing):
        print(f"no listing for {x[:90]}")
    for x in reads[:40]:
        print("read:", x)
    nslot = sum(len(v) for v in want.values())
    print(f"padding: {nslot} masked slots in {len(want)} kernels; {len(reads)} instructions read them; "
          f"{len(missing)} kernels without a listing")
    return 0 if not reads and not missing else 1


def queries(expected, out):
    """expected.tsv -> the harness's input: per census a reset (before the warm-up), then per pass its tokens, first
    position and flags (u32 each; a pass's line is the same on every card)."""
    q, last = bytearray(), None
    for line in open(expected):
        f = line.rstrip("\n").split("\t")
        if f[0] == "run" or f[2] != "0":
            continue
        if f[0] != last:
            q += struct.pack("<I", 0xffffffff)
            last = f[0]
        q += struct.pack("<III", int(f[4]), int(f[5]), int(f[6]))
    open(out, "wb").write(q)


# the module's stops: (tokens, first position, flags, the kind it must give or -1), each pass after a reset
STOPS = [(1, 2046, 0, 7), (1, 2047, 0, -1), (4, 2040, FLAG_PROMPT, 3), (4, 2044, FLAG_PROMPT, -1),
         (3, 2044, FLAG_PROMPT | FLAG_LAST, 5), (2, 2044, FLAG_PROMPT | FLAG_LAST, 6), (2, 254, FLAG_PROMPT | FLAG_LAST, -1),
         (2, 250, FLAG_PROMPT | FLAG_LAST, 6), (3, 8, FLAG_PROMPT, -1), (1, 8, FLAG_PROMPT, -1), (5, 0, FLAG_PROMPT, -1),
         (4, 0, FLAG_PROMPT | FLAG_FIRST, 2), (4, 60, FLAG_PROMPT | FLAG_LAST, 4), (2, 0, FLAG_PROMPT | FLAG_WARM, 0),
         (4, 0, FLAG_PROMPT | FLAG_FIRST | FLAG_LAST, -1), (2, 0, FLAG_PROMPT | FLAG_FIRST | FLAG_LAST, -1)]


def stops(cmd, path):
    """stops queries <file>: the passes of STOPS for the harness; stops check <harness output>: their kinds."""
    if cmd == "queries":
        q = bytearray()
        for n, s, fl, _ in STOPS:
            q += struct.pack("<IIII", 0xffffffff, n, s, fl)
        open(path, "wb").write(q)
        return 0
    got = open(path, "rb").read()
    bad = 0
    for i, (n, s, fl, want) in enumerate(STOPS):
        kind = struct.unpack_from("<i", got, 16 * 9 * i)[0]
        if kind != want:
            bad += 1
            print(f"DIFFERS: {n} tokens at {s} flags {fl}: kind {kind}, expected {want}")
    print(f"stops: {len(STOPS) - bad} of {len(STOPS)} passes at the rules' edges as expected")
    return 1 if bad else 0


def check(expected, harness_out):
    """The harness's (kind, hash) per pass and card against expected.tsv."""
    exp = []
    for line in open(expected):
        f = line.rstrip("\n").split("\t")
        if f[0] != "run":
            exp.append(f)
    got = open(harness_out, "rb").read()
    if len(got) != 16 * len(exp):
        print(f"the harness wrote {len(got) // 16} card-passes, expected {len(exp)}")
        return 1
    bad = 0
    for i, f in enumerate(exp):
        kind, card, h = struct.unpack_from("<iIQ", got, 16 * i)
        if kind != KINDS.index(f[3]) or card != int(f[2]) or h != int(f[7], 16):
            bad += 1
            if bad <= 12:
                print(f"DIFFERS: {f[0]} pass {f[1]} card {f[2]} ({f[3]}, {f[4]} tokens at {f[5]}): "
                      f"module kind {kind} card {card} hash {h:016x}, recorded {f[7]}")
    runs = collections.Counter(f[0] for f in exp)
    print(f"lists: {len(exp) - bad} of {len(exp)} card-passes as recorded ("
          + ", ".join(f"{r} {n}" for r, n in runs.items()) + ")")
    return 1 if bad else 0


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    cmd = a[0]
    if cmd in ("analyse", "gen"):
        opts = {}
        for o in ("--cubins", "--tensors"):
            if o in a:
                i = a.index(o)
                opts[o] = a[i + 1]
                del a[i:i + 2]
        work, named, structs, out = a[1:5]
        names = a[5:] or ["r15w1", "r18a", "r18b", "r18c", "r19"]
        lay = Layouts(named, structs)
        runs = load_runs(work, lay, names)
        if cmd == "analyse":
            analyse(runs, lay, out)
        else:
            gen(runs, lay, out, opts["--cubins"], opts["--tensors"])
    elif cmd == "pads":
        sys.exit(pads(a[1], a[2]))
    elif cmd == "queries":
        queries(a[1], a[2])
    elif cmd == "check":
        sys.exit(check(a[1], a[2]))
    elif cmd == "stops":
        sys.exit(stops(a[1], a[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
