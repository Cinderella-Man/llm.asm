#!/usr/bin/env python3
"""The port's own start state (QUEUES LA86): what each card's buffers hold just before the prompt's first pass, named
from a snapshot census (launch_log.c with ALLOC_LOG, LAUNCH_PARAMS and SNAP_DIR), and how the port makes it with no
file of Miner Llama's run (docs/start_state.md).

Each buffer of a card's window-1 "before" dumps gets a role from the census's own events (which kernels point into it,
how it was allocated): the compute buffer (the graph allocator's, where the host's uploads land), ggml-cuda's
memory pool (cuMemMap), the pool tables (the sparse attention's key-pool tables: lightning_indexer's R, top_k_mask's
blocks), the K/V cache, the indexer's key cache, the Gated DeltaNet states, flash attention's 4 KiB counters ("fixup"),
or a buffer the server allocated inside window 1 (snap_fresh.sh's zeroed dump). The port's start state is every
buffer zeroed but the pool tables, which hold the rows the server's warm-up passes left (gp10x_fresh_tables: the host
copy gp10x_pass_small keeps after the warm-up). Every other non-zero byte of the dumps is the first pass's own upload
or hop in (sent before the window's first launch; the port writes them before the pass), or a leftover: the warm-up's
tensors in the compute buffer and the pool, and on the cards where the server's clear after the warm-up ran before the
warm-up's own last kernels (its cudaMemsetAsync on cudaStreamPerThread is not ordered after them), the warm-up's rows
in the caches and states.

  start_state.py map   <run> <kernel_named.tsv> [--pinc <prompt_inputs.inc>] [--out <ranges.tsv>] [--cards 0,1,...]
      every buffer's role, size, allocation and fills, its non-zero bytes; the pool tables against the desk reference
      (pass_bookkeeping.py after the warm-up's passes, from --pinc; else two 2-token passes at 0); per non-zero range
      what it is, the warm-up's last event and window 1's first event with a pointer into it (parameter names from
      kernel_named.tsv and kernel_structs.tsv beside it), and a verdict (written by the pass before any read, zeroed
      by its fills, never touched, or READ first); per card a def-before-use check of window 1's reads in the compute
      buffer and the pool
  start_state.py inc   <run> <kernel_named.tsv> <prompt_inputs.inc> <start_state.inc>
      the build's table: per card the pool tables' buffer (census address) and rows; every buffer (card, census
      address, bytes) for the desk test; the warm-up's passes (first position, tokens) from prompt_inputs.inc
  start_state.py check <run> <kernel_named.tsv> <images dir> [--cards 0,1,...]
      the port's start state as read back from the cards (c<card>_<buffer index>.bin, gp10x_fresh_test) against
      the dumps: the pool tables, the fix-up buffer and the window's new buffers byte for byte; elsewhere every
      differing byte must be zero in the port's where the dump's is not (an upload, the hop or a leftover, which map
      names); exit 1 otherwise

<run> holds launches.tsv, allocs.tsv and snap/ (index.tsv, the "before" dumps). Run from anywhere; numpy for check.
"""
import bisect
import collections
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from census_params import fields  # noqa: E402
from census_table import norm  # noqa: E402

USER_LO, USER_HI = 0x100000000, 0x800000000000
WRITES = re.compile(r"^(dst|dst_ptr|dst_meta_ptr|shared_dst|cdst|vy_ptr|out|tails|state|rec|part|counter)$")
WRITES_K = {"topk_moe_cuda": ("weights", "ids")}           # outputs whose names say nothing
NEAR = 256 << 10                                            # a write this far below a range may cover it


def dem(name):
    m = re.match(r"_Z(?:N\d+_GLOBAL__N__[0-9a-f]+_\d+)?(\d+)", name)
    if m:
        k = int(m.group(1))
        return name[m.end():m.end() + k]
    return name[:40]


class Card:
    pass


def load(run, table, cards=None):
    """-> {card: Card} with the window-1 buffers, their roles, events and dumps' file names"""
    snap = os.path.join(run, "snap")
    out = {}
    for ln in open(os.path.join(snap, "index.tsv"), encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7 or f[0] not in ("before", "after"):
            continue
        k = int(f[6])
        if cards is not None and k not in cards:
            continue
        c = out.setdefault(k, Card())
        if not hasattr(c, "bufs"):
            c.k, c.bufs, c.first, c.last = k, {}, None, 0
        if f[0] == "before":
            c.bufs[int(f[2], 16)] = [int(f[3]), os.path.join(snap, f[4])]
            c.first = int(f[1]) if c.first is None else min(c.first, int(f[1]))
        else:
            c.last = max(c.last, int(f[1]))
    kern = {}
    for ln in open(table, encoding="utf-8", errors="replace"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 4:
            kern.setdefault(norm(f[1]), fields(f[3]))
    structs = {}                                            # kernel_structs.tsv next to the table: field names
    sp = os.path.join(os.path.dirname(os.path.abspath(table)), "kernel_structs.tsv")
    if os.path.exists(sp):
        for ln in open(sp, encoding="utf-8", errors="replace"):
            f = ln.rstrip("\n").split("\t")
            if len(f) >= 3:
                structs[f[0]] = {o: n for n, _, o, _ in fields(f[2])}
    for c in out.values():
        c.regs = sorted((a, v[0]) for a, v in c.bufs.items())
        c.starts = [r[0] for r in c.regs]
        c.ev = []
        c.t_first = c.t_last = None
        c.born, c.born_call = {}, {}
    last_line = max(c.last for c in out.values())

    def where(c, v):
        j = bisect.bisect_right(c.starts, v) - 1
        if j >= 0 and v < c.regs[j][0] + c.regs[j][1]:
            return j, v - c.regs[j][0]
        return None

    for i, ln in enumerate(open(os.path.join(run, "launches.tsv"), encoding="utf-8", errors="replace"), 1):
        if i > last_line:
            break
        f = ln.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        c = out.get(int(f[1]))
        if c is None or i > c.last:
            continue
        t = int(f[0])
        if i == c.first:
            c.t_first = t
        c.t_last = t
        raw, name = bytes.fromhex(f[8]), f[3]
        hits = []
        for fname, ty, o, sz in kern.get(norm(name), []):
            if "*" in ty and sz == 8:
                cands, typed = [o], True
            elif sz >= 8 and not re.match(r"(const )?(unsigned |signed )?(int|long|float|double|short|char|bool|"
                                          r"size_t|uint\d+_t|int\d+_t)$", ty):
                cands, typed = range((o + 7) // 8 * 8, o + sz - 7, 8), False
            else:
                cands, typed = [], False
            for w in cands:
                if w + 8 > len(raw):
                    continue
                v = struct.unpack("<Q", raw[w:w + 8])[0]
                if not v or not (typed or (USER_LO <= v < USER_HI and v & 3 == 0)):
                    continue
                h = where(c, v)
                if h is not None:
                    pn = fname if typed else structs.get(ty, {}).get(w - o, f"{fname}+{w - o}")
                    hits.append((pn, h[0], h[1], raw))
        scal = {}
        for fname, ty, o, sz in kern.get(norm(name), []):
            if sz in (4, 8) and o + sz <= len(raw) and re.match(r"(const )?(unsigned |signed )?(int|long|size_t|"
                                                               r"uint\d+_t|int\d+_t)", ty):
                scal[fname] = int.from_bytes(raw[o:o + sz], "little", signed=not ty.startswith(("unsigned", "uint")))
        c.ev.append((t, "L", i, dem(name), f[4], hits, scal))
    for ln in open(os.path.join(run, "allocs.tsv"), encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6:
            continue
        c = out.get(int(f[1]))
        if c is None:
            continue
        t, call = int(f[0]), f[2]
        if call in ("cudaMalloc", "cuMemMap", "cuMemAlloc") and f[5] == "0":
            h = where(c, int(f[3], 16))
            if h is not None and (c.t_last is None or t <= c.t_last):
                c.born[h[0]] = t                        # the last allocation at the buffer's address
                c.born_call[h[0]] = call
        elif call.startswith("cudaMemcpy") or call.startswith("cudaMemset"):
            if c.t_last is not None and t > c.t_last:
                continue
            d = where(c, int(f[3], 16))
            s = where(c, int(f[6], 16)) if call.startswith("cudaMemcpy") and len(f) > 6 else None
            if d is None and s is None:
                continue
            c.ev.append((t, "C", call, int(f[4]), d, s, f[7:]))
    for c in out.values():
        c.ev.sort(key=lambda e: e[0])
        # an event before a buffer's allocation is another allocation's at the same address (freed staging)
        keep = []
        for e in c.ev:
            if e[1] == "L":
                hs = [h for h in e[5] if e[0] >= c.born.get(h[1], 0)]
                if hs:
                    keep.append(e[:5] + (hs, e[6]))
            else:
                d = e[4] if e[4] is not None and e[0] >= c.born.get(e[4][0], 0) else None
                s = e[5] if e[5] is not None and e[0] >= c.born.get(e[5][0], 0) else None
                if d is not None or s is not None:
                    keep.append(e[:4] + (d, s) + e[6:])
        c.ev = keep
        roles(c)
    return out


def roles(c):
    """each buffer's role from the census's events; the pool tables' rows"""
    n = len(c.regs)
    c.role = ["other"] * n
    c.tab_rows = None
    w1 = [e for e in c.ev if e[0] >= c.t_first]
    tab_off = {}
    for e in w1:
        if e[1] != "L":
            continue
        name, hits = e[3], e[5]
        for p, b, o, *_ in hits:
            if name == "lightning_indexer_kernel_vec" and p == "R":
                c.role[b] = "tables"
                tab_off["R"] = o
            elif name == "top_k_mask_kernel" and p == "blocks":
                c.role[b] = "tables"
                tab_off["blocks"] = o
            elif name == "lightning_indexer_kernel_vec" and p == "K":
                c.role[b] = "indexer"
            elif name in ("gdn_conv_f32", "gated_delta_net_cuda") and p in ("cache", "state", "curr_state"):
                c.role[b] = "states"
            elif name == "rope_multi" and "row_indices" in [h[0] for h in hits] and p == "dst":
                c.role[b] = "kv"
    for e in c.ev:                                          # flash attention's counters (the sparse kernel's)
        if e[1] == "L" and e[3].startswith("flash_attn"):
            for p, b, o, *_ in e[5]:
                if c.role[b] == "other" and p == "counter":
                    c.role[b] = "fixup"
    ups = collections.Counter(e[4][0] for e in c.ev if e[1] == "C" and e[4] is not None and e[6][:1] == ["1"])
    for j in range(n):
        if c.born.get(j, 0) >= c.t_first:
            c.role[j] = "new"
    for j in range(n):
        if c.role[j] != "other":
            continue
        if c.born_call.get(j) == "cuMemMap":               # ggml-cuda's pool: mapped into its reservation
            c.role[j] = "pool"
        elif ups and j == max(ups, key=ups.get):
            c.role[j] = "compute"
    if "R" in tab_off and "blocks" in tab_off:
        j = c.role.index("tables")
        rows = (tab_off["blocks"] - tab_off["R"]) // 4
        if tab_off["R"] != 0 or rows * 20 != c.regs[j][1]:
            raise SystemExit(f"card {c.k}: the pool tables' buffer is not rows x (4 + 16) bytes from 0: "
                             f"R at {tab_off['R']}, blocks at {tab_off['blocks']}, {c.regs[j][1]} bytes")
        c.tab_rows = rows
        c.tab_buf = j
    # the warm-up's end: the server's last clear of the caches and states (memsets of whole buffers) before the window;
    # after it, before the window, the prompt's first pass's own uploads and (cards 1 to 8) its hop in
    clears = [e[0] for e in c.ev if e[1] == "C" and e[2].startswith("cudaMemset") and e[0] < c.t_first
              and e[4] is not None and c.role[e[4][0]] in ("kv", "indexer", "states") and e[3] >= c.regs[e[4][0]][1]]
    c.t_warm_end = max(clears) if clears else 0
    c.made = collections.defaultdict(list)                  # buffer -> [(start, end, what)] the pass itself writes
    for e in c.ev:
        if not (c.t_warm_end < e[0] < c.t_first):
            continue
        if e[1] == "C" and e[4] is not None and e[6][:1] == ["1"]:
            c.made[e[4][0]].append((e[4][1], e[4][1] + e[3], "input"))
        elif e[1] == "L" and e[3] == "k_hop_mb_recv":
            for p, b, o, raw in e[5]:
                if p == "dst":
                    c.made[b].append((o, o + struct.unpack("<Q", raw[48:56])[0], "hop"))


def nonzero_ranges(a, gap=64):
    import numpy as np
    nzi = np.flatnonzero(a)
    if nzi.size == 0:
        return []
    br = np.flatnonzero(np.diff(nzi) > gap)
    starts = np.concatenate(([nzi[0]], nzi[br + 1]))
    ends = np.concatenate((nzi[br], [nzi[-1]])) + 1
    return [(int(s), int(e), int(np.count_nonzero(a[s:e]))) for s, e in zip(starts, ends)]


def tables_image(rows, warm, cap=32832):
    """the pool tables as the devices hold them after the warm-up passes (pass_bookkeeping.Tables), bytes"""
    import numpy as np
    import pass_bookkeeping as pb
    tab = pb.Tables(cap)
    for s, n in warm:
        tab.update(s, n)
    img = np.zeros(rows * 5, dtype=np.int32)
    img[:len(tab.cells)] = tab.cells
    img[rows:rows + 4 * len(tab.idxs)] = np.array(tab.idxs, dtype=np.int32).reshape(-1)
    return img.view(np.uint8)


def is_write(kernel, p):
    return bool(WRITES.match(p)) or p in WRITES_K.get(kernel, ())


def ev_text(x, b, s, e):
    """the event x's pointer or copy into [s, e) of buffer b, as text with r/w, or None"""
    if x[1] == "L":
        for p, bb, o, *_ in x[5]:
            if bb == b and s <= o < e:
                return f"L{x[2]} {x[3]} {p}={o:#x} ({'w' if is_write(x[3], p) else 'r'})"
        return None
    d, sr = x[4], x[5]
    if d is not None and d[0] == b and (s <= d[1] < e or d[1] <= s < d[1] + x[3]):
        return f"{x[2]} {x[3]} B to {d[1]:#x} (w)"
    if sr is not None and sr[0] == b and (s <= sr[1] < e or sr[1] <= s < sr[1] + x[3]):
        return f"{x[2]} {x[3]} B from {sr[1]:#x} (r)"
    return None


def warm_writer(c, b, s, e):
    """the warm-up's last kernel (or else copy) with a pointer into [s, e) of buffer b"""
    for kind in ("L", "C"):
        for x in reversed([x for x in c.ev if x[0] <= c.t_warm_end and x[1] == kind]):
            t = ev_text(x, b, s, e)
            if t and not (kind == "C" and x[2].startswith("cudaMemset")):
                return t
    return "-"


def w1_order(c, b, s, e):
    """window 1's events on [s, e) of buffer b, in order: the first write that starts in it or at most NEAR below it
    (a launch's extent is not known: such a write may cover the range), and the first read inside it.
    -> (first event text, first write text, first read text, the write came first)"""
    first = wr = rd = None
    wfirst = None
    for x in c.ev:
        if x[0] < c.t_first:
            continue
        if x[1] == "L":
            for p, bb, o, *_ in x[5]:
                if bb != b:
                    continue
                w = is_write(x[3], p)
                txt = f"L{x[2]} {x[3]} {p}={o:#x} ({'w' if w else 'r'})"
                if s <= o < e and first is None:
                    first = txt
                if w and s - NEAR <= o < e and wr is None:
                    wr = txt
                    wfirst = wfirst if wfirst is not None else rd is None
                elif not w and s <= o < e and rd is None:
                    rd = txt
                    wfirst = wfirst if wfirst is not None else wr is not None
        else:
            d, sr = x[4], x[5]
            if d is not None and d[0] == b and d[1] < e and s < d[1] + x[3]:
                txt = f"{x[2]} {x[3]} B to {d[1]:#x} (w)"
                first = first or txt
                if wr is None:
                    wr = txt
                    wfirst = wfirst if wfirst is not None else rd is None
            if sr is not None and sr[0] == b and sr[1] < e and s < sr[1] + x[3]:
                txt = f"{x[2]} {x[3]} B from {sr[1]:#x} (r)"
                first = first or txt
                if rd is None:
                    rd = txt
                    wfirst = wfirst if wfirst is not None else wr is not None
    return first or "-", wr, rd, wfirst


def fills_cover(c, b):
    """the states buffer b: (covered, first unfilled read) - window 1's fill_kernel launches cover the whole buffer,
    and every read of it by the convolution or the delta net comes after a fill of its offset"""
    filled = []
    bad = None
    for x in c.ev:
        if x[0] < c.t_first or x[1] != "L":
            continue
        if x[3] == "fill_kernel":
            for p, bb, o, *_ in x[5]:
                if bb == b and p == "dst":
                    filled.append((o, o + 4 * x[6]["k"]))
        elif x[3] in ("gdn_conv_f32", "gated_delta_net_cuda"):
            for p, bb, o, *_ in x[5]:
                if bb == b and p in ("cache", "curr_state") and not any(lo <= o < hi for lo, hi in filled):
                    bad = bad or f"L{x[2]} {x[3]} {p}={o:#x}"
    filled.sort()
    end = 0
    for lo, hi in filled:
        if lo > end:
            break
        end = max(end, hi)
    return end >= c.regs[b][1], bad


def classify(c, j, arr):
    """the dump's non-zero ranges of buffer j: [(start, end, nonzero, what, warm-up's writer, window 1's first event,
    verdict)]"""
    role = c.role[j]
    out = []
    if role == "tables" or not arr.any():
        return out
    states_ok = fills_cover(c, j) if role == "states" else None
    for s, e, cnt in nonzero_ranges(arr):
        what = "leftover"
        for lo, hi, w in c.made.get(j, []):
            if lo <= s and e <= hi:
                what = w
        first, wr, rd, wfirst = w1_order(c, j, s, e)
        if what == "input":
            verdict = "the pass's own upload: the port's input code writes it before the pass"
        elif what == "hop":
            verdict = "the pass's hop in: the port carries it from the card before"
        elif role == "states":
            cov, bad = states_ok
            verdict = ("zeroed by the pass's fill_kernel before any read" if cov and not bad else
                       f"NOT covered by the fills (whole buffer: {cov}; read before a fill: {bad})")
        elif wr is None and rd is None:
            verdict = "never touched by the pass"
        elif wfirst:
            verdict = f"written by the pass before any read ({wr.split(' (')[0]})"
        else:
            verdict = f"READ first ({rd})"
        out.append((s, e, cnt, what, warm_writer(c, j, s, e), first, verdict))
    return out


def reads_check(c):
    """def-before-use over window 1 in the compute buffer and the pool: every pointer a launch reads, and every copy's
    source, must point at bytes window 1 wrote before it (the same address as an earlier write: a tensor its producer
    wrote; or inside an earlier copy's or fill's bytes, or the pass's own uploads and hop), or into a tensor an earlier
    write began below it (a view: the nearest write below, at most NEAR) -> (exact, views, [uncovered])"""
    scratch = {j for j, r in enumerate(c.role) if r in ("compute", "pool", "new")}
    wptr = collections.defaultdict(set)                     # buffer -> pointers written so far
    spans = collections.defaultdict(list)                   # buffer -> [(lo, hi)] bytes written so far
    for j, lst in c.made.items():
        spans[j] += [(lo, hi) for lo, hi, _ in lst]
    exact = views = 0
    bad = []

    def covered(b, o):
        nonlocal exact, views
        if o in wptr[b] or any(lo <= o < hi for lo, hi in spans[b]):
            exact += 1
            return True
        below = [w for w in wptr[b] if o - NEAR <= w < o]
        if below:
            views += 1
            return True
        return False

    for x in c.ev:
        if x[0] < c.t_first:
            continue
        if x[1] == "L":
            for p, b, o, *_ in x[5]:
                if b in scratch and not is_write(x[3], p) and not covered(b, o):
                    bad.append(f"L{x[2]} {x[3]} {p}=b{b}+{o:#x}")
            for p, b, o, *_ in x[5]:
                if is_write(x[3], p):
                    wptr[b].add(o)
        else:
            d, sr = x[4], x[5]
            if sr is not None and sr[0] in scratch and not covered(sr[0], sr[1]):
                bad.append(f"{x[2]} {x[3]} B from b{sr[0]}+{sr[1]:#x}")
            if d is not None:
                n = x[3]
                if x[2] == "cudaMemcpy2DAsync" and len(x[6]) >= 5:
                    dp, w, h = int(x[6][1]), int(x[6][3]), int(x[6][4])
                    n = dp * (h - 1) + w
                spans[d[0]].append((d[1], d[1] + n))
                wptr[d[0]].add(d[1])
    return exact, views, bad


def warm_from_pinc(pinc):
    txt = open(pinc, encoding="utf-8").read()
    m = re.search(r"warm_passes:[^\n]*\n\s*dd ([0-9, ]+)", txt)
    if not m:
        raise SystemExit(f"{pinc}: no warm_passes (prompt_inputs.py --reply writes them)")
    v = [int(x) for x in m.group(1).split(",")]
    n = int(re.search(r"%define N_WARM (\d+)", txt).group(1))
    return [(v[2 * i], v[2 * i + 1]) for i in range(n)]


def cmd_map(a):
    import numpy as np
    run, table = a[0], a[1]
    cards = [int(x) for x in a[a.index("--cards") + 1].split(",")] if "--cards" in a else None
    outp = a[a.index("--out") + 1] if "--out" in a else None
    warm = warm_from_pinc(a[a.index("--pinc") + 1]) if "--pinc" in a else [(0, 2), (0, 2)]
    cs = load(run, table, cards)
    rows = []
    tot = collections.Counter()
    for k in sorted(cs):
        c = cs[k]
        print(f"== card {k}: window 1 at launch lines {c.first} to {c.last}")
        for j, (addr, n) in enumerate(c.regs):
            arr = np.fromfile(c.bufs[addr][1], dtype=np.uint8)
            if arr.size != n:
                raise SystemExit(f"{c.bufs[addr][1]}: {arr.size} bytes, the index says {n}")
            fills = [e for e in c.ev if e[1] == "C" and e[2].startswith("cudaMemset") and e[4] is not None
                     and e[4][0] == j and e[4][1] == 0 and e[3] >= n and e[0] < c.t_first]
            nz = int(np.count_nonzero(arr))
            role = c.role[j]
            extra = ""
            if role == "tables":
                img = tables_image(c.tab_rows, warm)
                same = img.size == n and bool((img == arr).all())
                extra = f", {c.tab_rows} rows, the warm-up's tables {warm}: {'equal' if same else 'DIFFERENT'}"
                tot["tables (made)"] += nz
            print(f"  b{j} {addr:#x} {n:>10} {role:8s} zeroed {len(fills)}x before the window, non-zero {nz}{extra}")
            for r in classify(c, j, arr):
                rows.append((k, f"{addr:#x}", role) + r)
                tot[f"{role} {r[3]}: {r[6].split(' (')[0]}"] += r[2]
        ex, vw, bad = reads_check(c)
        print(f"  window 1's reads in the compute buffer and the pool: {ex} of what it wrote before, {vw} views into "
              f"it, {len(bad)} of nothing it wrote" + "".join(f"\n    {b}" for b in bad[:20]))
        tot["reads of nothing the pass wrote (all cards)"] += len(bad)
        print()
    print("non-zero bytes of the dumps, by role and verdict (all cards):")
    for key, v in sorted(tot.items()):
        print(f"  {v:>10}  {key}")
    if outp:
        with open(outp, "w", encoding="utf-8") as fo:
            fo.write("card\tbuffer\trole\tstart\tend\tnonzero\twhat\twarm-up's last event\twindow 1's first event\t"
                     "verdict\n")
            for r in rows:
                fo.write("\t".join(str(x) for x in r[:3]) + f"\t{r[3]:#x}\t{r[4]:#x}\t" +
                         "\t".join(str(x) for x in r[5:]) + "\n")
        print(f"{len(rows)} non-zero ranges -> {outp}")


def cmd_inc(a):
    run, table, pinc, outp = a[0], a[1], a[2], a[3]
    cs = load(run, table)
    warm = warm_from_pinc(pinc)
    L = ["; the port's own start state (LA86): GENERATED by p106/tools/launch_census/start_state.py inc, do not edit",
         f"; from the census in {os.path.basename(os.path.normpath(run))}",
         "section .rodata", "align 8",
         f"%define FR_NCARD {len(cs)}",
         "fr_tabs:                                ; per card: the pool tables' buffer (its census address), rows"]
    for k in range(len(cs)):
        c = cs[k]
        if c.tab_rows is None:
            raise SystemExit(f"card {k}: no pool tables found in window 1")
        L.append(f"    dq {c.regs[c.tab_buf][0]:#x}, {c.tab_rows}")
    regs = [(k, addr, n, cs[k].role[j]) for k in sorted(cs) for j, (addr, n) in enumerate(cs[k].regs)]
    L += [f"%define FR_NREG {len(regs)}",
          "fr_regs:                                ; every window-1 buffer: card, census address, bytes"]
    L += [f"    dq {k}, {addr:#x}, {n}             ; {role}" for k, addr, n, role in regs]
    L += [f"%define FR_NWARM {len(warm)}",
          "fr_warm:                                ; the server's warm-up passes: first position, tokens",
          "    dd " + ", ".join(f"{s}, {n}" for s, n in warm)]
    open(outp, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"{outp}: {len(cs)} cards, {len(regs)} buffers, warm-up {warm}")


def cmd_check(a):
    import numpy as np
    run, table, img = a[0], a[1], a[2]
    cards = [int(x) for x in a[a.index("--cards") + 1].split(",")] if "--cards" in a else None
    cs = load(run, table, cards)
    bad, made, left, nleft = 0, 0, 0, 0
    for k in sorted(cs):
        c = cs[k]
        for j, (addr, n) in enumerate(c.regs):
            p = os.path.join(img, f"c{k}_{j}.bin")
            if not os.path.exists(p):
                print(f"card {k} b{j}: no image {p}")
                bad += 1
                continue
            mine = np.fromfile(p, dtype=np.uint8)[:n]
            want = np.fromfile(c.bufs[addr][1], dtype=np.uint8)
            if mine.size != n or want.size != n:
                print(f"card {k} b{j}: {mine.size} / {want.size} bytes, want {n}")
                bad += 1
                continue
            diff = mine != want
            nd = int(np.count_nonzero(diff))
            role = c.role[j]
            made += n - nd
            if nd == 0:
                print(f"card {k} b{j} {addr:#x} {role:8s} {n:>10} bytes: all the dump's")
                continue
            strict = role in ("tables", "fixup", "new", "other")
            wrong = int(np.count_nonzero(diff & (mine != 0)))
            if strict or wrong:
                print(f"card {k} b{j} {addr:#x} {role:8s} {n:>10} bytes: {nd} differ, {wrong} of them non-zero in "
                      f"the port's ({'must all be the dump' if strict else 'a leftover is zero in the port'}); "
                      f"first at {int(np.flatnonzero(diff)[0]):#x}")
                bad += 1
                continue
            rr = nonzero_ranges(diff.astype(np.uint8))
            left += nd
            nleft += len(rr)
            print(f"card {k} b{j} {addr:#x} {role:8s} {n:>10} bytes: the dump's but for {nd} leftover bytes "
                  f"({len(rr)} ranges), zero in the port's")
    print(f"== {made} bytes the dump's; {left} leftover bytes in {nleft} ranges (the dump non-zero, the port zero); "
          f"{bad} buffers wrong")
    return 1 if bad else 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("map", "inc", "check"):
        raise SystemExit(__doc__)
    cmd = sys.argv[1]
    a = sys.argv[2:]
    if cmd == "map":
        cmd_map(a)
    elif cmd == "inc":
        cmd_inc(a)
    else:
        sys.exit(cmd_check(a))


if __name__ == "__main__":
    main()
