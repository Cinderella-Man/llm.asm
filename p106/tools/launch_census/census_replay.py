#!/usr/bin/env python3
"""One pass of a census as a replay table (LA54): every launch with its kernel, grid, block, shared memory and
parameter block, and every pointer in the block resolved to a region and an offset in it, so the port can rebuild the
pass with its own buffers. Regions per card: the weights (each pointer named by tensor, from census_tensors.py's
layout), and the other buffers found as clusters of the addresses in pointer-typed parameters over the whole census
(gaps above 64 MiB split them), named by the kernel that uses them most. Inside struct parameters (argument blocks
such as the hop mailbox's) an 8-byte-aligned word is a pointer when it falls in one of those regions. A pointer-typed
parameter that falls in no region is reported, and the tool exits 1.

  census_replay.py <launches.tsv> <kernel_named.tsv> <tensors.tsv> --pass N [--out replay.tsv]
                   [--draft draft_tensors.tsv] [--draft-card 8] [--split 6,6,6,6,5,6,5,6,3] [--gap 3000]

--draft names the MTP draft file's weights too (its own buffer on --draft-card, census_tensors.draft_layout).
--allocs takes the regions from the census's allocation log (launch_log.c with ALLOC_LOG) instead of clusters: each
allocation live during the pass (cudaMalloc, the host allocations, each virtual-memory reservation of ggml-cuda's
pool; made before the pass ends, not freed before it starts) that a pointer falls in is a region with its true base
and size. (Logs from before the logger kept one clock restart it at the first launch: records before that point
count as made before every pass.)

Output columns: index, card, kernel, grid, block, shared memory, parameter bytes, relocations
("offset:region+delta" separated by spaces; a weight region's delta is "tensor+bytes"), and the block with every
relocated word zeroed (what stays the same whatever the port's addresses).
"""
import bisect
import collections
import re
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from census_params import fields  # noqa: E402
from census_table import norm  # noqa: E402
import census_tensors  # noqa: E402

USER_LO, USER_HI = 0x100000000, 0x800000000000      # where the driver puts device and mapped host addresses
GAP = 64 << 20


def main():
    log, table, tens = sys.argv[1:4]
    a = sys.argv[4:]
    want = int(a[a.index("--pass") + 1])
    gap = int(a[a.index("--gap") + 1]) if "--gap" in a else 3000
    split = [int(x) for x in (a[a.index("--split") + 1] if "--split" in a else "6,6,6,6,5,6,5,6,3").split(",")]
    tensors = {}
    for line in open(tens, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] != "shard":
            tensors[f[2]] = {"type": f[4], "dims": [int(x) for x in f[5].split(",")], "bytes": int(f[7])}
    lay = census_tensors.layout(tensors, split)
    dlay = census_tensors.draft_layout(census_tensors.read_tensors(a[a.index("--draft") + 1])) if "--draft" in a else []
    dcard = int(a[a.index("--draft-card") + 1]) if "--draft-card" in a else len(split) - 1
    kern = {}
    for line in open(table, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 4:
            kern.setdefault(norm(f[1]), fields(f[3]))
    rows, allwords, span = [], collections.defaultdict(collections.Counter), None
    users = collections.defaultdict(collections.Counter)
    k, last = 0, None
    for line in open(log, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        t = int(f[0])
        if last is not None and t - last > gap * 1000:
            k += 1
        last = t
        raw, card, name = bytes.fromhex(f[8]), int(f[1]), norm(f[3])
        words = []                                      # (offset, value, field, typed) of every candidate word
        for fname, ty, o, sz in kern.get(name, []):
            if "*" in ty and sz == 8:
                cands, typed = [o], True
            elif sz >= 8 and not re.match(r"(const )?(unsigned |signed )?(int|long|float|double|short|char|bool|"
                                          r"size_t|uint\d+_t|int\d+_t)$", ty):
                cands, typed = range((o + 7) // 8 * 8, o + sz - 7, 8), False
            else:
                cands, typed = [], False
            for w in cands:
                if w + 8 <= len(raw):
                    v = struct.unpack("<Q", raw[w:w + 8])[0]
                    if v and (typed or (USER_LO <= v < USER_HI and v & 3 == 0)):
                        words.append((w, v, fname, typed))
        for w, v, fname, typed in words:
            if typed:
                allwords[card][v] += 1
                users[(card, v)][re.sub(r"^_Z\d+", "", name)[:26]] += 1
        if k == want:
            rows.append((card, name, f[4], f[5], f[6], raw, words))
            span = (span[0] if span else t, t)
    if not rows:
        raise SystemExit(f"no pass {want} in the census")
    # regions per card: the weights from the layout, the rest clustered over the whole census
    regions = {}

    def fit(vals, wl):
        starts = {off: n for off, _, n in wl}
        total = wl[-1][0] + wl[-1][1] if wl else 0
        best = (0, 0)
        for base in {v - off for v in vals for off in list(starts)[:8]}:
            best = max(best, (sum(1 for v in vals if v - base in starts), base))
        return best[1], total, starts

    allocs = []                                         # (base, end, call, card): every allocation live during the pass
    if "--allocs" in a:
        live, prev, reset, mapped = {}, -1, False, []
        for line in open(a[a.index("--allocs") + 1], encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) < 6 or f[5] != "0":
                continue
            t = int(f[0])
            reset = reset or t < prev
            prev = t
            when = t if reset else -1                   # before the clock restarted: before every launch
            addr, size = int(f[3], 16), int(f[4])
            if f[2] == "cuMemMap":
                mapped.append((addr, addr + size))
            if f[2] == "cudaFree":
                if when < span[0]:
                    live.pop(addr, None)                # freed before the pass started
            elif f[2] in ("cudaMalloc", "cudaMallocManaged", "cudaMallocHost", "cudaHostAlloc", "cudaHostRegister",
                          "cuMemAlloc", "cuMemAddressReserve") and addr and when <= span[1]:
                live[addr] = (addr, addr + size, f[2], int(f[1]))
        # a pool reservation counts only as far as it is mapped (ggml-cuda maps it from its start as the pool grows)
        for k, (lo, hi, call, dev) in list(live.items()):
            if call == "cuMemAddressReserve":
                top = max([e for b, e in mapped if lo <= b < hi] or [lo])
                if top > lo:
                    live[k] = (lo, top, call, dev)
                else:
                    del live[k]
        allocs = sorted(live.values())
    for card in sorted(allwords):
        vals = sorted(allwords[card])
        wbase, total, starts = fit(vals, lay.get(card, []))
        regs = [("weights", wbase, wbase + total)]
        rest = [v for v in vals if not (wbase <= v < wbase + total)]
        dstarts = {}
        if dlay and card == dcard:
            dbase, dtotal, dstarts = fit(rest, dlay)
            regs.append(("draft", dbase, dbase + dtotal))
            rest = [v for v in rest if not (dbase <= v < dbase + dtotal)]
        clusters = []
        if allocs:                                      # the allocation each pointer falls in
            byalloc = collections.defaultdict(list)
            starts_a = [x[0] for x in allocs]
            for v in rest:
                j = bisect.bisect_right(starts_a, v) - 1
                if j >= 0 and v < allocs[j][1]:
                    byalloc[j].append(v)
            for j in sorted(byalloc):
                lo, hi, call, dev = allocs[j]
                top = collections.Counter(u for v in byalloc[j] for u in users[(card, v)]).most_common(1)[0][0]
                regs.append((f"r{len(regs) - 1}:{call}:{top}", lo, hi))
        else:
            for v in rest:
                if clusters and v - clusters[-1][-1] < GAP:
                    clusters[-1].append(v)
                else:
                    clusters.append([v])
        for i, c in enumerate(clusters):
            top = collections.Counter(u for v in c for u in users[(card, v)]).most_common(1)[0][0]
            regs.append((f"r{i}:{top}", c[0], c[-1] + 1))
        regions[card] = (regs, sorted(starts), starts, sorted(dstarts), dstarts)
    out, unres, nrel = [], 0, collections.Counter()
    for i, (card, name, grid, block, smem, raw, words) in enumerate(rows):
        regs, ks, starts, dks, dstarts = regions[card]
        rel, blank = [], bytearray(raw)
        for w, v, fname, typed in words:
            hit = next(((r, lo) for r, lo, hi in regs if lo <= v < hi), None)
            if hit is None:
                unres += typed                          # a struct word outside every region is data
                continue
            r, lo = hit
            if r in ("weights", "draft"):
                kk, st = (ks, starts) if r == "weights" else (dks, dstarts)
                o = v - lo
                j = bisect.bisect_right(kk, o) - 1
                delta = st[kk[j]] + ("" if o == kk[j] else f"+{o - kk[j]}")
            else:
                delta = str(v - lo)
            rel.append(f"{w}:{r.split(':')[0]}+{delta}")
            nrel[r if r in ("weights", "draft") else "other"] += 1
            nrel["struct"] += not typed
            blank[w:w + 8] = bytes(8)
        out.append(f"{i}\t{card}\t{name}\t{grid}\t{block}\t{smem}\t{len(raw)}\t{' '.join(rel)}\t{blank.hex()}")
    if "--out" in a:
        with open(a[a.index("--out") + 1], "w", encoding="utf-8") as fo:
            fo.write("index\tcard\tkernel\tgrid\tblock\tsmem\tparam_bytes\trelocations\tblock_zeroed\n")
            fo.write("\n".join(out) + "\n")
            fo.write("# regions per card (name: first kernel using it; base and end in the census run)\n")
            for card, (regs, *_) in sorted(regions.items()):
                for r, lo, hi in regs:
                    fo.write(f"# card {card}\t{r}\t{lo:#x}\t{hi - lo}\n")
    print(f"pass {want}: {len(rows)} launches on cards {sorted({r[0] for r in rows})}; pointers relocated: "
          f"{nrel['weights']} into the weights, {nrel['draft']} into the draft's, {nrel['other']} into the other regions ({nrel['struct']} of them words "
          f"inside struct parameters); pointer parameters in no region: {unres}")
    for card, (regs, *_) in sorted(regions.items()):
        print(f"  card {card}: " + ", ".join(f"{r} {(hi - lo) / 2 ** 20:.1f} MiB" for r, lo, hi in regs[:8])
              + (f" (+{len(regs) - 8} more)" if len(regs) > 8 else ""))
    sys.exit(1 if unres else 0)


if __name__ == "__main__":
    main()
