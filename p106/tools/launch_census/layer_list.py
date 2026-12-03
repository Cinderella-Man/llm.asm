#!/usr/bin/env python3
"""The window of a snapshot census (launch_log.c with SNAP_DIR) as the port's launch list (LA55's layer replay): every
launch on the snapshot's card between its "before" and "after" dumps, in order, with its kernel, grid, block, shared
memory and parameter block, every pointer in the block resolved to one of the dumped buffers (or the card's weights,
which the port loads from the file at Miner Llama's offsets) and an offset in it; the copies and fills on the card in
the same span, in their place; and before each launch with a peek (SNAP_PEEK: bytes cuBLAS wrote outside the census)
the load of those bytes. Writes a NASM include the port's gp10x_layer_test.asm reads, and per cubin the kernels it
needs (for gen_module.py --only).

  layer_list.py <launches.tsv> <allocs.tsv> <kernel_named.tsv> <snap dir> --cubins <dir> --out <dir> [--card 0]
                [--max-bytes 1073741824] [--copy2d <dpitch>,<spitch>,<width>,<height>] [--prefix ll]

--prefix names the include's symbols (<prefix>_ops ...) and defines (<PREFIX>_NOPS ...), so a program can hold the
lists of several cards (the chained replay of a pass); the modules are named by their cubin (llmod_<n> for
llama-server.<n>), the same in every list. The include also gives the hop's buffers around the window and the byte
count it carries, and the copies from the card to the host right after the window (card 8's results).

With --tensors (the model's tensor table, census_tensors.py's layout for --split), each peek also gets a router check
(QUEUES LA56): before the peek, the same layer's shared-expert gate launch (mul_mat_vec_f, the next one in the window)
run again with the router's own weights (blk.<n>.ffn_gate_inp, 512 rows) into the test's scratch buffer, which the
test writes to router_<line>.bin next to the snapshot's peek of that line, so the port's product can be compared with
cuBLAS's logits.

With --own-router as well, the router check is the router itself: its output goes into the buffer the peek would
fill (the top-k's input), and the peek is left out, so no byte of the replay comes from cuBLAS (QUEUES LA56).

With --cublas-router instead (the router's drift): where cuBLAS computed the router (passes of 4 tokens and more:
cublasSgemm), the port's router_sgemm_tn (kernels_src/router_sgemm.cu, cuBLAS's own summation order, bit for bit; its
cubin llmasm_router.sm_61.cubin in the --cubins folder) writes the buffer the peek would fill, in the order cuBLAS
takes for the pass's tokens (CUBLAS_ORDERS, measured up to 512 tokens; the tokens are the top-k's row count); where
Miner Llama computed it with its own mul_mat_vec_f (1 to 3 tokens: one block an expert, the launch just before the
peek), the peek is only left out, as that launch is in the list. The router's input is the shared-expert gate's: its
second operand, or from 9 tokens on its first (ggml runs the transposed vector product, the gate's weights second).

A 2-D copy (cudaMemcpy2DAsync) is replayed row by row with the pitches, width and height the logger recorded after
its usual columns; a log from before the logger recorded them needs --copy2d, which gives them for every 2-D copy of
the window (the replay's comparison then shows whether they were right).

A pointer is relocated as census_replay.py does it: every pointer-typed parameter, and inside struct parameters each
8-byte-aligned word that lands in a buffer. A pointer-typed parameter outside every buffer (and not 0), a host-to-card
copy inside the window (its bytes are not in the snapshot) or a kernel no cubin holds is reported, and the tool
exits 1.
"""
import bisect
import collections
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sm61"))
from census_params import fields  # noqa: E402
from census_table import norm  # noqa: E402
from elf_text import sections  # noqa: E402

USER_LO, USER_HI = 0x100000000, 0x800000000000
# cublasSgemm's summation order for Flash-Next's router (512 x n x 2,560) by the tokens n, router_sgemm_tn's order
# argument (cuBLAS 12.9.2 on a P106, measured by tools/cublas_probe/router_sweep.cu, docs/router_order.md)
CUBLAS_ORDERS = ((4, 0), (63, 1), (384, 2), (512, 3))


def cublas_order(n):
    for top, order in CUBLAS_ORDERS:
        if n <= top:
            return order
    return None


def main():
    log, alog, table, snap = sys.argv[1:5]
    a = sys.argv[5:]
    cdir = a[a.index("--cubins") + 1]
    out = a[a.index("--out") + 1]
    card = int(a[a.index("--card") + 1]) if "--card" in a else 0
    maxb = int(a[a.index("--max-bytes") + 1]) if "--max-bytes" in a else 1 << 30
    c2d = [int(x) for x in a[a.index("--copy2d") + 1].split(",")] if "--copy2d" in a else None
    px = a[a.index("--prefix") + 1] if "--prefix" in a else "ll"
    # --window <n>: the snapshot's n-th window (launch_log.c's SNAP_FIRSTS<n>: dumps named before<n> and after<n>)
    win = a[a.index("--window") + 1] if "--window" in a else "1"
    w_before, w_after = ("before", "after") if win == "1" else ("before" + win, "after" + win)
    PX = px.upper()
    lay_names = {}
    if "--tensors" in a:
        import census_tensors
        tens = census_tensors.read_tensors(a[a.index("--tensors") + 1])
        split = [int(x) for x in (a[a.index("--split") + 1] if "--split" in a else "6,6,6,6,5,6,5,6,3").split(",")]
        lay = census_tensors.layout(tens, split)
        lay_names = {off: n for off, _, n in lay.get(card, [])}
        lay_offs = {n: off for off, _, n in lay.get(card, [])}
        lay_dims = {n: tens[n]["dims"] for n in tens}
    os.makedirs(out, exist_ok=True)
    # the snapshot's files
    before, after, peeks = {}, {}, {}
    lines = []
    for ln in open(os.path.join(snap, "index.tsv"), encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 7 and int(f[6]) != card:
            continue                                    # another card's snapshot of the same run
        what, line, addr, n, name, ok = f[0], int(f[1]), int(f[2], 16), int(f[3]), f[4], f[5]
        if re.fullmatch(r"(before|after)[0-9]*", what) and what not in (w_before, w_after):
            continue                                    # the other window's dumps
        if ok != "ok":
            raise SystemExit(f"{name}: {ok}")
        what = {w_before: "before", w_after: "after"}.get(what, what)
        lines.append((what, line))
        if what == "before":
            before[addr] = (n, name)
        elif what == "after":
            after[addr] = (n, name)
        elif what == "peek":
            peeks[line] = (addr, n, name)
    first = min(line for w, line in lines if w == "before")
    last = max(line for w, line in lines if w == "after")
    if set(before) != set(after) or any(before[k][0] != after[k][0] for k in before):
        raise SystemExit("the before and after dumps are not the same buffers")
    regs = sorted((addr, n) for addr, (n, _) in before.items())
    starts = [r[0] for r in regs]
    # the card's weights: of its allocations over the snapshot's limit (not dumped: the model's weights, on card 8 also
    # the MTP draft's), the one the window's pointer parameters fall in most
    bigs = []
    for ln in open(alog, encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 6 and f[2] in ("cudaMalloc", "cuMemAlloc") and f[5] == "0" and int(f[1]) == card \
                and int(f[4]) > maxb:
            bigs.append((int(f[3], 16), int(f[4])))
    kern0 = {}
    for ln in open(table, encoding="utf-8", errors="replace"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 4:
            kern0.setdefault(norm(f[1]), fields(f[3]))
    hits = collections.Counter()
    for i, ln in enumerate(open(log, encoding="utf-8", errors="replace"), 1):
        if i < first:
            continue
        if i > last:
            break
        f = ln.rstrip("\n").split("\t")
        if len(f) < 9 or int(f[1]) != card:
            continue
        raw = bytes.fromhex(f[8])
        for fname, ty, o, sz in kern0.get(norm(f[3]), []):
            if "*" in ty and sz == 8 and o + 8 <= len(raw):
                v = struct.unpack("<Q", raw[o:o + 8])[0]
                for b, n in bigs:
                    if b <= v < b + n:
                        hits[(b, n)] += 1
    wbase, wsize = max(hits, key=hits.get) if hits else (max(bigs, key=lambda x: x[1]) if bigs else (0, 0))
    others = [(b, n) for b, n in bigs if (b, n) != (wbase, wsize) and hits[(b, n)]]

    def where(v):
        j = bisect.bisect_right(starts, v) - 1
        if j >= 0 and v < regs[j][0] + regs[j][1]:
            return j, v - regs[j][0]
        if wbase <= v < wbase + wsize:
            return -1, v - wbase
        return None

    kern = {}
    for ln in open(table, encoding="utf-8", errors="replace"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 4:
            kern.setdefault(norm(f[1]), fields(f[3]))
    # the window's launches on the card (line numbers from 1); the hop's receive just before it and its send just after
    # it on the card (k_hop_mb_recv / _send: their buffer on the card, for a chained replay of the cards)
    ops, bad, skipped = [], [], []
    hops = {}
    t_first = t_last = None
    prev = None
    for i, ln in enumerate(open(log, encoding="utf-8", errors="replace"), 1):
        if i < first:
            f = ln.rstrip("\n").split("\t")
            if len(f) >= 9 and int(f[1]) == card:
                prev = f
            continue
        if i > last:
            f = ln.rstrip("\n").split("\t")
            if len(f) >= 9 and int(f[1]) == card and "keepalive" not in f[3]:
                if "k_hop_mb_send" in f[3]:
                    hops["out"] = f
                break
            continue
        f = ln.rstrip("\n").split("\t")
        if len(f) < 9 or int(f[1]) != card:
            continue
        t = int(f[0])
        t_first = t if t_first is None else t_first
        t_last = t
        raw, name = bytes.fromhex(f[8]), f[3]
        if "keepalive" in name:
            skipped.append(f"line {i}: {name[:40]} (Miner Llama's clock keep-alive, on its own stream)")
            continue
        if "k_hop_mb_send" in name:                 # a window that ends at the hop's send (launch_log.c SNAP_ENDS):
            hops["out"] = f                         # the hop out, which the replay carries itself
            skipped.append(f"line {i}: {name[:40]} (the hop's send: carried by the replay)")
            continue
        rel, blank = [], bytearray(raw)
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
                hit = where(v)
                if hit is None:
                    if typed:
                        bad.append(f"line {i} {name[:60]} parameter {fname} at {w}: {v:#x} in no buffer")
                    continue
                rel.append((w, hit[0], hit[1]))
                blank[w:w + 8] = bytes(8)
        if norm(name) not in kern:
            bad.append(f"line {i}: {name[:80]} has no parameter layout")
        if i in peeks:
            paddr, pn, pname = peeks[i]
            hit = where(paddr)
            if hit is None:
                bad.append(f"peek at line {i}: {paddr:#x} in no buffer")
            else:
                ops.append((t - 1, "peek", (hit[0], hit[1], pn, pname)))
        gx, gy, gz = (int(x) for x in f[4].split(","))
        bx, by, bz = (int(x) for x in f[5].split(","))
        ops.append((t, "launch", (i, name, (gx, gy, gz), (bx, by, bz), int(f[6]), bytes(blank), rel)))
    # the copies and fills in the window that touch the card's buffers
    for ln in open(alog, encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 8 or not (f[2].startswith("cudaMemcpy") or f[2].startswith("cudaMemset")):
            continue
        t = int(f[0])
        if not (t_first < t < t_last):
            continue
        dst, n = int(f[3], 16), int(f[4])
        d = where(dst)
        if f[2].startswith("cudaMemset"):
            if d is not None:
                ops.append((t, "fill", (d[0], d[1], n, int(f[7]) & 0xff)))
            continue
        s = where(int(f[6], 16))
        if d is None:
            continue                                    # out of the card: changes none of its buffers
        if s is None:
            bad.append(f"copy at {t}: {n} bytes from {int(f[6], 16):#x} (not a buffer of the card) into the card")
            continue
        if f[2] == "cudaMemcpy2DAsync":
            pw = [int(x) for x in f[8:12]] if len(f) >= 12 else c2d
            if pw is None:
                bad.append(f"2-D copy at {t}: the log has no pitches (give --copy2d)")
                continue
            dp, sp, w, h = pw
            if w * h != n:
                bad.append(f"2-D copy at {t}: {w} x {h} is not its {n} bytes")
                continue
            ops.append((t, "copy2d", (d[0], d[1], s[0], s[1], n, dp, sp, w, h)))
            continue
        ops.append((t, "copy", (d[0], d[1], s[0], s[1], n)))
    ops.sort(key=lambda o: o[0])
    if prev is not None and "k_hop_mb_recv" in prev[3]:
        hops["in"] = prev
    for side, f in list(hops.items()):              # the hop's buffer word on the card (8-byte words of its block)
        raw = bytes.fromhex(f[8])
        nbytes = struct.unpack("<Q", raw[48:56])[0] if len(raw) >= 56 else 0     # hop_mb_args.nbytes
        for w in range(0, len(raw) - 7, 8):
            hit = where(struct.unpack("<Q", raw[w:w + 8])[0])
            if hit is not None and hit[0] >= 0:
                hops[side] = (w, hit[0], hit[1], nbytes)
                break
        else:
            hops[side] = None
    # the card's results: its copies to the host after the window, until its next launch
    results = []
    t_next = None
    for i, ln in enumerate(open(log, encoding="utf-8", errors="replace"), 1):
        if i <= last:
            continue
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 9 and int(f[1]) == card and "keepalive" not in f[3]:
            t_next = int(f[0])
            break
    for ln in open(alog, encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 8 or not f[2].startswith("cudaMemcpy") or f[7] != "2":
            continue
        t = int(f[0])
        if t_last < t and (t_next is None or t < t_next):
            hit = where(int(f[6], 16))
            if hit is not None and hit[0] >= 0:
                results.append((hit[0], hit[1], int(f[4])))
    # the router checks: before each peek, the next mul_mat_vec_f launch with the router's weights
    own = "--own-router" in a
    cub = "--cublas-router" in a
    if lay_names:
        extra, drop = [], set()
        for k, (t, kind, x) in enumerate(ops):
            if kind != "peek":
                continue
            nxt = next((o for o in ops[k + 1:] if o[1] == "launch" and "mul_mat_vec_f" in o[2][1]), None)
            if nxt is None:
                bad.append(f"peek at {t}: no mul_mat_vec_f launch after it for the router check")
                continue
            line, name, g, b, smem, blob, rel = nxt[2]
            rx = {w: (r, d) for w, r, d in rel}
            shexp = lay_names.get(rx.get(0, (0, -1))[1]) if rx.get(0, (0,))[0] == -1 else None
            xsrc = 8                                    # the operand that holds the activations
            if cub and not re.match(r"blk\.\d+\.ffn_gate_inp_shexp\.weight$", shexp or ""):
                shexp = lay_names.get(rx.get(8, (0, -1))[1]) if rx.get(8, (0,))[0] == -1 else None
                xsrc = 0                                # from 9 tokens on: the transposed vector product
            m = re.match(r"blk\.(\d+)\.ffn_gate_inp_shexp\.weight$", shexp or "")
            if not m or xsrc not in rx:
                bad.append(f"peek at {t}: the mul_mat_vec_f after it is not a shared-expert gate ({shexp})")
                continue
            router = f"blk.{m.group(1)}.ffn_gate_inp.weight"
            ne0, ne1 = lay_dims[router][:2]
            nb = bytearray(blob)
            nb[128:132] = struct.pack("<I", ne0)                    # stride_row
            nb[136:140] = struct.pack("<I", ne1)                    # stride_col_dst: [512 experts, tokens]
            if cub:
                prev = next((o for o in reversed(ops[:k]) if o[1] == "launch"), None)
                prel = {w: (r, d) for w, r, d in prev[2][6]} if prev else {}
                if prev and "mul_mat_vec_f" in prev[2][1] and prel.get(0) == (-1, lay_offs[router]):
                    drop.add(k)                                 # Miner Llama's own router, in the list
                    continue
                tk = next((o for o in ops[k + 1:] if o[1] == "launch" and "topk_moe" in o[2][1]), None)
                ntok = struct.unpack("<i", tk[2][5][32:36])[0] if tk else 0    # the top-k's rows: the tokens
                mc = re.search(r"mul_mat_vec_fIffLi(\d+)E", name)
                order = cublas_order(ntok)
                if not tk or order is None or (xsrc == 8 and (not mc or int(mc.group(1)) != ntok)):
                    bad.append(f"peek at {t}: {ntok} tokens, no measured cuBLAS order or the gate's differ")
                    continue
                cblob = bytes(24) + struct.pack("<iiii", ne1, ntok, ne0, order)   # W, x, C, m, n, k, order
                nrel = [(0, -1, lay_offs[router]), (8, rx[xsrc][0], rx[xsrc][1]), (16, x[0], x[1])]
                grid = (ne1 + 15) // 16 if order == 0 else (ne1 * ntok + 255) // 256
                extra.append((t - 2, "launch", (line, "router_sgemm_tn", (grid, 1, 1), (256, 1, 1), 0, cblob, nrel)))
                drop.add(k)
            elif own:
                nrel = [(0, -1, lay_offs[router]), (8, rx[8][0], rx[8][1]), (104, x[0], x[1])]
                extra.append((t - 2, "launch", (line, name, (ne1, 1, 1), b, smem, bytes(nb), nrel)))
                drop.add(k)
            else:
                nrel = [(0, -1, lay_offs[router]), (8, rx[8][0], rx[8][1]), (104, -2, 0)]
                extra.append((t - 2, "router", (line, name, (ne1, 1, 1), b, smem, bytes(nb), nrel, x[3])))
        ops = sorted([o for k, o in enumerate(ops) if k not in drop] + extra, key=lambda o: o[0])
    # the kernels per cubin
    where_k = {}
    for fn in sorted(os.listdir(cdir)):
        if fn.endswith(".sm_61.cubin"):
            for n, _ in sections(open(os.path.join(cdir, fn), "rb").read()):
                if n.startswith(".text."):
                    where_k.setdefault(norm(n[6:]), (fn[: -len(".sm_61.cubin")], n[6:]))
    kidx, kerns, mods = {}, [], []
    for _, kind, x in ops:
        if kind not in ("launch", "router"):
            continue
        k = norm(x[1])
        if k in kidx:
            continue
        if k not in where_k:
            bad.append(f"no cubin holds {x[1][:80]}")
            kidx[k] = -1
            continue
        cub, exact = where_k[k]
        if cub not in mods:
            mods.append(cub)
        kidx[k] = len(kerns)
        kerns.append((mods.index(cub), exact))
    for m, cub in enumerate(mods):
        with open(os.path.join(out, f"kernels_{cub}.txt"), "w", encoding="utf-8") as fo:
            fo.write("\n".join(e for mi, e in kerns if mi == m) + "\n")
    with open(os.path.join(out, "modules.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(mods) + "\n")
    # the include
    L = ["; the layer replay's list: GENERATED by p106/tools/launch_census/layer_list.py, do not edit",
         f"; snapshot {os.path.basename(os.path.normpath(snap))}, card {card}, launch log lines {first} to {last}",
         f"%define LL_NREG {len(regs)}", f"%define LL_NMOD {len(mods)}", f"%define LL_NKERN {len(kerns)}",
         f"%define LL_NOPS {len(ops)}", f"%define LL_WBYTES {wsize}", f"%define LL_CARD {card}"]
    for side in ("in", "out"):
        h = hops.get(side)
        if h:
            L.append(f"%define LL_HOP{side.upper()}_REG {h[1]}    ; the hop's {side} buffer: word {h[0]} of its block")
            L.append(f"%define LL_HOP{side.upper()}_DELTA {h[2]}")
            L.append(f"%define LL_HOP{side.upper()}_BYTES {h[3]}")
    L.append(f"%define LL_NRESULT {len(results)}")
    modsym = [f"llmod_{re.sub(r'[^0-9A-Za-z]', '_', c.replace('llama-server.', ''))}" for c in mods]
    L += [f"extern {m}" for m in modsym]
    L += ["section .rodata", "align 8", "ll_mods:"] + [f"    dq {m}   ; {c}" for m, c in zip(modsym, mods)]
    L.append("ll_results:                             ; region, delta, bytes: the copies to the host after the window")
    L += [f"    dq {r}, {d}, {n}" for r, d, n in results]
    L.append("    dq 0, 0, 0")
    L.append("ll_kern:                                ; module, name")
    for i, (m, e) in enumerate(kerns):
        L.append(f"    dq {m}, ll_kname{i}")
    L.append("ll_reg:                                 ; bytes, the before and after files, the census address")
    for j, (addr, n) in enumerate(regs):
        L.append(f"    dq {n}, ll_rb{j}, ll_ra{j}, {addr:#x}")
    L.append("ll_ops:                                 ; 64 bytes each")
    blobs, rels, nrel = [], [], 0
    counts = collections.Counter()
    for o, (_, kind, x) in enumerate(ops):
        counts[kind] += 1
        if kind in ("launch", "router"):
            line, name, g, b, smem, blob, rel = x[:7]
            if kind == "router":
                L.append(f"    dd 5, {kidx[norm(name)]}, {g[0]}, {g[1]}, {g[2]}, {b[0]}, {b[1]}, {b[2]}, {smem}, "
                         f"{len(blob)}, {len(rel)}, {line}   ; the router check before the peek {x[7]}")
                L.append(f"    dq ll_blob{o}, ll_rel{o}")
                blobs.append((o, blob))
                rels.append((o, rel))
                continue
            L.append(f"    dd 0, {kidx[norm(name)]}, {g[0]}, {g[1]}, {g[2]}, {b[0]}, {b[1]}, {b[2]}, {smem}, {len(blob)}, "
                     f"{len(rel)}, {line}   ; {re.sub(r'^_Z[N]?[0-9]+', '', name)[:48]}")
            L.append(f"    dq ll_blob{o}, ll_rel{o}")
            blobs.append((o, blob))
            rels.append((o, rel))
            nrel += len(rel)
        elif kind == "copy":
            dr, dd, sr, sd, n = x
            L.append(f"    dd 1, 0, {dr}, {sr}, 0, 0, 0, 0")
            L.append(f"    dq {dd}, {sd}, {n}, 0")
        elif kind == "copy2d":
            dr, dd, sr, sd, n, dp, sp, w, h = x
            L.append(f"    dd 4, 0, {dr}, {sr}, {w}, {h}, {sp}, {dp}")
            L.append(f"    dq {dd}, {sd}, {n}, 0")
        elif kind == "fill":
            dr, dd, n, v = x
            L.append(f"    dd 3, {v}, {dr}, 0, 0, 0, 0, 0")
            L.append(f"    dq {dd}, 0, {n}, 0")
        else:
            dr, dd, n, pname = x
            L.append(f"    dd 2, 0, {dr}, 0, 0, 0, 0, 0")
            L.append(f"    dq {dd}, ll_peek{o}, {n}, 0")
    L.append("align 8")
    for o, rel in rels:
        L.append(f"ll_rel{o}:")
        L += [f"    dd {w}, {r}" + "\n" + f"    dq {d}" for w, r, d in rel]
    for o, blob in blobs:
        L += ["align 8", f"ll_blob{o}:"]
        for k in range(0, len(blob), 24):
            L.append("    db " + ", ".join(f"0x{c:02x}" for c in blob[k:k + 24]))
    for i, (m, e) in enumerate(kerns):
        L.append(f'll_kname{i}: db "{e}", 0')
    for j, (addr, n) in enumerate(regs):
        L.append(f'll_rb{j}: db "{before[addr][1]}", 0')
        L.append(f'll_ra{j}: db "{after[addr][1]}", 0')
    for o, (_, kind, x) in enumerate(ops):
        if kind == "peek":
            L.append(f'll_peek{o}: db "{x[3]}", 0')
        if kind == "router":
            L.append(f'll_router{o}: db "router_{x[7].split("_")[1]}.bin", 0')
    L.append("align 8")
    L.append("ll_rfiles:                              ; the router checks' output files, in order")
    L += [f"    dq ll_router{o}" for o, (_, kind, x) in enumerate(ops) if kind == "router"]
    L.append("    dq 0")
    L.append(f"%define LL_NROUTER {counts['router']}")
    text = "\n".join(L) + "\n"
    if px != "ll":
        text = re.sub(r"\bll_", px + "_", text)
        text = re.sub(r"\bLL_", PX + "_", text)
    with open(os.path.join(out, "layer_list.inc"), "w", encoding="utf-8") as fo:
        fo.write(text)
    with open(os.path.join(out, "modules_sym.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(f"{c} {m}" for c, m in zip(mods, modsym)) + "\n")
    for side in ("in", "out"):
        h = hops.get(side)
        print(f"hop {side}: " + (f"buffer {h[1]} + {h[2]}, {h[3]} bytes (word {h[0]} of the hop's block)" if h else "none"))
    print("results to the host after the window: " + (", ".join(f"buffer {r} + {d}, {n} bytes" for r, d, n in results) or "none"))
    print(f"window: launch log lines {first} to {last} on card {card}: {counts['launch']} launches, {counts['copy']} "
          f"copies, {counts['copy2d']} 2-D copies, {counts['fill']} fills, {counts['peek']} peeks, "
          f"{counts['router']} router checks; {nrel} pointers relocated; {len(regs)} buffers "
          f"({sum(n for _, n in regs) / 2 ** 20:.1f} MiB), weights {wsize / 2 ** 20:.1f} MiB at {wbase:#x}; "
          f"{len(kerns)} kernels from {len(mods)} cubins: {' '.join(mods)}")
    for k in skipped:
        print("  left out:", k)
    for b, n in others:
        bad.append(f"{hits[(b, n)]} pointers into a second big buffer ({n / 2 ** 20:.1f} MiB at {b:#x}), not loaded")
    for b in bad:
        print("  problem:", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
