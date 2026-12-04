#!/usr/bin/env python3
"""Read gp10x_chat's timeline (LA99; a build with CHAT_DEFS=-DTIMELINE writes timeline.bin after the reply) and say
where a pass's time goes, card by card.

  python3 -I p106/tools/speed/timeline.py timeline.bin [--pass N ...] [--launches]

timeline.bin: "TL99", u32 count, then the TSC and CLOCK_MONOTONIC (ns) read at the first pass and at the end
(u64 each), then per stamp u64 TSC, u32 event, u32 argument. The events (gen_chat.py's LA99 block):
  1 pass start   2 its inputs made   3 card start   4 its list loaded   5 an input written   6 the hop in written
  7 launch start   8 its QMD written   9 its launch pushed   10 flush: submit   11 flush: the wait done
  12 another operation (a copy, a fill)   13 a segment of launches submitted   19 an operation done
  14 the card's last flush done
  15 the hop out read   16 the token read   17 card end   18 pass end
Prints, for each pass asked (default: the prompt's second pass and the reply's fifth), each card's time split into
its parts, then the same parts summed over the prompt's passes and over the reply's, per pass.
"""
import struct
import sys

PARTS = ["list", "inputs", "hop in", "build: QMD", "build: rest", "flush: submit to idle", "copies", "loop",
         "last flush", "hop out", "token", "other"]


def load(path):
    b = open(path, "rb").read()
    magic, n, t0, n0, t1, n1 = struct.unpack_from("<4sIQQQQ", b, 0)
    if magic != b"TL99":
        raise SystemExit("not a timeline: " + path)
    ev = list(struct.iter_unpack("<QII", b[40:40 + 16 * n]))
    k = (n1 - n0) / (t1 - t0)                   # ns a tick
    # events 20 and 21 (an -DEXPERIMENTS build's profile) carry the card's ns and the kernel's index, not a TSC
    return [((t - t0) * k / 1000.0 if e not in (20, 21) else t, e, a) for t, e, a in ev], (t1 - t0) / ((n1 - n0) / 1e9)


def passes(ev):
    """[(pass number, [stamps])], each from its event 1 to its event 18"""
    out, cur = [], None
    for s in ev:
        if s[1] == 1:
            cur = (s[2], [s])
        elif cur is not None:
            cur[1].append(s)
            if s[1] == 18:
                out.append(cur)
                cur = None
    return out


def card_parts(st):
    """one card's stamps (from its 3 to its 17) -> {part: µs}, counts"""
    p = {k: 0.0 for k in PARTS}
    c = {"launches": 0, "flushes": 0, "copies": 0, "inputs": 0}
    for i in range(len(st) - 1):
        (t0, e0, _), (t1, e1, _) = st[i], st[i + 1]
        d = t1 - t0
        nxt = st[i + 2][1] if i + 2 < len(st) else None
        if (e0, e1) == (3, 4):
            q = "list"
        elif e1 == 5:
            q = "inputs"
            c["inputs"] += 1
        elif e1 == 6:
            q = "hop in"
        elif (e0, e1) == (7, 8):
            q = "build: QMD"
            c["launches"] += 1
        elif (e0, e1) == (8, 9):
            q = "build: rest"
        elif (e0, e1) == (10, 11):
            q = "last flush" if nxt == 14 else "flush: submit to idle"
            c["flushes"] += 1
        elif (e0, e1) == (12, 19):
            q = "copies"
            c["copies"] += 1
        elif e1 in (15,):
            q = "hop out"
        elif e1 == 16:
            q = "token"
        elif e0 in (6, 9, 13, 19, 11) and e1 in (7, 10, 12, 13, 19):
            q = "loop"
        else:
            q = "other"
        p[q] += d
    return p, c


def split_cards(stamps):
    cards, cur = [], None
    head = []
    for s in stamps:
        if s[1] == 3:
            cur = [s]
        elif cur is not None:
            cur.append(s)
            if s[1] == 17:
                cards.append((s[2], cur))
                cur = None
        else:
            head.append(s)
    return head, cards


def fmt(x):
    return "%.2f" % (x / 1000.0)


def show_pass(num, stamps):
    head, cards = split_cards(stamps)
    t_in = 0.0
    for (t0, e0, a0), (t1, e1, a1) in zip(head, head[1:]):
        if e0 == 1 and e1 == 2:
            t_in = t1 - t0
    total = stamps[-1][0] - stamps[0][0]
    print(f"\npass {num}: {fmt(total)} ms; its inputs made {fmt(t_in)} ms")
    print("| card | ms | " + " | ".join(PARTS) + " | launches | flushes | copies | inputs |")
    print("|---" * (len(PARTS) + 6) + "|")
    tot = {k: 0.0 for k in PARTS}
    for k, st in cards:
        p, c = card_parts(st)
        for q in PARTS:
            tot[q] += p[q]
        print(f"| {k} | {fmt(st[-1][0] - st[0][0])} | " + " | ".join(fmt(p[q]) for q in PARTS)
              + f" | {c['launches']} | {c['flushes']} | {c['copies']} | {c['inputs']} |")
    print("| all | " + fmt(sum(st[-1][0] - st[0][0] for _, st in cards)) + " | "
          + " | ".join(fmt(tot[q]) for q in PARTS) + " | | | | |")


def summary(name, ps):
    if not ps:
        return
    tot = {k: 0.0 for k in PARTS}
    whole = 0.0
    t_in = 0.0
    for num, stamps in ps:
        whole += stamps[-1][0] - stamps[0][0]
        head, cards = split_cards(stamps)
        for (t0, e0, a0), (t1, e1, a1) in zip(head, head[1:]):
            if e0 == 1 and e1 == 2:
                t_in += t1 - t0
        for k, st in cards:
            p, c = card_parts(st)
            for q in PARTS:
                tot[q] += p[q]
    n = len(ps)
    print(f"\n{name}: {n} passes, {fmt(whole / n)} ms a pass; inputs made {fmt(t_in / n)} ms a pass; per pass, nine cards:")
    for q in PARTS:
        print(f"  {q:24s} {fmt(tot[q] / n):>9s} ms")


def profile(num, stamps):
    """a profiled pass (LA99X p): each card's launches by their end on the card (its own ns clock): the time from one
    launch's end to the next's (the kernel, with the launch before it), the slowest, and how the times spread"""
    card, ends, kix = None, {}, {}
    per = {}
    for t, e, a in stamps:
        if e == 17:
            card = a
        elif e == 20:
            per.setdefault(card, {})[a] = t
        elif e == 21:
            kix.setdefault(card, {})[a] = t
    if not per:
        return
    print(f"\npass {num}, the profile: each launch's end on its card (ns clock), time from the launch before")
    allg = []
    for c in sorted(per):
        ops = sorted(per[c])
        gaps = [(per[c][o] - per[c][p]) / 1000.0 for p, o in zip(ops, ops[1:]) if o == p + 1]
        if not gaps:
            continue
        allg += gaps
        g = sorted(gaps)
        top = sorted(((per[c][o] - per[c][p]) / 1000.0, o, kix.get(c, {}).get(o)) for p, o in zip(ops, ops[1:]) if o == p + 1)[-6:]
        print(f"  card {c}: {len(ops)} launches, first to last end {(per[c][ops[-1]] - per[c][ops[0]]) / 1000.0:.1f} us; "
              f"gaps: min {g[0]:.1f}, median {g[len(g) // 2]:.1f}, sum {sum(g):.1f} us; slowest (us, op, kernel): "
              + ", ".join(f"{d:.1f} #{o} k{k}" for d, o, k in reversed(top)))
    g = sorted(allg)
    for lim in (5, 6, 7, 8, 10, 15, 20, 50, 100):
        n = sum(1 for x in g if x < lim)
        print(f"  under {lim:3d} us: {n:5d} of {len(g)} launches, {sum(x for x in g if x < lim) / 1000.0:.2f} ms")


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    ev, hz = load(a[0])
    want = [int(a[i + 1]) for i in range(len(a)) if a[i] == "--pass"]
    ps = passes(ev)
    print(f"{len(ev)} stamps, {len(ps)} passes, TSC {hz / 1e6:.1f} MHz")
    n_prompt = sum(1 for num, st in ps if any(e == 16 for _, e, _ in st)) and \
        min(num for num, st in ps if any(e == 16 for _, e, _ in st)) + 1
    if not want:
        want = [1, n_prompt + 4]
    for num, st in ps:
        if num in want:
            show_pass(num, st)
    summary("the prompt", [(num, st) for num, st in ps if num < n_prompt])
    summary("the reply", [(num, st) for num, st in ps if num >= n_prompt])
    for num, st in ps:
        if any(e == 20 for _, e, _ in st):
            profile(num, st)
    if "--launches" in a:
        for num, st in ps:
            if num in want:
                print(f"\npass {num}, card 0's first 40 stamps (µs from the card's start):")
                head, cards = split_cards(st)
                c0 = cards[0][1]
                for t, e, x in c0[:40]:
                    print(f"  {t - c0[0][0]:10.1f}  {e:3d}  {x}")


main()
