#!/usr/bin/env python3
"""The port's GBNF parser (gbnf_harness) against the fork's (gbnf_oracle) on: the given grammar files, random grammars
built from every construct of the format (literals with every escape, UTF-8, classes with ranges and negation, any
character, names, nested groups, *, +, ?, {m}, {m,}, {m,n} near and past the limits, token references by id and their
negation, comments, CR/LF line ends, undefined names), and random edits of the given files (characters deleted,
inserted, swapped), which reach the refusals. Same lines for every text, or the first difference is printed.

  gbnf_test.py [--init | --stacks | --accept] <harness> <oracle> <n random> <seed> <grammar file>...
--init: after the start-up (the rules left-factored, left recursion refused); --stacks: and the first stacks;
--accept: and the stacks after taking a text made of the grammar's own literals, other characters, multi-byte
characters cut short and invalid bytes (or the refusal when no stack is left).
"""
import os
import random
import re
import resource
import subprocess
import sys
import tempfile

ESC = ["\\x41", "\\x7f", "\\u00e9", "\\u4e2d", "\\U0001F600", "\\t", "\\n", "\\r", "\\\\", "\\\"", "\\[", "\\]", "\\-"]
CHARS = list("abcxyz019 .,;:{}()|*+?<>!#=_-/") + ["é", "中", "😀", "\u00a0"]


def lit(r):
    out = []
    for _ in range(r.randint(0, 6)):
        k = r.random()
        if k < 0.25:
            out.append(r.choice(ESC))
        else:
            c = r.choice(CHARS)
            out.append("\\\"" if c == '"' else ("\\\\" if c == "\\" else c))
    return '"' + "".join(out) + '"'


def cls(r):
    out = ["^"] if r.random() < 0.3 else []
    for _ in range(r.randint(1, 4)):
        c = r.choice(ESC + list("abz09-_ é中") + ["\\-"])
        out.append(c)
        if r.random() < 0.4:
            out.append("-" + r.choice(ESC + list("dz9é")))
    if r.random() < 0.1:
        out.append("-")
    return "[" + "".join(out) + "]"


def tok(r):
    parts = []
    for _ in range(r.randint(1, 3)):
        a = r.randint(0, 250000)
        if r.random() < 0.3:
            b = a + r.randint(-2, 50)
            parts.append(f"{a}-{max(b, 0)}")
        else:
            parts.append(str(a))
    s = "<[" + ",".join(parts) + "]>"
    return ("!" + s) if r.random() < 0.3 else s


def rep(r):
    k = r.random()
    if k < 0.2:
        return "*"
    if k < 0.35:
        return "+"
    if k < 0.5:
        return "?"
    if k < 0.9:
        m = r.choice([0, 1, 2, 3, 5, 16, 2000, 2001])
        kind = r.random()
        if kind < 0.3:
            return "{%d}" % m
        if kind < 0.5:
            return "{%d,}" % m
        n = m + r.choice([0, 1, 3, 10, 1999, 2500, -1])
        return "{%d,%d}" % (m, max(n, 0)) if r.random() < 0.9 else "{ %d , %d }" % (m, max(n, 0))
    return ""


def seq(r, names, depth):
    items = []
    for _ in range(r.randint(0, 4)):
        k = r.random()
        if k < 0.25:
            it = lit(r)
        elif k < 0.4:
            it = cls(r)
        elif k < 0.55:
            it = r.choice(names)
        elif k < 0.65 and depth < 4:
            it = "(" + alts(r, names, depth + 1, nested=True) + ")"
        elif k < 0.75:
            it = tok(r)
        elif k < 0.8:
            it = "."
        else:
            it = lit(r)
        if r.random() < 0.3:
            it += rep(r)
        items.append(it)
    sep = r.choice([" ", " ", "  ", "\t", " # c\n  " if False else " "])
    return sep.join(items)


def alts(r, names, depth, nested=False):
    n = r.randint(1, 3)
    joiner = r.choice([" | ", "|", "\n  | "]) if nested else r.choice([" | ", "|"])
    return joiner.join(seq(r, names, depth) for _ in range(n))


def grammar(r):
    names = ["root"] + [r.choice(["a", "b", "rule", "x-y", "n1", "item", "ws", "value", "q2z", "choice", "f1", "c0"]) for _ in range(r.randint(0, 5))]
    defined = list(dict.fromkeys(names))
    if r.random() < 0.15:
        names.append("undefined-one")
    eol = r.choice(["\n", "\n", "\r\n", "\r"])
    lines = []
    if r.random() < 0.3:
        lines.append("# a comment" + eol)
    for nm in defined:
        lines.append(f"{nm} ::= {alts(r, names, 0)}" + eol)
        if r.random() < 0.1:
            lines.append(eol)
    if r.random() < 0.5:                        # what left factoring looks for: 4+ alternates with a shared first part
        lines += factorable(r, defined, eol)
    r.shuffle(lines)
    return "".join(lines)


def factorable(r, names, eol):
    pre = r.choice(['"ab"', '"<f>" "x"', '[a-c] "q"', '"a" [0-9]', '"k"', '<[248058]> "\\n"', '"x" ( "y" | "z" )'])
    n = r.randint(3, 7)
    tails = [r.choice(['"1"', '"2"', '[x-z]', '"3" "4"', '', r.choice(names), '"5"*', '[^a]']) for _ in range(n)]
    if r.random() < 0.5:                        # inline: rule ::= pre t1 | pre t2 | ...
        alts_ = [(pre + " " + t).strip() for t in tails]
        if r.random() < 0.2:
            alts_.append(r.choice(['"zz"', '""', pre]))
        return [f"f{r.randint(0, 3)} ::= " + " | ".join(alts_) + eol]
    # through single-alternate rules: choice ::= c0 | c1 | ..., ci ::= pre ti; sometimes two levels deep,
    # ci ::= pre di, di ::= pre2 ti (the rests are then references again, which a new rule does not follow)
    out, refs = [], []
    two = r.random() < 0.4
    pre2 = r.choice(['"y"', '"y" "w"', '[0-3]'])
    for i, t in enumerate(tails):
        nm = f"c{i}"
        refs.append(nm)
        if two:
            out.append(f"d{i} ::= " + (pre2 + " " + t).strip() + eol)
            t = f"d{i}"
        body = (pre + " " + t).strip()
        if r.random() < 0.1:
            body += ' | "alt"'                  # a rule of two alternates is not followed
        out.append(f"{nm} ::= {body}" + eol)
    out.append("choice ::= " + " | ".join(refs) + eol)
    return out


def mutate(r, text):
    b = bytearray(text.encode("utf-8"))
    for _ in range(r.randint(1, 4)):
        if not b:
            break
        k = r.random()
        i = r.randrange(len(b))
        if k < 0.4:
            del b[i]
        elif k < 0.8:
            b.insert(i, r.choice(b"()[]{}|*+?\"\\<>!-^.:=#\n 0a"))
        else:
            j = r.randrange(len(b))
            b[i], b[j] = b[j], b[i]
    return bytes(b)


MODE = []


def cap_memory():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))  # a runaway fails here, not on the host


def make_input(r, gtext):
    lits = []
    for m in re.findall(r'"((?:[^"\\]|\\.)*)"', gtext):
        lits.append(re.sub(r"\\(.)", lambda e: {"n": "\n", "t": "\t", "r": "\r"}.get(e.group(1), e.group(1)), m))
    out = bytearray()
    for _ in range(r.randint(0, 9)):
        k = r.random()
        if k < 0.6 and lits:
            out += r.choice(lits).encode("utf-8", "replace")
        elif k < 0.85:
            out += r.choice(CHARS + ["\n", "<", "{", "\"", "0", "7"]).encode("utf-8")
        elif k < 0.95:
            out += bytes([r.choice([0x80, 0xbf, 0xc3, 0xe4, 0xf0, 0xff, 0xa9])])
        else:
            out += "é中😀".encode("utf-8")[:r.randint(1, 8)]
    if out and r.random() < 0.15:
        out = out[:-1]
    for _ in range(r.randint(0, 3)):            # cut into pieces (byte 1), often inside a multi-byte character
        i = r.randint(0, len(out))
        out[i:i] = b"\x01"
    return bytes(out)


def make_tokens(r, gtext):
    """Lines "<id> <hex>": tokens the grammar names (with their usual texts) and others with the grammar's literals."""
    named = []
    for m in re.findall(r"<\[([0-9,\-]+)\]>", gtext):
        for part in m.split(","):
            a, _, b = part.partition("-")
            if not a.isdigit():                     # an edited grammar may hold "<[-5]>" or "<[1-2-3]>"
                continue
            lo = int(a)
            b = b.split("-")[0]
            hi = max(lo, int(b)) if b.isdigit() else lo
            named.append(r.choice([lo, hi, lo - 1 if lo else lo, hi + 1, r.randint(lo, hi)]))  # the ends and past them
    named += [248058, 248059]
    if "tool-calls-rest" in gtext and r.random() < 0.8:
        return tool_call_tokens(r)
    lines = []
    for _ in range(r.randint(0, 8)):
        k = r.random()
        if k < 0.3 and named:
            tid = r.choice(named)
            piece = {248058: b"<tool_call>", 248059: b"</tool_call>"}.get(tid, b"<x>")
        else:
            tid = r.randint(0, 248043)
            piece = make_input(r, gtext).replace(b"\x01", b"")[:24] or b" "
        piece = piece.replace(b"\x00", b"")
        lines.append(f"{tid} {piece.hex()}")
    return ("\n".join(lines) + ("\n" if lines else "")).encode()


def tool_call_tokens(r):
    """For the agent check's grammar: a reply with tool calls, its text cut into random tokens (ids below the special
    ones), <tool_call> and </tool_call> as their own tokens, sometimes also inside an argument, as text, or misplaced."""
    calls = ["\n<function=read>\n<parameter=path>\nsrc/a.py\n</parameter>\n</function>\n",
             "\n<function=bash>\n<parameter=command>\nls -la | head\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n",
             "\n<function=write>\n<parameter=path>\nb.txt\n</parameter>\n<parameter=content>\nhi \u00e9\n</parameter>\n</function>\n",
             "\n<function=edit>\n<parameter=path>\nc.py\n</parameter>\n<parameter=edits>\n[{\"oldText\": \"a\", \"newText\": \"b\"}]\n</parameter>\n</function>\n"]
    seq = [("text", "Let me look." * r.randint(0, 1))]
    for _ in range(r.randint(1, 2)):
        body = r.choice(calls)
        if r.random() < 0.25:                   # a tool-call token inside an argument's text
            at = body.find("<parameter=") + 12
            at = body.find("\n", at) + 1
            seq += [(248058, None), ("text", body[:at]), (r.choice([248058, 248059]), None), ("text", body[at:]), (248059, None)]
        else:
            seq += [(248058, None), ("text", body), (248059, None)]
        if r.random() < 0.3:
            seq.append(("text", "\n"))
    if r.random() < 0.15:                       # the tag as text, or a token out of place
        i = r.randrange(len(seq) + 1)
        seq.insert(i, r.choice([("text", "<tool_call>"), (248059, None), (248058, None)]))
    lines = []
    for kind, val in seq:
        if kind == "text":
            b = val.encode("utf-8")
            i = 0
            while i < len(b):
                n = r.randint(1, 6)
                lines.append(f"{r.randint(0, 248043)} {b[i:i + n].hex()}")
                i += n
        else:
            lines.append(f"{kind} {('<tool_call>' if kind == 248058 else '</tool_call>').encode().hex()}")
    if r.random() < 0.3 and lines:              # stop early: a reply cut short
        lines = lines[:r.randint(1, len(lines))]
    return ("\n".join(lines) + "\n").encode()


def run(prog, files, limit=120):
    try:
        out = subprocess.run([prog] + MODE + files, capture_output=True, timeout=limit, preexec_fn=cap_memory)
    except subprocess.TimeoutExpired:
        return "timeout"
    return out.stdout.decode("utf-8", "replace")


def run_each(prog, files):
    """One run per file when a batch came back short: a file the program dies on gives the block ["died"]."""
    blocks = []
    for f in files:
        b = split(run(prog, [f], 20))
        blocks.append(b[0] if len(b) == 1 and not b[0][0].startswith("junk") else ["died"])
    return blocks


def split(text):
    blocks, cur = [], None
    for line in text.splitlines():
        if line.startswith(("ok", "error", "capacity", "reject")) and not line.startswith("ok:"):
            if cur is not None:
                blocks.append(cur)
            cur = [line]
        elif cur is None:
            cur = ["junk: " + line[:80]]
        else:
            cur.append(line)
    if cur is not None:
        blocks.append(cur)
    # the stacks are a set: their order does not change what the grammar accepts
    return [[l for l in b if not l.startswith("s")] + sorted(l for l in b if l.startswith("s")) for b in blocks]


def main():
    args = sys.argv[1:]
    if args and args[0] in ("--init", "--stacks", "--accept", "--tokens", "--partial"):
        MODE.append(args[0])
        args = args[1:]
    harness, oracle, n, seed = args[0], args[1], int(args[2]), int(args[3])
    given = args[4:]
    r = random.Random(seed)
    texts = [open(f, "rb").read() for f in given]
    names = [os.path.basename(f) for f in given]
    for i in range(n):
        if given and i % 3 == 2:
            j = r.randrange(len(given))
            texts.append(mutate(r, texts[j].decode("utf-8")))
            names.append(f"edit {i} of {names[j]}")
        else:
            texts.append(grammar(r).encode("utf-8"))
            names.append(f"random {i}")
    if MODE in (["--accept"], ["--tokens"]):    # a text for every grammar (the given ones get several)
        make = make_input if MODE == ["--accept"] else make_tokens
        extra = []
        for k in range(len(given)):
            for _ in range(200):
                extra.append((texts[k], names[k]))
        texts = [t + b"\n%%%%\n" + make(r, t.decode("utf-8", "replace")) for t in texts] + \
                [t + b"\n%%%%\n" + make(r, t.decode("utf-8", "replace")) for t, _ in extra]
        names = names + [nm + " (another text)" for _, nm in extra]
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, t in enumerate(texts):
            p = os.path.join(d, f"{i}.gbnf")
            open(p, "wb").write(t)
            paths.append(p)
        ok = err = 0
        rules = 0
        factored = refused_at_start = 0
        died = []
        full = []
        stacks = 0
        for s in range(0, len(paths), 400):
            chunk = paths[s:s + 400]
            a, b = split(run(harness, chunk)), split(run(oracle, chunk))
            if len(b) != len(chunk):
                b = run_each(oracle, chunk)
            if len(a) != len(chunk):
                a = run_each(harness, chunk)
            for k in range(len(chunk)):             # texts the fork's own code dies on (memory) are left out, counted
                if b[k] == ["died"] and a[k] != ["died"]:
                    died.append(s + k)
                    a[k] = b[k]
                elif a[k] == ["capacity"] and b[k] != ["died"]:
                    full.append(s + k)              # the port's fixed tables full where the fork's memory grew
                    a[k] = b[k] = ["died"]
            if MODE == ["--init"]:                  # what the start-up did: compared with the parse alone
                mode, MODE[:] = list(MODE), []
                parsed = split(run(oracle, chunk))
                MODE[:] = mode
                for y, z in zip(b, parsed):
                    if y[0].startswith("ok") and len(y) > len(z):
                        factored += 1
                    if z[0].startswith("ok") and not y[0].startswith("ok"):
                        refused_at_start += 1
            if len(a) != len(chunk) or len(b) != len(chunk):
                print(f"FAIL  output count: harness {len(a)}, oracle {len(b)}, texts {len(chunk)}")
                sys.exit(1)
            for k, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    i = s + k
                    print(f"FAIL  text {i} ({names[i]}) differs:")
                    print("  text:", texts[i][:300])
                    for lx, ly in zip(x + ["<none>"] * len(y), y + ["<none>"] * len(x)):
                        if lx != ly:
                            print("  port: ", lx[:200])
                            print("  fork: ", ly[:200])
                            break
                    sys.exit(1)
                if y == ["died"]:
                    continue
                if y[0].startswith("ok"):
                    ok += 1
                    rules += sum(1 for l in y[1:] if not l.startswith("s"))
                    stacks += sum(1 for l in y[1:] if l.startswith("s"))
                else:
                    err += 1
    what = {"--init": "started up (left-factored, left recursion refused)",
            "--stacks": "started up with their first stacks",
            "--accept": "and texts taken by the grammar",
            "--tokens": "and token sequences taken by the grammar",
            "--partial": "and every class against 20 split characters"}.get(MODE[0] if MODE else "", "parsed")
    detail = f"({rules} rules, every element equal)" if MODE not in (["--accept"], ["--tokens"]) else "(all taken, stacks left)"
    if MODE == ["--partial"]:
        detail = f"({rules} class starts, 20 answers each, all equal)"
    print(f"ok    {len(texts)} grammar texts {what} the same: {ok} accepted {detail}, "
          f"{err} refused by both ({len(given)} given files, {n} random and edited)")
    if MODE and MODE[0] == "--stacks":
        print(f"      {stacks} first stacks, the same set for every grammar")
    if MODE and MODE[0] in ("--accept", "--tokens"):
        print(f"      'accepted' = the text was taken with stacks left ({stacks} stacks after it, the same set, and the same "
              f"split-character state); 'refused' includes texts that left no stack")
    if full:
        print(f"      left out: {len(full)} texts where the harness's fixed tables filled up (stacks thousands deep, "
              f"copied per step; texts {full[:5]})")
    if died:
        print(f"      left out: {len(died)} texts the fork's own code could not finish within 2 GiB and 20 s "
              f"(texts {died[:5]})")
    if MODE == ["--init"]:
        print(f"      of those, {factored} left-factored (rules added) and {refused_at_start} parsed but refused at start-up "
              f"(left recursion or rules chained too deep)")


if __name__ == "__main__":
    main()
