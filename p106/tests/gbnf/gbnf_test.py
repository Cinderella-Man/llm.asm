#!/usr/bin/env python3
"""The port's GBNF parser (gbnf_harness) against the fork's (gbnf_oracle) on: the given grammar files, random grammars
built from every construct of the format (literals with every escape, UTF-8, classes with ranges and negation, any
character, names, nested groups, *, +, ?, {m}, {m,}, {m,n} near and past the limits, token references by id and their
negation, comments, CR/LF line ends, undefined names), and random edits of the given files (characters deleted,
inserted, swapped), which reach the refusals. Same lines for every text, or the first difference is printed.

  gbnf_test.py <harness> <oracle> <n random> <seed> <grammar file>...
"""
import os
import random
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
    names = ["root"] + [r.choice(["a", "b", "rule", "x-y", "n1", "item", "ws", "value", "q2z"]) for _ in range(r.randint(0, 5))]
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
    r.shuffle(lines)
    return "".join(lines)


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


def run(prog, files):
    try:
        out = subprocess.run([prog] + files, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "timeout"
    return out.stdout.decode("utf-8", "replace")


def split(text):
    blocks, cur = [], None
    for line in text.splitlines():
        if line.startswith(("ok ", "error", "capacity")):
            if cur is not None:
                blocks.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur is not None:
        blocks.append(cur)
    return blocks


def main():
    harness, oracle, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    given = sys.argv[5:]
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
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, t in enumerate(texts):
            p = os.path.join(d, f"{i}.gbnf")
            open(p, "wb").write(t)
            paths.append(p)
        ok = err = 0
        rules = 0
        for s in range(0, len(paths), 400):
            chunk = paths[s:s + 400]
            a, b = split(run(harness, chunk)), split(run(oracle, chunk))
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
                if y[0].startswith("ok"):
                    ok += 1
                    rules += len(y) - 1
                else:
                    err += 1
    print(f"ok    {len(texts)} grammar texts parsed the same: {ok} accepted ({rules} rules, every element equal), "
          f"{err} refused by both ({len(given)} given files, {n} random and edited)")


if __name__ == "__main__":
    main()
