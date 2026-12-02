#!/usr/bin/env python3
"""Pascal (sm_61) machine code: reading nvdisasm listings, the control word, and instruction text.

Pascal (and Maxwell) code comes in 32-byte bundles: one 64-bit control word, then three 64-bit instructions. The
control word holds three 21-bit fields, one per instruction (bit 63 unused):

    bits 0-3   stall cycles before the next instruction issues
    bit  4     yield hint
    bits 5-7   write barrier set when the result is ready (7 = none)
    bits 8-10  read barrier set when the sources have been read (7 = none)
    bits 11-16 wait mask: barriers to wait on before issuing
    bits 17-20 operand reuse cache flags (one per source slot)

(maxas wiki, "Control-Codes"; checked on the whole corpus by corpus.py.)
"""
import re

CTRL_FIELDS = (("stall", 0, 4), ("yield", 4, 1), ("wr", 5, 3), ("rd", 8, 3), ("wait", 11, 6), ("reuse", 17, 4))


def ctrl_split(word):
    """64-bit control word -> three 21-bit fields and the unused top bit."""
    return [(word >> (21 * i)) & 0x1FFFFF for i in range(3)], word >> 63


def ctrl_join(fields, top=0):
    w = 0
    for i, f in enumerate(fields):
        w |= (f & 0x1FFFFF) << (21 * i)
    return w | (top << 63)


def ctrl_decode(f):
    return {name: (f >> lo) & ((1 << width) - 1) for name, lo, width in CTRL_FIELDS}


def ctrl_encode(d):
    f = 0
    for name, lo, width in CTRL_FIELDS:
        v = d[name]
        assert 0 <= v < (1 << width), (name, v)
        f |= v << lo
    return f


def ctrl_text(f):
    d = ctrl_decode(f)
    parts = [f"stall={d['stall']}", f"yield={d['yield']}"]
    if d["wr"] != 7:
        parts.append(f"wr={d['wr']}")
    if d["rd"] != 7:
        parts.append(f"rd={d['rd']}")
    if d["wait"]:
        parts.append(f"wait=0x{d['wait']:02x}")
    if d["reuse"]:
        parts.append(f"reuse=0x{d['reuse']:x}")
    return " ".join(parts)


def ctrl_parse(text):
    d = {"stall": 0, "yield": 0, "wr": 7, "rd": 7, "wait": 0, "reuse": 0}
    for part in text.split():
        k, v = part.split("=")
        d[k] = int(v, 0)
    return ctrl_encode(d)


# ---------------------------------------------------------------- nvdisasm listings

FUNC_RE = re.compile(r"^\.text\.(\S+):$")
LABEL_RE = re.compile(r"^([.$\w][^\s:]*):$")
INS_RE = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*(?:/\*\s*(0x[0-9a-f]{16})\s*\*/)?\s*$")
HEX_RE = re.compile(r"/\*\s*(0x[0-9a-f]{16})\s*\*/")


def parse_listing(text):
    """nvdisasm -hex -c output -> {function: {"words": [int], "text": {addr: str}}}.

    Every 8-byte word appears once as a /* 0x... */ comment, in address order, either alone (a control word) or after
    an instruction. Instruction text is keyed by its byte address, so braces and labels that nvdisasm puts around
    dual-issue pairs do not matter.
    """
    funcs, cur, pending = {}, None, []
    for line in text.splitlines():
        m = FUNC_RE.match(line.strip())
        if m:
            cur = {"words": [], "text": {}, "labels": {}}
            funcs[m[1]] = cur
            pending = []
            continue
        if cur is None:
            continue
        ml = LABEL_RE.match(line.strip())
        if ml:
            pending.append(ml[1])
            continue
        mi = INS_RE.match(line)
        if mi:
            for name in pending:
                cur["labels"][name] = int(mi[1], 16)
            pending = []
            ins = mi[2].strip()
            ins = ins.lstrip("{").strip()
            ins = re.sub(r"\s*\(\*.*?\*\)", "", ins)          # nvdisasm annotations such as (*"BRANCH_TARGETS .L_x_1"*)
            ins = re.sub(r"\s*}\s*$", "", ins).rstrip(" ;")
            cur["text"][int(mi[1], 16)] = ins
        for h in HEX_RE.findall(line):
            cur["words"].append(int(h, 16))
    return funcs


LABEL_OP_RE = re.compile(r"`\(([^)]*)\)")


def instructions(func):
    """Yield (addr, text, word, ctrl21) for each instruction of a parsed function.

    Branch targets that are labels of the same function are rewritten to their byte address, `(0x1c0)`, so the text
    carries the target and the encoder can learn the relative offset field.
    """
    words, labels = func["words"], func.get("labels", {})

    def resolve(m):
        a = labels.get(m[1])
        return f"`(0x{a:x})" if a is not None else m[0]

    for i, w in enumerate(words):
        if i % 4 == 0:
            continue
        addr = i * 8
        ctrl = (words[i - i % 4] >> (21 * (i % 4 - 1))) & 0x1FFFFF
        text = func["text"].get(addr)
        if text is not None and "`(" in text:
            text = LABEL_OP_RE.sub(resolve, text)
        yield addr, text, w, ctrl


# ---------------------------------------------------------------- instruction text

TOKEN_RE = re.compile(r"""
    (?P<cbank>-?\|?c\[0x[0-9a-f]+\]\s*\[0x[0-9a-f]+\]\|?(?:\.[A-Z0-9_]+)*)
  | (?P<mem>\[[^\]]*\])
  | (?P<label>`\([^)]*\))
  | (?P<other>[^,]+)
""", re.X)


def split_operands(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_instruction(text):
    """'@!P0 IADD R1.CC, -R2, c[0x0][0x140]' -> (guard, opcode, [operands])."""
    guard = None
    m = re.match(r"^(@!?P[0-6T])\s+(.*)$", text)
    if m:
        guard, text = m[1], m[2]
    parts = text.split(None, 1)
    opcode = parts[0]
    ops = split_operands(parts[1]) if len(parts) > 1 else []
    return guard, opcode, ops


NUM = r"-?(?:0x[0-9a-f]+|\d+(?:\.\d+)?(?:e[+-]?\d+)?|[+-]?INF|[+-]?QNAN|-?0f[0-9A-F]+)"


def operand_shape(op):
    """An operand -> (shape string, [integer values]); the shape keys the form, the values are its fields."""
    o = op.replace(".reuse", "")
    vals = []

    def num(tok):
        vals.append(tok)
        return "#"

    if o.startswith("`("):
        m = re.fullmatch(r"`\((0x[0-9a-f]+)\)", o)
        if m:
            vals.append(("label", int(m[1], 16)))
            return "L", vals
        return o, vals
    m = re.fullmatch(r"(-|~|!)?(\|)?c\[(0x[0-9a-f]+)\]\s*\[(0x[0-9a-f]+)\](\|)?((?:\.[A-Z0-9_]+)*)", o)
    if m:
        vals += [int(m[3], 16), int(m[4], 16)]
        return f"{m[1] or ''}{'|' if m[2] else ''}C{m[6]}", vals
    m = re.fullmatch(r"\[(.*)\]", o)
    if m:
        inner = m[1].replace(" ", "")
        shape = []
        for t in re.split(r"(\+)", inner):
            if t == "+" or not t:
                continue
            mr = re.fullmatch(r"(-)?R(\d+|Z)((?:\.[A-Z0-9_]+)*)", t)
            if mr:
                vals.append(255 if mr[2] == "Z" else int(mr[2]))
                shape.append(f"{mr[1] or ''}R{mr[3]}")
                continue
            mi = re.fullmatch(r"(-?0x[0-9a-f]+)", t)
            if mi:
                vals.append(int(mi[1], 16))
                shape.append("#")
                continue
            shape.append(t)
        return "[" + "+".join(shape) + "]", vals
    m = re.fullmatch(r"(-|~|!)?(\|)?R(\d+|Z)(\|)?((?:\.[A-Z0-9_]+)*)", o)
    if m:
        vals.append(255 if m[3] == "Z" else int(m[3]))
        return f"{m[1] or ''}{'|' if m[2] else ''}R{m[5]}", vals
    m = re.fullmatch(r"(!)?P([0-6T])((?:\.[A-Z0-9_]+)*)", o)
    if m:
        vals.append(7 if m[2] == "T" else int(m[2]))
        return f"{m[1] or ''}P{m[3]}", vals
    m = re.fullmatch(r"SR_[A-Z0-9_.]+", o)
    if m:
        return o, vals
    m = re.fullmatch(r"(-)?(0x[0-9a-f]+)((?:\.[A-Z0-9_]+)*)", o)
    if m:
        v = int(m[2], 16)
        vals.append(-v if m[1] else v)
        return "I" + m[3], vals
    m = re.fullmatch(r"(-)?(\d+)", o)
    if m:
        v = int(m[2])
        vals.append(-v if m[1] else v)
        return "I", vals
    # floating-point immediates and anything else: keep as a literal part of the shape
    try:
        x = float(o.replace("INF", "inf").replace("QNAN", "nan"))
        vals.append(("float", x, o))
        return "F", vals
    except ValueError:
        return o, vals


def form_of(text):
    """Instruction text -> (form key, guard values, operand values)."""
    guard, opcode, ops = parse_instruction(text)
    shapes, values = [], []
    for op in ops:
        sh, vals = operand_shape(op)
        shapes.append(sh)
        values.extend(vals)
    gvals = []
    if guard:
        neg = guard.startswith("@!")
        p = guard[-1]
        gvals = [7 if p == "T" else int(p), 1 if neg else 0]
    else:
        gvals = [7, 0]
    return opcode + " " + ", ".join(shapes), gvals, values
