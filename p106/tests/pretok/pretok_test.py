#!/usr/bin/env python3
"""The Qwen3.5 pre-split: upstream's tokenizer (pretok_harness) against Miner Llama's unicode_regex_split
(pretok_oracle) on a generated corpus, and optionally on text files given (one record per file, and per line).
Prints what the corpus held and the first texts that split differently, with both splits.

  pretok_test.py <harness> <oracle> [records] [seed] [extra text files...]
  pretok_test.py --every-code-point <harness> <oracle>
      every code point (U+0000-U+10FFFF but the surrogates) in five contexts that expose how the split classes it:
      "a?a" (a letter or mark joins), "1?1" (a number stands alone), " ? " and "?\n" (white space, line ends) and
      ".?." (punctuation runs)
"""
import random
import struct
import subprocess
import sys

# pieces of text by kind, each a list of code point ranges (inclusive) or literal strings
KINDS = {
    "ascii letters": [(0x41, 0x5A), (0x61, 0x7A)],
    "digits": [(0x30, 0x39)],
    "ascii punctuation": [(0x21, 0x2F), (0x3A, 0x40), (0x5B, 0x60), (0x7B, 0x7E)],
    "spaces": [" ", " ", " ", "  ", "\t"],
    "newlines": ["\n", "\n", "\r\n", "\r", "\n\n", " \n", "\t\n"],
    "contractions": ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'Ve", "'LL", "'D", "'x", "'"],
    "latin-1 and accents": [(0xC0, 0xFF), (0x100, 0x17F)],
    "combining marks": [(0x300, 0x36F), (0x1AB0, 0x1AFF), (0x20D0, 0x20FF)],
    "greek and cyrillic": [(0x391, 0x3C9), (0x410, 0x44F)],
    "hebrew and arabic": [(0x5D0, 0x5EA), (0x591, 0x5C7), (0x621, 0x64A), (0x64B, 0x65F), (0x660, 0x669)],
    "devanagari and thai": [(0x904, 0x939), (0x93A, 0x94F), (0x966, 0x96F), (0xE01, 0xE30), (0xE31, 0xE3A), (0xE50, 0xE59)],
    "cjk and kana": [(0x4E00, 0x4FFF), (0x3041, 0x3096), (0x30A1, 0x30FA), (0x3000, 0x3003), (0xFF01, 0xFF5E)],
    "hangul": [(0xAC00, 0xAD00), (0x1100, 0x1112)],
    "unicode spaces": ["\u00a0", "\u2003", "\u3000", "\u2028", "\u2029", "\u0085", "\u200b", "\u200c", "\u200d", "\ufeff", "\x0b", "\x0c"],
    "symbols and emoji": [(0x2190, 0x21FF), (0x2600, 0x26FF), (0x1F300, 0x1F64F), (0x1F900, 0x1F9FF), "\ufe0f", "\u200d", "\U0001F3FB"],
    "other digits": [(0xFF10, 0xFF19), (0x2160, 0x2188), (0x2460, 0x249B), (0x1D7CE, 0x1D7FF), (0xB2, 0xB3), (0xBC, 0xBE)],
    "rare planes": [(0x10000, 0x1007F), (0x1D400, 0x1D4FF), (0x20000, 0x2001F), (0xE0001, 0xE007F), (0xF0000, 0xF0010)],
    "controls": [(0x01, 0x08), (0x0E, 0x1F), (0x7F, 0x9F)],
}
CODE = ["def ", "return ", "    ", "if (x == 1) {\n", "}\n", "  // comment\n", "foo_bar(", ");", "\"string\"", "0x1F",
        "3.14159", "1e-9", "x+=1;", "<tool_call>", "</think>", "<|im_start|>", "user\n", "https://example.com/a?b=c",
        "C:\\path\\file.txt", "--flag=value", "$HOME", "{\"key\": [1, 2, 3]}", "it's", "don't", "I'M", "we'll", "..."]


def piece(rng, kind):
    items = KINDS[kind]
    n = rng.choice([1, 1, 1, 2, 3, 5, 8])
    out = []
    for _ in range(n):
        it = rng.choice(items)
        out.append(it if isinstance(it, str) else chr(rng.randint(it[0], it[1])))
    return "".join(out)


def text(rng, used):
    parts = []
    for _ in range(rng.randint(1, 40)):
        if rng.random() < 0.15:
            parts.append(rng.choice(CODE))
            used["code fragments"] = used.get("code fragments", 0) + 1
        else:
            k = rng.choice(list(KINDS))
            used[k] = used.get(k, 0) + 1
            parts.append(piece(rng, k))
    s = "".join(parts)
    # no lone surrogates: they are not valid UTF-8 (JSON prompts never carry them)
    return "".join(c for c in s if not 0xD800 <= ord(c) <= 0xDFFF)


def run(prog, data):
    return subprocess.run([prog], input=data, capture_output=True, check=True).stdout


def splits(blob, n):
    out, at = [], 0
    for _ in range(n):
        k = struct.unpack_from("<I", blob, at)[0]
        out.append(list(struct.unpack_from(f"<{k}I", blob, at + 4)))
        at += 4 + 4 * k
    return out


CONTEXTS = ["a{}a", "1{}1", " {} ", "{}\n", ".{}."]


def every_code_point(harness, oracle):
    cps = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    bad, total = [], 0
    for lo in range(0, len(cps), 200000):
        chunk = cps[lo: lo + 200000]
        texts = [ctx.format(chr(c)).encode("utf-8") for c in chunk for ctx in CONTEXTS]
        data = b"".join(struct.pack("<I", len(t)) + t for t in texts)
        a = splits(run(harness, data), len(texts))
        b = splits(run(oracle, data), len(texts))
        total += len(texts)
        for i in range(len(texts)):
            if a[i] != b[i]:
                bad.append((chunk[i // len(CONTEXTS)], CONTEXTS[i % len(CONTEXTS)], a[i], b[i]))
    cpb = sorted({c for c, *_ in bad})
    print(f"every code point: {len(cps)} code points in {len(CONTEXTS)} contexts, {total} texts: "
          f"{total - len(bad)} split the same, {len(bad)} differ ({len(cpb)} code points)")
    for c, ctx, x, y in bad[:8]:
        print(f"  U+{c:04X} in {ctx!r}: port {x} vs Miner Llama {y}")
    return 1 if bad else 0


def main():
    if sys.argv[1] == "--every-code-point":
        sys.exit(every_code_point(sys.argv[2], sys.argv[3]))
    harness, oracle = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 50000
    rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 20261203)
    used = {}
    texts = [text(rng, used).encode("utf-8") for _ in range(n)]
    extra = 0
    for path in sys.argv[5:]:
        body = open(path, "rb").read().decode("utf-8", "replace").encode("utf-8")
        texts.append(body)
        texts += [line for line in body.split(b"\n") if line]
        extra += 1
    data = b"".join(struct.pack("<I", len(t)) + t for t in texts)
    a = splits(run(harness, data), len(texts))
    b = splits(run(oracle, data), len(texts))
    bad = [i for i in range(len(texts)) if a[i] != b[i]]
    pieces = sum(len(x) for x in b)
    print(f"{len(texts)} texts ({sum(map(len, texts))} bytes, {pieces} pieces; {extra} extra files): "
          f"{len(texts) - len(bad)} split the same, {len(bad)} differ")
    print("  kinds in the generated texts: " + ", ".join(f"{k} {v}" for k, v in sorted(used.items())))
    for i in bad[:6]:
        t = texts[i]
        def show(lens):
            out, at = [], 0
            for L in lens:
                out.append(t[at: at + L].decode("utf-8", "backslashreplace"))
                at += L
            return out
        sa, sb = show(a[i]), show(b[i])
        j = next((k for k in range(min(len(sa), len(sb))) if sa[k] != sb[k]), min(len(sa), len(sb)))
        print(f"  text {i}: first difference at piece {j}: port {sa[max(0, j - 1): j + 2]!r} vs Miner Llama {sb[max(0, j - 1): j + 2]!r}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
