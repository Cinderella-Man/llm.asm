import gzip, json, sys
models = json.load(gzip.open(sys.argv[1] if len(sys.argv) > 1 else "model.json.gz", "rt"))
forms = ["FFMA.FTZ R, R, R, R", "IDP.4A.S8.S8 R, R, R, R", "XMAD R, R, C, R", "XMAD R, R, I, R", "IADD32I R, R, I",
         "SHR.U32 R, R, I", "LDG.E.CI.128 R, [R+#]", "LDS.U.32 R, [R+#]", "STG.E.128 [R+#], R", "ISETP.GE.AND P, P, R, R, P",
         "FMUL.FTZ R, R, I", "FADD32I.FTZ R, R, I", "BRA L", "SSY L", "SHFL.BFLY P, R, R, I, I", "MOV32I R, I"]
def runs(bits):
    out, start, prev = [], None, None
    for b in sorted(bits):
        if start is None: start = prev = b
        elif b == prev + 1: prev = b
        else: out.append((start, prev)); start = prev = b
    if start is not None: out.append((start, prev))
    return out
for f in forms:
    m = models.get(f)
    if not m: print("|", f, "| (not in corpus) |"); continue
    by = {}
    for b, i, c, j in m["maps"]:
        by.setdefault((i, c), []).append((j, b))
    parts = []
    for (i, c), jb in sorted(by.items()):
        name = {0: "guard", 1: "guard!"}.get(i, f"op{i-2}")
        segs = []
        jb.sort()
        # group by shift
        cur = []
        for j, b in jb:
            if cur and (b - j) == (cur[-1][1] - cur[-1][0]) and j == cur[-1][0] + 1:
                cur.append((j, b))
            else:
                if cur: segs.append(cur)
                cur = [(j, b)]
        if cur: segs.append(cur)
        txt = ", ".join(f"{s[0][0]}-{s[-1][0]}→{s[0][1]}-{s[-1][1]}" if len(s) > 1 else f"{s[0][0]}→{s[0][1]}" for s in segs)
        parts.append(f"{name}[{c}] {txt}")
    print(f"| `{f}` | {m['n']} | 0x{m['base']:016x} | {'; '.join(parts)} |")
