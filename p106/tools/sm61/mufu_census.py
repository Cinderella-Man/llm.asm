#!/usr/bin/env python3
"""Which of Miner Llama's compiled functions use the special-function unit's approximate operations (MUFU.RCP, EX2,
LG2, RSQ, SIN, COS, SQRT): the fork builds its CUDA code with -use_fast_math, so divisions, exponentials, logarithms,
square roots and the rotary embedding's sines come out as these, whose results a CPU cannot reproduce bit for bit.

  mufu_census.py <work folder with kernel_params.tsv and listings/*.txt (nvdisasm listings)>
"""
import collections, glob, os, re, sys
work = sys.argv[1]
dem = {}
for line in open(os.path.join(work, "kernel_params.tsv"), encoding="utf-8", errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 5:
        dem[f[1]] = f[4]
def base(d):
    d = re.sub(r"\(.*$", "", d)
    while d.endswith(">"):
        depth = 0
        for i in range(len(d) - 1, -1, -1):
            if d[i] == ">": depth += 1
            elif d[i] == "<":
                depth -= 1
                if depth == 0:
                    d = d[:i]; break
    return re.findall(r"[A-Za-z_]\w*", d)[-1] if re.findall(r"[A-Za-z_]\w*", d) else d
funcs = collections.Counter(); uses = collections.defaultdict(collections.Counter); total = 0
fam = collections.defaultdict(lambda: collections.defaultdict(set))
for path in sorted(glob.glob(os.path.join(work, "listings", "*.txt"))):
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"//-+ \.text\.(\S+) -+", line)
        if m:
            cur = m.group(1); total += 1; continue
        if cur is None: continue
        mm = re.search(r"\bMUFU\.(\w+)", line)
        if mm:
            op = mm.group(1)
            if cur not in uses[op]:
                funcs[op] += 1
            uses[op][cur] += 1
            fam[op][base(dem.get(cur, cur))].add(cur)
print(f"{total} functions in the listings")
for op, n in funcs.most_common():
    tops = sorted(fam[op].items(), key=lambda kv: -len(kv[1]))[:8]
    print(f"MUFU.{op}: {n} functions; families: " + ", ".join(f"{k} {len(v)}" for k, v in tops))
