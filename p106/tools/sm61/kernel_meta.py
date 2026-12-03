#!/usr/bin/env python3
"""What each compiled sm_61 kernel needs at launch, read from its cubin (CUDA ELF), with no CUDA library.

  kernel_meta.py extract <out.json> <cubin>...      the table: per cubin its module data, per kernel its resources
  kernel_meta.py check <cubin>...                   the same values against cuobjdump's (-res-usage and -elf)

Per cubin ("module"): the global data (`.nv.global` zeroed, `.nv.global.init` with its bytes), the module's own
constant banks (`.nv.constantN`) with the relocations that put global addresses into them (`.rel.nv.constantN`), and
the symbols those relocations name. Per kernel (`.text.<name>`): code size, registers (`sh_info >> 24`), barriers
(`sh_flags >> 20 & 0x1f`), static shared memory (`.nv.shared.<name>`), constant bank 0's size and where its
parameters start, the kernel's other constant banks (`.nv.constantN.<name>`, compile-time data: their bytes are kept),
and the attributes in `.nv.info.<name>` (parameters with ordinal, offset and size; frame and stack sizes; exit
offsets; required block size ...), decoded where the layout is known and kept as raw hex otherwise.
"""
import json
import re
import struct
import subprocess
import sys

# .nv.info attribute ids, named as cuobjdump -elf names them (the check confirms each id against cuobjdump)
EIATTR = {
    0x05: "EIATTR_MAX_THREADS", 0x0A: "EIATTR_PARAM_CBANK", 0x10: "EIATTR_REQNTID", 0x11: "EIATTR_FRAME_SIZE",
    0x12: "EIATTR_MIN_STACK_SIZE", 0x17: "EIATTR_KPARAM_INFO", 0x19: "EIATTR_CBANK_PARAM_SIZE",
    0x1B: "EIATTR_MAXREG_COUNT", 0x1C: "EIATTR_EXIT_INSTR_OFFSETS", 0x1D: "EIATTR_S2RCTAID_INSTR_OFFSETS",
    0x1E: "EIATTR_CRS_STACK_SIZE", 0x23: "EIATTR_MAX_STACK_SIZE", 0x28: "EIATTR_COOP_GROUP_INSTR_OFFSETS",
    0x29: "EIATTR_COOP_GROUP_MASK_REGIDS", 0x2A: "EIATTR_SW1850030_WAR", 0x2F: "EIATTR_REGCOUNT",
    0x30: "EIATTR_SW2393858_WAR", 0x34: "EIATTR_INDIRECT_BRANCH_TARGETS", 0x37: "EIATTR_CUDA_API_VERSION",
}
FMT = {1: "EIFMT_NVAL", 2: "EIFMT_BVAL", 3: "EIFMT_HVAL", 4: "EIFMT_SVAL"}


def elf(data):
    """Sections (name, type, flags, info, link, entsize, bytes) and symbols (name, info, shndx, value, size)."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    raw = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    stroff = raw[shstrndx][4]
    cstr = lambda off, base: data[base + off: data.index(b"\0", base + off)].decode()
    secs = []
    for s in raw:
        name, typ, flags, _addr, off, size, link, info, _al, ent = s
        body = b"" if typ == 8 else data[off: off + size]          # SHT_NOBITS keeps only its size
        secs.append({"name": cstr(name, stroff), "type": typ, "flags": flags, "info": info, "link": link,
                     "entsize": ent, "size": size, "data": body})
    syms = []
    for s in secs:
        if s["type"] == 2:                                          # SHT_SYMTAB
            strbase = raw[s["link"]][4]
            for i in range(0, len(s["data"]), 24):
                nm, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", s["data"], i)
                syms.append({"name": cstr(nm, strbase), "info": info, "shndx": shndx, "value": value, "size": size})
    return secs, syms


def nv_info(body):
    """Records of a .nv.info section: [(attr, fmt, value)] where value is an int (H/BVAL), None or the payload."""
    out, i = [], 0
    while i + 4 <= len(body):
        fmt, attr, v = struct.unpack_from("<BBH", body, i)
        i += 4
        if fmt == 4:
            out.append((attr, fmt, body[i: i + v]))
            i += v
        else:
            out.append((attr, fmt, v if fmt in (2, 3) else None))
    return out


def decode(attr, fmt, val, syms):
    """A record as a JSON-able value."""
    if fmt != 4:
        return val
    w = lambda k: struct.unpack_from("<I", val, k)[0]
    if attr == 0x17 and len(val) == 12:                             # KPARAM_INFO
        index, = struct.unpack_from("<I", val, 0)
        ordinal, offset = struct.unpack_from("<HH", val, 4)
        a = w(8)
        return {"index": index, "ordinal": ordinal, "offset": offset, "size": (a >> 18) & 0x3fff,
                "log_align": a & 0xff, "space": (a >> 8) & 0xf, "cbank": (a >> 12) & 0x1f, "is_cbank": (a >> 17) & 1}
    if attr == 0x0A and len(val) == 8:                              # PARAM_CBANK: section symbol, offset | size << 16
        sym = syms[w(0)]["name"] if w(0) < len(syms) else w(0)
        return {"section": sym, "offset": w(4) & 0xffff, "size": w(4) >> 16}
    if attr in (0x1C, 0x1D, 0x28) and len(val) % 4 == 0:            # instruction offsets
        return [w(k) for k in range(0, len(val), 4)]
    if attr in (0x05, 0x10) and len(val) == 12:                     # x, y, z
        return [w(0), w(4), w(8)]
    if len(val) == 8 and attr in (0x11, 0x12, 0x23, 0x1E, 0x2F, 0x1B):  # function symbol, value
        return {"function": syms[w(0)]["name"] if w(0) < len(syms) else w(0), "value": w(4)}
    if len(val) == 4:
        return w(0)
    return val.hex()


def extract(path):
    data = open(path, "rb").read()
    secs, syms = elf(data)
    byname = {s["name"]: s for s in secs}
    mod = {"global_zero": 0, "global_init": 0, "global_init_bytes": "", "banks": {}, "symbols": {}, "info": []}
    for s in secs:
        n = s["name"]
        if n == ".nv.global":
            mod["global_zero"] = s["size"]
        elif n == ".nv.global.init":
            mod["global_init"] = s["size"]
            mod["global_init_bytes"] = s["data"].hex()
        else:
            m = re.fullmatch(r"\.nv\.constant(\d+)", n)
            if m:
                bank = {"size": s["size"], "bytes": s["data"].hex(), "relocs": []}
                rel = byname.get(".rel" + n) or byname.get(".rela" + n)
                if rel:
                    step = 24 if rel["name"].startswith(".rela") else 16
                    for k in range(0, len(rel["data"]), step):
                        off, info = struct.unpack_from("<QQ", rel["data"], k)
                        add = struct.unpack_from("<q", rel["data"], k + 16)[0] if step == 24 else 0
                        sym = syms[info >> 32]
                        tsec = secs[sym["shndx"]]["name"] if sym["shndx"] < len(secs) else str(sym["shndx"])
                        bank["relocs"].append({"offset": off, "type": info & 0xffffffff, "symbol": sym["name"],
                                               "section": tsec, "value": sym["value"], "addend": add})
                mod["banks"][m.group(1)] = bank
    # symbols relocations name, with their section and offset in it (globals live in .nv.global / .nv.global.init)
    names = {r["symbol"] for b in mod["banks"].values() for r in b["relocs"]}
    for sy in syms:
        if sy["name"] in names:
            mod["symbols"][sy["name"]] = {"section": secs[sy["shndx"]]["name"] if sy["shndx"] < len(secs) else sy["shndx"],
                                          "value": sy["value"], "size": sy["size"]}
    if ".nv.info" in byname:
        mod["info"] = [[EIATTR.get(a, hex(a)), FMT[f], decode(a, f, v, syms)] for a, f, v in nv_info(byname[".nv.info"]["data"])]
    # per-function records in the module's .nv.info (registers, frame, stack sizes keyed by the function's symbol)
    per_fn = {}
    for name, fmt, d in mod["info"]:
        if isinstance(d, dict) and "function" in d:
            per_fn.setdefault(d["function"], {})[name] = d["value"]
    kernels = {}
    for s in secs:
        if not s["name"].startswith(".text."):
            continue
        k = s["name"][6:]
        ent = {"code": s["size"], "regs": s["info"] >> 24, "barriers": (s["flags"] >> 20) & 0x1f,
               "shared": byname.get(".nv.shared." + k, {"size": 0})["size"], "banks": {}, "attrs": []}
        for n2, s2 in byname.items():
            m = re.fullmatch(r"\.nv\.constant(\d+)\." + re.escape(k), n2)
            if m:
                ent["banks"][m.group(1)] = {"size": s2["size"], "bytes": s2["data"].hex() if m.group(1) != "0" else ""}
        info = byname.get(".nv.info." + k)
        if info:
            for a, f, v in nv_info(info["data"]):
                d = decode(a, f, v, syms)
                ent["attrs"].append([EIATTR.get(a, hex(a)), FMT[f], d])
                if a == 0x17:
                    ent.setdefault("params", []).append([d["ordinal"], d["offset"], d["size"]])
                elif a == 0x0A:
                    ent["param_base"], ent["param_bytes"] = d["offset"], d["size"]
                elif a in (0x11, 0x12, 0x23, 0x1E):
                    per_fn.setdefault(k, {})[EIATTR[a]] = d["value"] if isinstance(d, dict) else d
                elif a == 0x10:
                    ent["reqntid"] = d
                elif a == 0x05:
                    ent["max_threads"] = d
            ent.get("params", []).sort()
        fn = per_fn.get(k, {})
        for key, attr in (("frame", "EIATTR_FRAME_SIZE"), ("min_stack", "EIATTR_MIN_STACK_SIZE"),
                          ("max_stack", "EIATTR_MAX_STACK_SIZE"), ("crs_stack", "EIATTR_CRS_STACK_SIZE"),
                          ("regcount_attr", "EIATTR_REGCOUNT"), ("maxreg", "EIATTR_MAXREG_COUNT")):
            if attr in fn:
                ent[key] = fn[attr]
        kernels[k] = ent
    return mod, kernels


def res_usage(path):
    """cuobjdump -res-usage: {'': common, kernel: {REG: n, ...}}."""
    text = subprocess.run(["cuobjdump", "-res-usage", path], capture_output=True, text=True, check=True).stdout
    out, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Common:"):
            cur = ""
        elif line.startswith("Function "):
            cur = line[len("Function "):].rstrip(":")
        elif cur is not None and ":" in line:
            out[cur] = {m.group(1): int(m.group(2)) for m in re.finditer(r"([A-Z]+(?:\[\d+\])?):(\d+)", line)}
            cur = None
    return out


def elf_attrs(path):
    """cuobjdump -elf: {section: [(name, fmt, value text)]} for every .nv.info section."""
    text = subprocess.run(["cuobjdump", "-elf", path], capture_output=True, text=True, check=True).stdout
    out, sec, rec = {}, None, None
    for line in text.splitlines():
        if line.startswith(".nv.info"):
            sec = line.strip()
            out[sec] = []
        elif sec and line.startswith("\tAttribute:"):
            rec = [line.split("\t")[-1].strip(), None, ""]
            out[sec].append(rec)
        elif sec and line.startswith("\tFormat:"):
            rec[1] = line.split("\t")[-1].strip()
        elif sec and line.startswith("\tValue:"):
            rec[2] = line.split("Value:", 1)[1].strip()
        elif sec and rec is not None and line.startswith("\t\t"):
            rec[2] += " " + line.strip()
        elif line.startswith(".") and not line.startswith(".nv.info"):
            sec = None
    return out


def listing_barriers(path):
    """{function: named barriers its code uses (1 + the highest literal barrier id)} from nvdisasm."""
    text = subprocess.run(["nvdisasm", "-c", path], capture_output=True, text=True, check=True).stdout
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*\.text\.(\S+):", line) or re.match(r"\s*\.section\s+\.text\.([^,\s]+)", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, 0)
            continue
        m = re.search(r"(?<![A-Z.])BAR\.(?:SYNC|RED\.\w+|ARV|SYNCALL)\S*\s+(0x[0-9a-f]+|R\d+)", line)
        if m and cur:
            out[cur] = max(out[cur], int(m.group(1), 16) + 1 if m.group(1).startswith("0x") else 16)
    return out


def check(paths):
    bad, n_k, n_attr, n_bar = [], 0, 0, 0
    ids = {}
    for path in paths:
        mod, kernels = extract(path)
        ru, ea, lb = res_usage(path), elf_attrs(path), listing_barriers(path)
        common = ru.get("", {})
        glob = mod["global_zero"] + mod["global_init"]
        if common.get("GLOBAL", 0) != glob:
            bad.append(f"{path}: GLOBAL {common.get('GLOBAL')} vs {glob}")
        for b, bank in mod["banks"].items():
            if common.get(f"CONSTANT[{b}]", 0) != bank["size"]:
                bad.append(f"{path}: module CONSTANT[{b}] {common.get(f'CONSTANT[{b}]')} vs {bank['size']}")
        for k, e in kernels.items():
            n_k += 1
            r = ru.get(k)
            if r is None:
                bad.append(f"{path}: {k} not in cuobjdump's list")
                continue
            # cuobjdump's LOCAL is the frame beyond what the stack already holds (frame - min stack)
            mine = {"REG": e["regs"], "SHARED": e["shared"], "LOCAL": e.get("frame", 0) - e.get("min_stack", 0),
                    "STACK": e.get("max_stack", e.get("min_stack", 0))}
            for b, bank in e["banks"].items():
                mine[f"CONSTANT[{b}]"] = bank["size"]
            for key, v in mine.items():
                if r.get(key, 0) != v:
                    bad.append(f"{path}: {k} {key} cuobjdump {r.get(key, 0)}, mine {v}")
            if lb.get(k, -1) != e["barriers"]:
                bad.append(f"{path}: {k} barriers: code uses {lb.get(k)}, section flags say {e['barriers']}")
            n_bar += e["barriers"] > 0
            theirs = ea.get(".nv.info." + k, [])
            if len(theirs) != len(e["attrs"]):
                bad.append(f"{path}: {k} {len(theirs)} attributes in cuobjdump, {len(e['attrs'])} mine")
            for (name, fmt, val), (tname, tfmt, tval) in zip(e["attrs"], theirs):
                n_attr += 1
                aid = name
                ids.setdefault(aid, set()).add(tname)
                if fmt != tfmt:
                    bad.append(f"{path}: {k} {name} format {fmt} vs {tfmt}")
                if tname == "EIATTR_KPARAM_INFO":
                    m = re.search(r"Ordinal : (0x[0-9a-f]+)\s+Offset\s*: (0x[0-9a-f]+)\s+Size\s*: (0x[0-9a-f]+)", tval)
                    if not m or [int(x, 16) for x in m.groups()] != [val["ordinal"], val["offset"], val["size"]]:
                        bad.append(f"{path}: {k} KPARAM {val} vs {tval}")
                elif tname == "EIATTR_PARAM_CBANK":
                    m = re.search(r"(0x[0-9a-f]+) (0x[0-9a-f]+)", tval)
                    if not m or int(m.group(2), 16) != (val["size"] << 16 | val["offset"]):
                        bad.append(f"{path}: {k} PARAM_CBANK {val} vs {tval}")
                elif fmt in ("EIFMT_HVAL", "EIFMT_BVAL"):
                    if int(tval.split()[0], 16) != val:
                        bad.append(f"{path}: {k} {tname} {val} vs {tval}")
    named = {a: sorted(t) for a, t in ids.items()}
    wrong = {a: t for a, t in named.items() if len(t) != 1 or (not a.startswith("0x") and t[0] != a)}
    print(f"cubins {len(paths)}, kernels {n_k} ({n_bar} with barriers), attribute records {n_attr}, "
          f"attribute kinds {len(named)}")
    for a, t in sorted(named.items()):
        print(f"  {a:34s} = cuobjdump {', '.join(t)}")
    if wrong:
        bad.append(f"attribute names differ from cuobjdump: {wrong}")
    kinds = {}
    for b in bad:
        m = re.search(r" (REG|SHARED|LOCAL|STACK|CONSTANT\[\d\]|GLOBAL|KPARAM|PARAM_CBANK|format|attributes|barriers)\b", b)
        kinds[m.group(1) if m else "other"] = kinds.get(m.group(1) if m else "other", 0) + 1
    if kinds:
        print("differences by kind:", kinds)
    for b in bad[:12]:
        print("DIFF", b)
    print(f"{len(bad)} differences")
    return 1 if bad else 0


def main():
    if sys.argv[1] == "extract":
        import hashlib
        table, blobs = {}, {}
        for p in sys.argv[3:]:
            mod, kernels = extract(p)
            raw = mod.pop("global_init_bytes")                  # the same tables in every cubin: kept once, by hash
            h = hashlib.sha256(bytes.fromhex(raw)).hexdigest()[:16]
            blobs[h] = raw
            mod["global_init_blob"] = h
            table[p.rsplit("/", 1)[-1]] = {"module": mod, "kernels": kernels}
        json.dump({"cubins": table, "global_init_blobs": blobs}, open(sys.argv[2], "w"))
        nk = sum(len(t["kernels"]) for t in table.values())
        print(f"{len(table)} cubins, {nk} kernels, {len(blobs)} distinct global data blobs")
    elif sys.argv[1] == "check":
        sys.exit(check(sys.argv[2:]))


if __name__ == "__main__":
    main()
