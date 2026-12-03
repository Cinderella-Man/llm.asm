"""Check a fakerm log of gp10x_driver_test against what a Pascal card's driver and GPU accept.

    python3 -I check_fakerm.py LOG PROGRAM_OUTPUT OGKM_TREE SMOKE_BIN [--multi N | --module CUBIN]

LOG is fakerm's JSON lines; PROGRAM_OUTPUT the test program's stdout; OGKM_TREE a checkout of open-gpu-kernel-modules
580.178.04 (its class headers name the methods); SMOKE_BIN the smoke kernel's bytes (the code the launch must point
at). Prints what it checked; exits 1 on the first group that fails.
"""
import json
import os
import re
import sys

CLS = {0xc06f: "clc06f.h", 0xc1c0: "clc1c0.h", 0xc1b5: "clc1b5.h"}
PREFIX = {0xc06f: "NVC06F_", 0xc1c0: "NVC1C0_", 0xc1b5: "NVC1B5_"}


def methods(path, prefix):
    """Method offsets a class header defines: a hex define that also has bit-field defines under its name."""
    hexdefs, fields = {}, set()
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"#define\s+(%s\w+)\s+\(?0x([0-9A-Fa-f]+)\)?\s*$" % prefix, line)
        if m:
            hexdefs[m.group(1)] = int(m.group(2), 16)
        m = re.match(r"#define\s+(%s\w+)\s+\d+:\d+" % prefix, line)
        if m:
            name = m.group(1)
            for i in range(len(name)):
                if name[i] == "_":
                    fields.add(name[:i])
    return {v: n[len(prefix):] for n, v in hexdefs.items() if n in fields and v % 4 == 0 and v < 0x4000}


def main_multi(log, out, tree, smoke, n):
    """gp10x_multi_test on n fake cards."""
    ev = [json.loads(line) for line in open(log)]
    text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    check(end["exit"] == 0 and f"cards ok: {n}" in text and "chain ok" in text and end["cards"] == n,
          f"the program ran through on {n} cards: exit {end['exit']}, output {text.split()!r}")
    check(not viol, f"no violations ({len(viol)}: {viol[:3]})")
    allocs = [e for e in ev if e["ev"] == "alloc"]
    check(all(a["status"] == 0 for a in allocs), f"all {len(allocs)} allocations accepted")
    count = lambda c: sum(1 for a in allocs if a["cls"] == c)
    check(count("NV01_ROOT_CLIENT") == 1, "one client for all cards")
    devs = [e for e in ev if e["ev"] == "alloc_params" and e["cls"] == "NV01_DEVICE_0"]
    check([d["card"] for d in devs] == list(range(n)) and [d["deviceId"] for d in devs] == [n - 1 - k for k in range(n)],
          f"cards opened in PCI order 0..{n - 1}, each with the driver's own device instance (the reverse here)")
    check(all(count(c) == n for c in ("NV01_DEVICE_0", "NV20_SUBDEVICE_0", "FERMI_VASPACE_A", "KEPLER_CHANNEL_GROUP_A",
                                      "PASCAL_COMPUTE_B", "PASCAL_DMA_COPY_B"))
          and count("PASCAL_CHANNEL_GPFIFO_A") == 2 * n,
          f"per card: device, subdevice, address space, channel group, two channels, compute and copy objects")
    uvm = [e["op"] for e in ev if e["ev"] == "uvm"]
    check(uvm.count("UVM_INITIALIZE") == 1 and uvm.count("UVM_REGISTER_GPU") == n
          and uvm.count("UVM_REGISTER_GPU_VASPACE") == n and uvm.count("UVM_REGISTER_CHANNEL") == 2 * n,
          f"one UVM address space; {n} GPUs, {n} VA spaces and {2 * n} channels registered in it")
    um = [e for e in ev if e["ev"] == "mmap" and e["of"] == "PASCAL_CHANNEL_GPFIFO_A"]
    check(len(um) == 2 * n, f"{2 * n} USERD pages mapped, each through its own card's device")
    defined = {c: methods(os.path.join(tree, "src/common/sdk/nvidia/inc/class", h), PREFIX[c]) for c, h in CLS.items()}
    meth = [e for e in ev if e["ev"] == "method"]
    bad = sorted({(e["cls"], e["m"]) for e in meth if e["m"] not in defined.get(e["cls"], {})})
    check(meth and not bad, f"all {len(meth)} methods defined by the Pascal class headers")
    la = [e for e in ev if e["ev"] == "launch"]
    kernel = open(smoke, "rb").read()
    check(sorted(l["card"] for l in la) == list(range(n)) and all(l["param1"] == l["card"] and
          l["code0"] == kernel[:8].hex() and l["release0"] == 1 for l in la),
          f"one launch on each card, each card's own parameters and code, release0 on")
    cps = [e for e in ev if e["ev"] == "copy"]
    check(all(sum(1 for c in cps if c["card"] == k) == 4 for k in range(n)) and len(cps) == 4 * n,
          f"four copies on each card (the round trip and the chain's hop)")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


def main_module(log, out, tree, cubin):
    """gp10x_module_test on the module image of CUBIN: every kernel launched once with all its banks."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/sm61"))
    import kernel_meta
    mod, kernels = kernel_meta.extract(cubin)
    secs, _ = kernel_meta.elf(open(cubin, "rb").read())
    text = {s["name"][6:]: s["data"] for s in secs if s["name"].startswith(".text.")}
    ev = [json.loads(line) for line in open(log)]
    out_text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    n = len(kernels)
    check(end["exit"] == 0 and "module loaded" in out_text and f"module launches ok: {n}" in out_text,
          f"the program loaded the module and launched its {n} kernels: exit {end['exit']}, output {out_text.split()!r}")
    check(not viol, f"no violations ({len(viol)}: {viol[:3]})")
    defined = {c: methods(os.path.join(tree, "src/common/sdk/nvidia/inc/class", h), PREFIX[c]) for c, h in CLS.items()}
    meth = [e for e in ev if e["ev"] == "method"]
    check(meth and all(e["m"] in defined.get(e["cls"], {}) for e in meth), f"all {len(meth)} methods defined")
    launches = [e for e in ev if e["ev"] == "launch"]
    codes = {e["qmd_va"]: e for e in ev if e["ev"] == "code"}
    cbufs = {}
    for e in ev:
        if e["ev"] == "cbuf":
            cbufs.setdefault(e["qmd_va"], {})[e["bank"]] = e
    ginit = bytes.fromhex(mod["global_init_bytes"])
    b4 = mod["banks"].get("4", {"bytes": "", "relocs": []})
    seen, problems = set(), []
    for L in launches:
        code = bytes.fromhex(codes[L["qmd_va"]]["hex"])
        # the kernel whose code this is: compared over as much as the fake logged; kernels that agree that far (the
        # same template for different types) are taken in launch order, which is the module's order
        names = [k for k, t in text.items() if code[:min(len(code), len(t))] == t[:len(code)] and k not in seen]
        if not names:
            problems.append(f"launch at {L['qmd_va']}: code matches no kernel not yet launched")
            continue
        k = names[0]
        e = kernels[k]
        seen.add(k)
        banks = cbufs.get(L["qmd_va"], {})
        local = (max(e.get("frame", 0), e.get("max_stack", e.get("min_stack", 0))) + 15) & ~15
        want = {"regs": e["regs"], "barriers": e["barriers"], "smem": (e["shared"] + 255) & ~255, "lmem_low": local}
        for key, v in want.items():
            if L[key] != v:
                problems.append(f"{k[:50]}: {key} {L[key]}, the cubin says {v}")
        if 0 not in banks or banks[0]["size"] < e["banks"]["0"]["size"]:
            problems.append(f"{k[:50]}: bank 0 missing or short")
        b2 = e["banks"].get("2")
        if b2 and b2["size"]:
            if 2 not in banks or bytes.fromhex(banks[2]["hex"])[:b2["size"]] != bytes.fromhex(b2["bytes"]):
                problems.append(f"{k[:50]}: bank 2 not bound or its bytes differ from the cubin's")
        elif 2 in banks:
            problems.append(f"{k[:50]}: bank 2 bound for a kernel without one")
        if 4 not in banks:
            problems.append(f"{k[:50]}: bank 4 not bound")
            continue
        got4 = bytes.fromhex(banks[4]["hex"])
        tmpl = bytearray(bytes.fromhex(b4["bytes"]))
        for r in b4["relocs"]:
            off = r["offset"]
            if r["type"] == 2:
                tgt = banks[4]["targets"].get(str(off))
                if tgt is None:
                    problems.append(f"{k[:50]}: bank 4 + {off} ({r['symbol']}) does not point into card memory")
                    continue
                exp = (ginit[r["value"]: r["value"] + 32] if r["section"] == ".nv.global.init" else b"\0" * 32)
                if bytes.fromhex(tgt)[:len(exp)] != exp:
                    problems.append(f"{k[:50]}: bank 4 + {off} ({r['symbol']}) points at other bytes than the cubin's")
                tmpl[off: off + 8] = got4[off: off + 8]
            else:
                if int.from_bytes(got4[off: off + 4], "little") == 0:
                    problems.append(f"{k[:50]}: bank 4 + {off} ({r['symbol']}) left zero")
                tmpl[off: off + 4] = got4[off: off + 4]
        if got4[:len(tmpl)] != bytes(tmpl):
            problems.append(f"{k[:50]}: bank 4's other bytes differ from the cubin's template")
    check(seen == set(kernels) and len(launches) == n, f"each of the {n} kernels launched once, found by its code")
    n4 = len(b4["relocs"])
    check(not problems, f"per launch: registers, barriers, shared and local memory as the cubin says; bank 0; bank 2 "
          f"with the cubin's bytes where the kernel has one; bank 4 with its {n4} relocated entries pointing at the "
          f"module's global data as loaded{'; ' + '; '.join(problems[:4]) if problems else ''}")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


def main_hop(log, out, tree, n):
    """gp10x_hop_test on n fake cards: 64 KiB from card 0 to card n-1 through shared host buffers, no CPU step."""
    ev = [json.loads(line) for line in open(log)]
    text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    check(end["exit"] == 0 and f"hop ok through {n} cards" in text, f"the bytes arrived: exit {end['exit']}, output {text.split()!r}")
    check(not viol, f"no violations ({len(viol)}: {viol[:3]})")
    dups = [e for e in ev if e["ev"] == "dup"]
    check([(d["from_card"], d["to_card"], d["of"], d["status"]) for d in dups]
          == [(k, k + 1, "NV01_MEMORY_SYSTEM", 0) for k in range(n - 1)],
          f"each card's hop buffer (system memory) duplicated to the next card's device: {len(dups)}")
    defined = {c: methods(os.path.join(tree, "src/common/sdk/nvidia/inc/class", h), PREFIX[c]) for c, h in CLS.items()}
    meth = [e for e in ev if e["ev"] == "method"]
    check(meth and all(e["m"] in defined.get(e["cls"], {}) for e in meth), f"all {len(meth)} methods defined")
    cps = [e for e in ev if e["ev"] == "copy"]
    per = {k: [c for c in cps if c["card"] == k] for k in range(n)}
    runs = 1 + 3 * 20                   # the checked run, then 20 timed runs at each of three sizes, whole hops
    chunked = 2 * 20 * 2 * (2 + 4 + 8)  # then 20 runs at the decode and verify sizes in 2, 4 and 8 chunks: two copies a chunk
    chain = all(len(per[k]) == 2 * runs + chunked for k in range(n)) and all(
        per[k][2 * r]["src"] == per[k - 1][2 * r + 1]["dst"] for k in range(1, n) for r in range(runs + chunked // 2))
    check(chain, f"two copies on each card for each of {runs} whole hops and {chunked // 2} chunks; each card reads the very "
                 "buffer the card before wrote (its hop buffer, at the same GPU address on both)")
    waits = [e for e in ev if e["ev"] == "acquire_wait"]
    check(len({w["card"] for w in waits}) >= 1, f"cards held by their semaphore until the card before released it: "
          f"{len({w['card'] for w in waits})} of {n - 1} waited (all work was submitted, the last card first)")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


def main_hop_only(log, out, tree, n):
    """gp10x_hop_test built with -DHOP_ONLY on n fake cards: after the checked run, each timed run puts new bytes in card
    0's VRAM (outside the clock), times the hop alone (card 0 copies out, card i+1 copies in from card i's hop buffer)
    and copies the last card's VRAM out to be checked (outside the clock)."""
    ev = [json.loads(line) for line in open(log)]
    text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    lines = text.count("hop-only timing,")
    check(end["exit"] == 0 and f"hop ok through {n} cards" in text and lines == 9,
          f"the bytes arrived in every run: exit {end['exit']}, {lines} of 9 hop-only timings")
    check(not viol, f"no violations ({len(viol)}: {viol[:3]})")
    cps = [e for e in ev if e["ev"] == "copy"]
    per = {k: [c for c in cps if c["card"] == k] for k in range(n)}
    chunks = [1, 1, 2, 4, 8, 1, 2, 4, 8]       # the nine timings' chunks a hop, 20 runs each
    timed, hop = 20 * len(chunks), 1 + 20 * sum(chunks)
    src, dst = per[0][0]["src"], per[n - 1][1]["dst"]
    ins = {0: [c for c in per[0] if c["src"] == src], n - 1: [c for c in per[n - 1] if c["dst"] != dst]}
    outs = {0: [c for c in per[0] if c["src"] != src], n - 1: [c for c in per[n - 1] if c["dst"] == dst]}
    for k in range(1, n - 1):
        ins[k], outs[k] = per[k][0::2], per[k][1::2]
    check(len(ins[0]) == 1 + timed and len(outs[0]) == hop and len(ins[n - 1]) == hop and len(outs[n - 1]) == 1 + timed
          and all(len(ins[k]) == len(outs[k]) == hop for k in range(1, n - 1)),
          f"card 0 copied the source in {len(ins[0])} times (the checked run and each of {timed} timed runs, outside the "
          f"clock) and out {len(outs[0])} times; the last card copied in {len(ins[n - 1])} times and out "
          f"{len(outs[n - 1])} times")
    check(all([c["src"] for c in ins[k]] == [c["dst"] for c in outs[k - 1]] for k in range(1, n)),
          "each card read every chunk from the very buffer the card before wrote it to, in order")
    waits = [e for e in ev if e["ev"] == "acquire_wait"]
    check(len({w["card"] for w in waits}) >= 1, f"cards held by their semaphore: {len({w['card'] for w in waits})} of "
          f"{n - 1} waited")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


def main_graph(log, out, tree, cubin, runs=3):
    """gp10x_graph_test on the module image of CUBIN: every kernel in one graph, run three times with patches."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools/sm61"))
    import kernel_meta
    mod, kernels = kernel_meta.extract(cubin)
    n = len(kernels)
    ev = [json.loads(line) for line in open(log)]
    text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    check(end["exit"] == 0 and f"graph runs ok: {runs} x {n}" in text,
          f"the graph of {n} kernels ran {runs} times: exit {end['exit']}, output {text.split()!r}")
    check(not viol, f"no violations ({len(viol)}: {viol[:3]})")
    la = [e for e in ev if e["ev"] == "launch"]
    check(len(la) == runs * n, f"{runs * n} launches ({len(la)})")
    vals = [(l["param0"] & 0xffffffff) for l in la]
    check(vals == [1000 + r for r in range(runs) for _ in range(n)],
          "each run's launches carry that run's patched parameter (1000, 1001, 1002), in node order")
    check(all(l["cb0_invalidate"] == 1 for l in la), "every launch asks the card to reload constant bank 0")
    check(len({l["qmd_va"] for l in la}) == n, f"the same {n} launch descriptors in every run (built once)")
    # the method stream of the compute channel after setup: launch (2 methods), WAIT_FOR_IDLE, ..., the release
    meth = [e for e in ev if e["ev"] == "method" and e["cls"] == 0xc1c0 and e["m"] in (0x2b4, 0x2bc, 0x110)]
    seq = [{0x2b4: "A", 0x2bc: "B", 0x110: "W"}[e["m"]] for e in meth]
    check("".join(seq) == "ABW" * (runs * n), f"each launch followed by WAIT_FOR_IDLE before the next "
          f"({''.join(seq[:12])}...)")
    defined = {c: methods(os.path.join(tree, "src/common/sdk/nvidia/inc/class", h), PREFIX[c]) for c, h in CLS.items()}
    allm = [e for e in ev if e["ev"] == "method"]
    check(all(e["m"] in defined.get(e["cls"], {}) for e in allm), f"all {len(allm)} methods defined")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


def main():
    log, out, tree, smoke = sys.argv[1:5]
    if "--graph" in sys.argv:
        return main_graph(log, out, tree, sys.argv[sys.argv.index("--graph") + 1])
    if "--hop-only" in sys.argv:
        return main_hop_only(log, out, tree, int(sys.argv[sys.argv.index("--hop-only") + 1]))
    if "--hop" in sys.argv:
        return main_hop(log, out, tree, int(sys.argv[sys.argv.index("--hop") + 1]))
    if "--module" in sys.argv:
        return main_module(log, out, tree, sys.argv[sys.argv.index("--module") + 1])
    if "--multi" in sys.argv:
        return main_multi(log, out, tree, smoke, int(sys.argv[sys.argv.index("--multi") + 1]))
    ev = [json.loads(line) for line in open(log)]
    text = open(out).read()
    fails = []

    def check(cond, what):
        print(("ok    " if cond else "FAIL  ") + what)
        if not cond:
            fails.append(what)

    end = [e for e in ev if e["ev"] == "end"][-1]
    viol = [e["what"] for e in ev if e["ev"] == "violation"]
    check(end["exit"] == 0 and "copy ok" in text and "launch ok" in text,
          f"the program ran to the end: exit {end['exit']}, output {text.split()!r}")
    check(not viol, f"no violations of what a Pascal card's driver or GPU accepts ({len(viol)}: {viol[:3]})")

    allocs = [e for e in ev if e["ev"] == "alloc"]
    want = ["NV01_ROOT_CLIENT", "NV01_DEVICE_0", "NV20_SUBDEVICE_0", "NV01_MEMORY_VIRTUAL", "FERMI_VASPACE_A",
            "KEPLER_CHANNEL_GROUP_A", "FERMI_CONTEXT_SHARE_A", "NV01_MEMORY_LOCAL_USER", "NV01_MEMORY_SYSTEM",
            "PASCAL_CHANNEL_GPFIFO_A", "PASCAL_COMPUTE_B", "NV01_MEMORY_SYSTEM", "PASCAL_CHANNEL_GPFIFO_A",
            "PASCAL_DMA_COPY_B", "NV01_MEMORY_LOCAL_USER", "NV01_MEMORY_LOCAL_USER", "NV01_MEMORY_SYSTEM",
            "NV01_MEMORY_SYSTEM", "NV01_MEMORY_LOCAL_USER", "NV01_MEMORY_SYSTEM", "NV01_MEMORY_SYSTEM"]
    got = [a["cls"] for a in allocs]
    check(got == want, f"the {len(want)} objects, in order, all Pascal classes: {got}")
    check(all(a["status"] == 0 for a in allocs), "every allocation accepted")

    chans = [e for e in ev if e["ev"] == "alloc_params" and e["cls"] == "PASCAL_CHANNEL_GPFIFO_A"]
    check(len(chans) == 2 and all(c["hUserdMemory"] == 0 and c["gpFifoEntries"] == 65536 for c in chans),
          "both channels: the driver's USERD (hUserdMemory 0), 65,536 GPFIFO entries")
    cs = [e for e in ev if e["ev"] == "alloc_params" and e["cls"] == "FERMI_CONTEXT_SHARE_A"]
    check(len(cs) == 1 and cs[0]["flags"] == 0, "context share on subcontext 0 (SYNC)")

    ctl = [(e["cmd"], e["on"], e["status"]) for e in ev if e["ev"] == "control"]
    check([c[:2] for c in ctl] == [(0x00000205, "NV01_ROOT_CLIENT"), (0x2080200a, "NV20_SUBDEVICE_0"),
                                   (0x2080014a, "NV20_SUBDEVICE_0"), (0xa06c0101, "KEPLER_CHANNEL_GROUP_A")]
          and all(c[2] == 0 for c in ctl),
          "controls: GPU id info, perf boost, GID, channel-group schedule; no work submit token: "
          + ", ".join(f"0x{c[0]:08x}" for c in ctl))

    umaps = [e for e in ev if e["ev"] == "map" and e["of"] == "PASCAL_CHANNEL_GPFIFO_A"]
    ummaps = [e for e in ev if e["ev"] == "mmap" and e["of"] == "PASCAL_CHANNEL_GPFIFO_A"]
    check(len(umaps) == 2 and all(m["length"] == 512 and m["status"] == 0 for m in umaps)
          and sorted(m["inpage"] for m in ummaps) == [0x600, 0xc00],
          "USERD of both channels mapped (512 bytes), at in-page offsets 0x600 and 0xc00")

    # GPU VAs of the objects, from the DMA maps (same order as the memory allocations)
    dmas = [e for e in ev if e["ev"] == "map_dma"]
    mems = [a for a in allocs if a["cls"].startswith("NV01_MEMORY_") and a["cls"] != "NV01_MEMORY_VIRTUAL"]
    check(len(dmas) == len(mems) and all(d["status"] == 0 and d["of"] == m["cls"] for d, m in zip(dmas, mems)),
          f"every memory object mapped into the GPU VA space ({len(dmas)})")
    va = [d["va"] for d in dmas]
    # ring buffer, two error notifiers, local memory, code arena, init push buffer, then the test's four buffers
    code_va, src, vram, back, work = va[4], va[6], va[7], va[8], va[9]

    defined = {c: methods(os.path.join(tree, "src/common/sdk/nvidia/inc/class", h), PREFIX[c]) for c, h in CLS.items()}
    meth = [e for e in ev if e["ev"] == "method"]
    bad = sorted({(e["cls"], e["m"]) for e in meth if e["m"] not in defined.get(e["cls"], {})})
    used = sorted({f"{CLS.get(e['cls'], hex(e['cls']))[:-2].upper()}.{defined.get(e['cls'], {}).get(e['m'], hex(e['m']))}"
                   for e in meth})
    check(meth and not bad, f"all {len(meth)} methods are defined by NVIDIA's Pascal class headers "
          f"({len(used)} kinds: {', '.join(used)}){'; undefined: ' + str(bad) if bad else ''}")
    so = {(e["subch"], e["v"]) for e in meth if e["m"] == 0}
    check(so == {(1, 0xc1c0), (4, 0xc1b5)}, f"SET_OBJECT: compute on subchannel 1, copy on 4 ({sorted(so)})")

    cps = [e for e in ev if e["ev"] == "copy"]
    check([(c["src"], c["dst"], c["bytes"], c["lines"], c["launch_dma"]) for c in cps]
          == [(src, vram, 65536, 1, 0x186), (vram, back, 65536, 1, 0x186)],
          "two copies of 65,536 bytes: system memory to VRAM and back, pitch layout, non-pipelined, flushed")

    la = [e for e in ev if e["ev"] == "launch"]
    kernel = open(smoke, "rb").read()
    check(len(la) == 1, "one launch")
    if la:
        L = la[0]
        expect = {"program": code_va, "program_offset": 0, "code_readable": 1, "code0": kernel[:8].hex(),
                  "grid": [2, 1, 1], "block": [64, 1, 1], "regs": 8, "smem": 0, "barriers": 1, "cb0": work + 0x100,
                  "cb0_size": 0x150, "cb0_block": [64, 1, 1], "cb0_grid": [2, 1, 1],
                  "cb0_windows": [0xfe000000, 0xff000000], "param0": work + 0x8000, "param1": 7,
                  "qmd_version": [2, 1], "release0": 1, "release0_size": 1, "sm_global_caching": 1, "qmd_va": work}
        diff = {k: (L.get(k), v) for k, v in expect.items() if L.get(k) != v}
        check(not diff, "the QMD, decoded with NVIDIA's V02_01 fields: program in the code arena at the smoke "
              "kernel's first bytes, grid 2 x 64, 8 registers, constant bank 0 with block, grid, windows and both "
              f"parameters, release0 one word{'; differ: ' + str(diff) if diff else ''}")
    rel = [e for e in ev if e["ev"] == "sem_release"]
    check(end["releases"] == len(rel) + 1 and len(rel) == 5,
          f"semaphores: {len(rel)} host releases (two inits, two copies, after the launch) and the QMD's release0")
    print(f"{len(fails)} failed" if fails else "all checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
