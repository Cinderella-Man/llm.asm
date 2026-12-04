#!/usr/bin/env python3
"""gp10x_chat's inputs for prompts that are not a multiple of 4 tokens (LA87, with LA85): the files the program's
--inputs mode wrote for a census's message (and its reply ids, as if drawn) against what Miner Llama uploaded in every
pass of that census, card by card and upload by upload: every prompt pass (4 tokens, then the last pass of the 1 to 4
tokens left) and every reply pass within the lists' reach (s + n < 2,048).

  chat_tails.py <work> <run> <made dir> <copies.tsv>

<work>: the censuses as list_rules.py takes them (r15w1 for the buffers' numbering, kernel_named.tsv,
kernel_structs.tsv); <run>: the census (uploads/index.tsv kept). The made files: pin_p<pass>_c<card>_<input>.bin for
the prompt's passes, p<reply pass>_c<card>.bin (the card's inputs one after another) for the reply's. Each upload is
compared byte for byte, but the embeddings and n-gram rows (card 0's slots of 4 x 10,240 bytes in copies.tsv), which
only by their size: the desk's shards hold the rows of census r15's tokens only.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "launch_census"))
import list_rules as lr  # noqa: E402
import lists_kinds as lk  # noqa: E402

ROWS_STRIDE = 40960


def main():
    work, run_name, made, copies = sys.argv[1:5]
    lay = lr.Layouts(os.path.join(work, "kernel_named.tsv"), os.path.join(work, "kernel_structs.tsv"))
    ref, run = lk.reread(lr.load_runs(work, lay, ["r15w1", run_name]))
    rows_slots = []
    for ln in open(copies, encoding="utf-8"):
        f = ln.split()
        if f and f[0] != "card" and int(f[3]) == ROWS_STRIDE:
            rows_slots.append((int(f[0]), int(f[1]), int(f[2])))
    idx = {}
    for ln in open(os.path.join(run.dir, "uploads", "index.tsv"), encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        idx[(int(f[1]), int(f[3], 16))] = os.path.join(run.dir, "uploads", f[5])
    win = lk.pass_windows(run.dir)
    n_same = n_rows = n_pass_p = n_pass_r = 0
    bad = []
    p = j = 0
    shapes = []
    for kk, (n, s, what) in enumerate(run.info):
        if what == "warm":
            continue
        if s + n >= 2048:
            break
        reply = what == "reply"
        if reply:
            j += 1
            if not os.path.exists(os.path.join(made, f"p{j:02d}_c0.bin")):
                break                                   # past the reply ids given
            n_pass_r += 1
        else:
            n_pass_p += 1
            if s + n == run.n_prompt:
                shapes.append(f"the last prompt pass {n} token{'s' if n > 1 else ''} at {s}")
        for c in range(9):
            ups = [(d[:2], open(fn, "rb").read()) for d, fn in lk.pass_uploads(run, win, c, kk, idx)]
            if reply:
                blob = open(os.path.join(made, f"p{j:02d}_c{c}.bin"), "rb").read()
                got, o = [], 0
                for _, v in ups:
                    got.append(blob[o:o + len(v)])
                    o += len(v)
                if o != len(blob):
                    bad.append(f"reply pass {j} card {c}: the port wrote {len(blob)} bytes, Miner Llama uploaded {o}")
                    continue
            else:
                got = []
                for e in range(len(ups)):
                    fn = os.path.join(made, f"pin_p{p:02d}_c{c}_{e}.bin")
                    got.append(open(fn, "rb").read() if os.path.exists(fn) else None)
                extra = os.path.join(made, f"pin_p{p:02d}_c{c}_{len(ups)}.bin")
                if os.path.exists(extra):
                    bad.append(f"prompt pass {p} card {c}: the port wrote more inputs than Miner Llama's {len(ups)}")
            for e, ((d, v), g) in enumerate(zip(ups, got)):
                where = f"{'reply' if reply else 'prompt'} pass {j if reply else p} ({n} at {s}) card {c} input {e}"
                if g is None:
                    bad.append(f"{where}: not written")
                elif any(c == rc and d[0] == rr and d[1] >= rb and (d[1] - rb) % ROWS_STRIDE == 0
                         for rc, rr, rb in rows_slots):
                    if len(g) != len(v):
                        bad.append(f"{where}: {len(g)} bytes of rows, Miner Llama {len(v)}")
                    n_rows += 1
                elif g != v:
                    bad.append(f"{where}: {len(g)} bytes, not Miner Llama's {len(v)}")
                else:
                    n_same += 1
        if not reply:
            p += 1
    ok = not bad and n_pass_p == -(-run.n_prompt // 4)
    print(f"{'ok  ' if ok else 'FAIL'}  {os.path.basename(run_name)}: {run.n_prompt}-token prompt in {n_pass_p} passes "
          f"({'; '.join(shapes)}), {n_pass_r} reply passes: {n_same} card-inputs byte for byte Miner Llama's, "
          f"{n_rows} row inputs of the right size")
    for b in bad[:12]:
        print("      " + b)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
