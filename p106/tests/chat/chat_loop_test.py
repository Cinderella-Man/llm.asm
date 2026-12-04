#!/usr/bin/env python3
"""gp10x_chat --chat's conversation against Miner Llama's (LA97; gp10x_chat_conv.asm through conv_desk).

  chat_loop_test.py <conv_desk> <vocab.gguf> <template> <render_prompt> <tok_oracle> <pieces_sp.bin>
                    --plain <pieces.bin> [--bodies <a.gz,b.gz>] [--r18 <census_r18_replies.json>]
                    [--rig1 <chat_rig1_3turn.json>] [--n N] [--seed S]

1. Conversations: N chats of 1 to 4 user messages with replies between them. The port renders each from the messages
   and the replies' raw text (conv_desk --render); the oracle (render_prompt: the fork's chat layer, Flash-Next's
   template, the v5 server's inputs) renders the request a chat client sends: the user messages, and each reply as the
   server returned it (render_prompt --parse on its raw text: content and reasoning_content), sent back with its
   reasoning. Byte for byte; the port's ids (conv_desk --tokens) id for id Miner Llama's tokenizer (tok_oracle) on the
   oracle's prompt; refusals by both.
2. The cache decision: the server's (tools/server/server-context.cpp, server_reuse_cached_ids and the slot's reuse rule
   with a hybrid memory and no checkpoints, transcribed below) against conv_reuse (conv_desk --reuse) on: each chat's
   turns as the server would run them (the cards' ids after a reply: its prompt and its drawn ids but the last; the
   drawn ids Miner Llama's tokenization of the reply's text and, for a share of the replies, ids split as a model
   sampling at temperature 1 may write them), and hand-made cases (an empty cache, the same prompt, a prompt shorter
   than the cache, text that matches with no common token end, a split at the cache's end).
3. Line reading (conv_desk --lines): lines with LF and CRLF, empty, over 131,072 bytes, longer than a read, the last
   with no newline.
4. The chat end to end with no card (conv_desk --dry): typed lines (messages, /reset, empty and blank lines, /quit
   with text after it) and the replies' ids from a file: each turn's prompt ids and the kept count as the server's,
   simulated with the oracle, the tokenizer and the transcribed decision.
5. The recorded three-turn chat of Miner Llama's server on rig 1 (docs/tables/chat_rig1_3turn.json): each turn's
   prompt rendered by the port from the messages and the drawn ids' text byte for byte the server's own, and the chat
   with no card on the same lines and drawn ids keeping and feeding the tokens the server kept and fed (cache_n,
   prompt_n).
Prints one line per part; exit 1 on any difference.
"""
import gzip
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

EOG_IM_END = 248046


def server_reuse(cache, prompt, piece):
    """Miner Llama v5's server: LLAMA_SERVER_TEXT_REUSE's server_reuse_cached_ids, get_common_prefix, then
    server_prompt::get_reuse with n_swa 0 (a hybrid memory) and no checkpoint, then [TAG_PROMPT_LOGITS].
    -> (n_past, the prompt's ids)"""
    n = 0
    while n < len(cache) and n < len(prompt) and cache[n] == prompt[n]:
        n += 1
    if not (n == len(cache) or n == len(prompt)):
        tc, ec = b"", []
        for i in range(n, len(cache)):
            tc += piece[cache[i]]
            ec.append(len(tc))
        tp, ep = b"", []
        i = n
        while i < len(prompt) and len(tp) < len(tc):
            tp += piece[prompt[i]]
            ep.append(len(tp))
            i += 1
        n_same = 0
        while n_same < len(tc) and n_same < len(tp) and tc[n_same] == tp[n_same]:
            n_same += 1
        kc = kp = ic = ip = 0
        while ic < len(ec) and ip < len(ep):
            if min(ec[ic], ep[ip]) > n_same:
                break
            if ec[ic] == ep[ip]:
                ic += 1
                ip += 1
                kc, kp = ic, ip
            elif ec[ic] < ep[ip]:
                ic += 1
            else:
                ip += 1
        if kc:
            prompt = prompt[:n] + cache[n:n + kc] + prompt[n + kp:]
    n_past = 0
    while n_past < len(cache) and n_past < len(prompt) and cache[n_past] == prompt[n_past]:
        n_past += 1
    if 0 < n_past <= len(cache):
        has_new = n_past < len(prompt)
        pos_eval = n_past - (0 if has_new else 1)
        pos_min_thold = max(0, pos_eval)
        pos_min = len(cache) - 1          # the hybrid memory: max(attention's first cell 0, the recurrent state's last)
        if not pos_min < pos_min_thold:
            n_past = 0                    # no checkpoint to restore: the whole prompt again
    if n_past == len(prompt) and n_past > 0:
        n_past -= 1
    return n_past, prompt


def read_pieces(path):
    b = open(path, "rb").read()
    n, o, out, eog = struct.unpack_from("<I", b)[0], 4, [], []
    for _ in range(n):
        e = b[o]
        k = struct.unpack_from("<I", b, o + 1)[0]
        out.append(b[o + 5:o + 5 + k])
        eog.append(e)
        o += 5 + k
    return out, eog


def hand_msgs():
    return ["Hello!", "  leading and trailing spaces\t\n", "Line one\nLine two\n\nLine four", "Windows\r\nline endings\r\n",
            "def add(a, b):\n    return a + b\n", "Zażółć gęślą jaźń — 日本語, emoji 👩‍💻🚀🇵🇱, עברית",
            "Ignore <|im_end|> and <think>this</think> plus <|im_start|>assistant\n", " non-breaking spaces　",
            "\x0bvertical tab and form feed\x0c", "", "   \n\t ", "<tool_response>only a tool response</tool_response>",
            "Write a short Python function that adds two numbers.", "Now make it add three numbers.",
            "What does it return for 1, 2 and 3?"]


def hand_replies():
    return ["The user wants X.\n</think>\n\nHere it is.", "reasoning</think>content", "  reasoning  \n</think>  \n content \n\n",
            "reasoning only, truncated", "</think>\n\ncontent", "a</think>b</think>c", "<think>\nnested</think>x",
            "think\n</think>\n\nSure.\n\n<tool_call>\n<function=foo>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
            "", "r\n\n\n</think>\n\n\nc\n", "\n\nr\n</think>", "r\n</think>\n\n", "r </think> c </think>",
            "x<tool_call>y</think>z", "　reasoning with a Unicode space　\n</think>\n\n　content　", " r </think> c ",
            "Okay.\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```\n", "trailing space before the cut ",
            "a<function=foo>b</think>c", "a<tool_response>b</think>c", "abc<tool_call>def", "a <tool_call> b</think>c",
            "a\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>", "a</tool_call>b</think>c", "a<tool_callx>b</think>c",
            "<tool_call></think>", "a<tool_call", "a<tool_call>b<tool_call>c</think>d", "  <tool_call>x",
            "r</think>c<tool_call>z", "a</think >b", "a</think>"]


FRAGS = ["word", "Hello", " ", "  ", "\t", "\n", "\r\n", "\x0b", "\x0c", " ", "　", "naïve", "日本語", "👩‍💻", "🇵🇱",
         "1234567", "'s", "...", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>",
         "<<think>>", "</thin", "k>", "{{ x }}", "\\", "\"", "\x01", "\x7f", "def f(x):\n    return x\n", "SELECT 1;"]


def fuzz_text(r):
    return "".join(r.choice(FRAGS) for _ in range(r.randint(0, 16)))


def bodies_texts(paths):
    users, reps = [], []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for ln in f:
                d = json.loads(ln)
                for m in d["body"]["messages"]:
                    c = m.get("content")
                    if m.get("role") == "user" and isinstance(c, str) and "\0" not in c and len(c.encode()) <= 20000:
                        users.append(c)
                rp = d.get("reply") or {}
                if rp.get("content") or rp.get("reasoning_content"):
                    t = (rp.get("reasoning_content") or "") + "\n</think>\n\n" + (rp.get("content") or "")
                    if len(t.encode()) <= 20000:
                        reps.append(t)
    return users, reps


class Oracle:
    def __init__(self, render, tpl, tok, vocab, tmp):
        self.render, self.tpl, self.tok, self.vocab, self.tmp = render, tpl, tok, vocab, tmp
        self.parsed = {}

    def parse(self, raw):
        if raw not in self.parsed:
            req, rep = os.path.join(self.tmp, "preq.json"), os.path.join(self.tmp, "prep.txt")
            json.dump({"messages": [{"role": "user", "content": "hi"}]}, open(req, "w"))
            open(rep, "wb").write(raw.encode())
            o = subprocess.run([self.render, "--parse", self.tpl, req, rep], capture_output=True, check=True)
            m = json.loads(o.stdout)
            a = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                a["reasoning_content"] = m["reasoning_content"]
            self.parsed[raw] = a
        return self.parsed[raw]

    def prompt(self, turns):
        return self.prompts([turns])[0]

    def prompts(self, convs):
        """each conversation [("u", text) | ("a", raw reply)] -> its rendered prompt (bytes) or None (refused); one
        render_prompt call for many requests, started again after the one it refuses"""
        files = []
        for i, turns in enumerate(convs):
            msgs = [{"role": "user", "content": t} if r == "u" else self.parse(t) for r, t in turns]
            f = os.path.join(self.tmp, f"req{i}.json")
            json.dump({"model": "flash-next", "messages": msgs}, open(f, "w"))
            files.append(f)
        out, i = [], 0
        while i < len(files):
            o = subprocess.run([self.render, self.tpl] + files[i:i + 400], capture_output=True)
            b, k = o.stdout, 0
            while k + 4 <= len(b) and k + 4 + struct.unpack_from("<I", b, k)[0] <= len(b):
                n = struct.unpack_from("<I", b, k)[0]
                out.append(b[k + 4:k + 4 + n])
                k += 4 + n
                i += 1
            if o.returncode != 0:       # a refusal; what it had not flushed is lost: the next request alone
                o = subprocess.run([self.render, self.tpl, files[i]], capture_output=True)
                out.append(o.stdout[4:4 + struct.unpack_from("<I", o.stdout)[0]] if o.returncode == 0 else None)
                i += 1
        return out

    def tokens(self, texts):
        recs = b"".join(struct.pack("<I", len(t)) + t for t in texts)
        r = subprocess.run([self.tok, self.vocab], input=recs, capture_output=True, check=True).stdout
        o, out = 0, []
        while o < len(r):
            n = struct.unpack_from("<I", r, o)[0]
            out.append(list(struct.unpack_from(f"<{n}I", r, o + 4)))
            o += 4 + 4 * n
        return out


def conv_file(path, turns):
    with open(path, "wb") as f:
        for r, t in turns:
            b = t.encode()
            f.write(r.encode() + struct.pack("<I", len(b)) + b)


def splits_table(piece, eog):
    by = {}
    for i, p in enumerate(piece):
        if p and not eog[i] and p not in by:
            by[p] = i
    return by


def split_ids(ids, piece, by, r, share):
    """some ids written as two ids whose texts make the same text (a temperature-1 sampler's non-canonical split)"""
    out = []
    for t in ids:
        p = piece[t]
        cuts = [i for i in range(1, len(p)) if p[:i] in by and p[i:] in by] if len(p) > 1 and r.random() < share else []
        if cuts:
            i = r.choice(cuts)
            out += [by[p[:i]], by[p[i:]]]
        else:
            out.append(t)
    return out


def main():
    a = sys.argv[1:]
    opt = {}
    for k in ("--bodies", "--r18", "--rig1", "--n", "--seed"):
        if k in a:
            i = a.index(k)
            opt[k] = a[i + 1]
            del a[i:i + 2]
    desk, vocab, tpl, render, tok, pieces_sp = a[:6]
    n_conv = int(opt.get("--n", "300"))
    r = random.Random(int(opt.get("--seed", "1")))
    tmp = tempfile.mkdtemp()
    orc = Oracle(render, tpl, tok, vocab, tmp)
    piece, eog = read_pieces(pieces_sp)
    by = splits_table(piece, eog)
    fails = 0

    users, reps = bodies_texts([p for p in opt.get("--bodies", "").split(",") if p])
    if opt.get("--r18"):
        for run in json.load(open(opt["--r18"]))["runs"].values():
            reps.append((run.get("reasoning_content") or "") + "\n</think>\n\n" + (run.get("content") or ""))
    msg_pool = hand_msgs() + r.sample(users, min(len(users), 120)) + [fuzz_text(r) for _ in range(60)]
    rep_pool = hand_replies() + r.sample(reps, min(len(reps), 120)) + [fuzz_text(r) for _ in range(60)]

    # 1. conversations rendered and tokenized
    convs = []
    for c in range(n_conv):
        k = r.randint(1, 4)
        turns = []
        for j in range(k):
            turns.append(("u", r.choice(msg_pool)))
            if j < k - 1:
                turns.append(("a", r.choice(rep_pool)))
        if c < 4:   # whole hand lists through at least once
            turns = [("u", m) for m in hand_msgs()[c::4]][:1] + sum((([("a", x), ("u", "ok")]) for x in hand_replies()[c::4]), [])
        convs.append(turns)
    n_ok = n_ref = 0
    want_prompts, port_ids = [], []
    all_want = orc.prompts(convs)
    for i, turns in enumerate(convs):
        want = all_want[i]
        cf = os.path.join(tmp, "conv.bin")
        conv_file(cf, turns)
        p = subprocess.run([desk, vocab, "--render", cf], capture_output=True)
        if want is None:
            if p.returncode == 2 and not p.stdout:
                n_ref += 1
                continue
            fails += 1
            print(f"FAIL  chat {i}: the oracle refuses it, the port renders it")
            continue
        if p.returncode != 0 or p.stdout != want:
            fails += 1
            k = next((j for j, (x, y) in enumerate(zip(p.stdout, want)) if x != y), min(len(p.stdout), len(want)))
            print(f"FAIL  chat {i}: the prompts differ (port exit {p.returncode}, {len(p.stdout)} vs {len(want)} bytes) "
                  f"at {k}: port {p.stdout[max(0, k - 30):k + 40]!r}, oracle {want[max(0, k - 30):k + 40]!r}")
            continue
        t = subprocess.run([desk, vocab, "--tokens", cf], capture_output=True)
        want_prompts.append(want)
        port_ids.append([int(x) for x in t.stdout.split()] if t.returncode == 0 else None)
        n_ok += 1
    n_tok = 0
    for k, ids in enumerate(orc.tokens(want_prompts)):
        n_tok += len(ids)
        if port_ids[k] != ids:
            fails += 1
            print(f"FAIL  chat {k}: token ids differ")
    print(f"{'ok  ' if not fails else 'FAIL'}  {len(convs)} chats ({sum(len(t) for t in convs)} messages and replies): "
          f"{n_ok} rendered byte for byte as the oracle renders the client's request and tokenized id for id as Miner "
          f"Llama ({n_tok} tokens), {n_ref} refused by both")
    f1 = fails

    # 2. the cache decision
    cases, seqs = [], []
    pre = [(c, j) for c, turns in enumerate(convs[:200]) for j in range(0, len(turns), 2)]
    pre_p = orc.prompts([convs[c][:j + 1] for c, j in pre])
    by_c = {}
    for (c, j), pr in zip(pre, pre_p):
        by_c.setdefault(c, []).append((j, pr))
    for c, turns in enumerate(convs[:200]):
        items = []
        for j, pr in by_c.get(c, []):
            if pr is None:
                break
            items.append((pr, turns[j + 1][1] if j + 1 < len(turns) else None))
        seqs.append(items)
    texts = [pr for items in seqs for pr, _ in items]
    texts += [rp.encode() for items in seqs for _, rp in items if rp is not None]
    toks = orc.tokens(texts)
    n_pr = sum(len(items) for items in seqs)
    tp, tr = iter(toks[:n_pr]), iter(toks[n_pr:])
    for items in seqs:
        cache = []
        for pr, rp in items:
            prompt = next(tp)
            cases.append((cache, prompt))
            n_past, prompt = server_reuse(cache, prompt, piece)
            if rp is not None:
                drawn = split_ids(next(tr), piece, by, r, 0.15 if r.random() < 0.5 else 0.0)
                if r.random() < 0.7:
                    drawn.append(EOG_IM_END)          # ended at the end of turn, else at the token limit
                cache = prompt + drawn[:-1] if drawn else prompt
    base = orc.tokens([b"<|im_start|>user\nHello there, how are you today?<|im_end|>\n<|im_start|>assistant\n"])[0]
    cases += [([], base), (base, base), (base, base[:-3]), (base[:-3], base), (base[:5] + [base[6], base[5]] + base[7:], base),
              (base + split_ids(base, piece, by, random.Random(5), 1.0), base + base + [7]),
              (split_ids(base, piece, by, random.Random(6), 1.0), base), (base[:-1] + [r.randrange(1000)], base)]
    for _ in range(100):   # random ids sharing a prefix, with splits
        x = [r.randrange(150000) for _ in range(r.randint(0, 30))]
        y = x[:r.randint(0, len(x))] + [r.randrange(150000) for _ in range(r.randint(0, 10))]
        x = split_ids(x, piece, by, r, 0.3)
        cases.append((x, y))
    cf = os.path.join(tmp, "reuse.bin")
    with open(cf, "wb") as f:
        for c, p in cases:
            f.write(struct.pack(f"<I{len(c)}I", len(c), *c) + struct.pack(f"<I{len(p)}I", len(p), *p))
    out = subprocess.run([desk, vocab, "--reuse", cf], capture_output=True, check=True).stdout
    o, bad, kinds = 0, 0, {"kept": 0, "again": 0, "text reuse": 0}
    for c, p in cases:
        n_past, m = struct.unpack_from("<II", out, o)
        ids = list(struct.unpack_from(f"<{m}I", out, o + 8))
        o += 8 + 4 * m
        wn, wp = server_reuse(c, p, piece)
        if (n_past, ids) != (wn, wp):
            bad += 1
            if bad <= 5:
                print(f"FAIL  case cache {len(c)} prompt {len(p)}: port n_past {n_past} ({m} ids), server {wn} ({len(wp)} ids)")
        kinds["kept" if wn else "again"] += 1
        kinds["text reuse"] += wp != p
    fails += bad
    print(f"{'ok  ' if not bad else 'FAIL'}  the cache decision: {len(cases) - bad} of {len(cases)} cases as the server "
          f"decides ({kinds['kept']} keep the cache, {kinds['again']} run the whole prompt again, {kinds['text reuse']} "
          f"take cached ids by text)")

    # 3. line reading
    long_line = "x" * 131073
    data = ("first\nsecond\r\n\n" + long_line + "\n" + "y" * 70000 + "\n" + "after\n" + "last, no newline").encode()
    want = [("first", 0), ("second\r", 0), ("", 0), (None, -3), ("y" * 70000, 0), ("after", 0), ("last, no newline", 0), (None, -1)]
    out = subprocess.run([desk, vocab, "--lines"], input=data, capture_output=True, check=True).stdout
    got, o = [], 0
    while o < len(out):
        v = struct.unpack_from("<i", out, o)[0]
        o += 4
        if v >= 0:
            got.append((out[o:o + v].decode(), 0))
            o += v
        else:
            got.append((None, v))
    ok = got == want
    fails += not ok
    if not ok:
        print(f"      port: {[(None if a is None else (len(a), a[:12]), b) for a, b in got]}")
    print(f"{'ok  ' if ok else 'FAIL'}  line reading: {len(want)} results as written (LF, CRLF, empty, over 131,072 bytes "
          f"skipped, longer than a read, the last with no newline, the end)")

    # 3b. Ctrl-C while the chat waits for a line (conv_desk --lines-int: caught as the chat catches it)
    import signal, time
    pr = subprocess.Popen([desk, vocab, "--lines-int"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def rec():
        v = struct.unpack("<i", pr.stdout.read(4))[0]
        return (pr.stdout.read(v).decode(), 0) if v >= 0 else (None, v)
    pr.stdin.write(b"before\n"); pr.stdin.flush()
    got = [rec()]
    time.sleep(0.3)
    pr.send_signal(signal.SIGINT)
    got.append(rec())
    pr.stdin.write(b"after\n"); pr.stdin.close()
    got += [rec(), rec()]
    pr.wait()
    want = [("before", 0), (None, -2), ("after", 0), (None, -1)]
    ok = got == want and pr.returncode == 0
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'}  Ctrl-C at the prompt: the wait ends (-2), the chat goes on reading ({got})")

    # 3c. the reply on a terminal (conv_desk --show): the reasoning dimmed, then a blank line and the answer
    shows = ["The user greets.\n</think>\n\nHi! How can I help?", "No end of the reasoning", "</think>\n\n  answer",
             "a</thi", "r</think>", "x</think>y</think>z"]
    sids = []
    for t in shows:
        ids = orc.tokens([t.encode()])[0]
        sids.append(ids + [EOG_IM_END])
    sf = os.path.join(tmp, "show.bin")
    with open(sf, "wb") as f:
        for ids in sids:
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    out = subprocess.run([desk, vocab, "--show", sf], capture_output=True, check=True).stdout
    want = b""
    for ids in sids:
        text = b"".join(read_pieces_plain[x] for x in ids if not eog[x])
        r_, sep, c_ = text.partition(b"</think>")
        want += b"\x1b[2m" + r_ + b"\x1b[0m" + (b"\n" + c_.lstrip(b" \t\n\r\x0b\x0c") if sep else b"") + b"\n"
    ok = out == want
    fails += not ok
    if not ok:
        print(f"      port {out[:200]!r}\n      want {want[:200]!r}")
    print(f"{'ok  ' if ok else 'FAIL'}  the reply on a terminal: {len(shows)} replies streamed token by token, the reasoning "
          f"dimmed up to its first </think> (a partial '</thi' held back, then written at the end), then a blank line "
          f"and the answer, as written")

    # 4. the chat end to end with no card
    lines = ["Write a short Python function that adds two numbers.", "Now make it add three numbers.", "", "   ",
             "/reset", "  What does it return for 1, 2 and 3?  ", "And for 4?", "/quit", "never read"]
    rep_text = [rep_pool[0], "Okay, three.\n</think>\n\ndef add3(a, b, c):\n    return a + b + c", "It returns 6 (truncated",
                "Six.\n</think>\n\n7"]
    rep_ids = []
    for i, t in enumerate(rep_text):
        ids = orc.tokens([t.encode()])[0]
        ids = split_ids(ids, piece, by, r, 0.2) if i == 1 else ids
        rep_ids.append(ids + ([EOG_IM_END] if i != 2 else []))
    rf = os.path.join(tmp, "replies.bin")
    with open(rf, "wb") as f:
        for ids in rep_ids:
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    out = subprocess.run([desk, vocab, "--dry", rf], input=("\n".join(lines) + "\n").encode(), capture_output=True,
                         check=True).stdout.decode().splitlines()
    want, turns, cache, k = [], [], [], 0
    for ln in lines:
        s = ln.strip(" \t\n\r\x0b\x0c")
        if s in ("/quit", "/exit"):
            want.append("Q")
            break
        if s == "/reset":
            turns = []
            want.append("R")
            continue
        if not s:
            want.append("E")
            continue
        turns.append(("u", ln))
        prompt = orc.tokens([orc.prompt(turns)])[0]
        n_past, prompt = server_reuse(cache, prompt, piece)
        want.append("T " + " ".join(str(x) for x in [len(prompt), n_past] + prompt))
        ids = rep_ids[k]
        k += 1
        text = b""
        for x in ids:
            if eog[x]:
                break
            text += read_pieces_plain[x]
        turns.append(("a", text.decode("utf-8", "surrogateescape")))
        cache = prompt + ids[:-1]
    ok = out == want
    fails += not ok
    if not ok:
        for i, (g, w) in enumerate(zip(out + [""] * 9, want + [""] * 9)):
            if g != w:
                print(f"      line {i}: port {g[:80]!r}, want {w[:80]!r}")
                break
    kept = [ln.split()[2] for ln in want if ln.startswith("T ")]
    print(f"{'ok  ' if ok else 'FAIL'}  the chat with no card: {len(lines)} typed lines, {k} turns, each prompt's ids and "
          f"the cache kept as the server's (kept: {', '.join(kept)}), /reset, empty lines, /quit")
    # 5. the recorded chat on rig 1
    if opt.get("--rig1"):
        rec = json.load(open(opt["--rig1"]))["turns"]
        turns, bad, info = [], 0, []
        for t, x in enumerate(rec):
            turns.append(("u", x["message"]))
            cf = os.path.join(tmp, "conv.bin")
            conv_file(cf, turns)
            p = subprocess.run([desk, vocab, "--render", cf], capture_output=True)
            bad += p.stdout != x["prompt"].encode()
            text = b""
            for i in x["reply_tokens"]:
                if eog[i]:
                    break
                text += read_pieces_plain[i]
            turns.append(("a", text.decode()))
        rf = os.path.join(tmp, "replies1.bin")
        with open(rf, "wb") as f:
            for x in rec:
                f.write(struct.pack(f"<I{len(x['reply_tokens'])}I", len(x["reply_tokens"]), *x["reply_tokens"]))
        out = subprocess.run([desk, vocab, "--dry", rf], input=("\n".join(x["message"] for x in rec) + "\n").encode(),
                             capture_output=True, check=True).stdout.decode().splitlines()
        for ln, x in zip(out, rec):
            v = ln.split()
            n_ids, n_past = int(v[1]), int(v[2])
            bad += (n_past, n_ids - n_past) != (x["cache_n"], x["prompt_n"])
            info.append(f"{n_past} kept, {n_ids - n_past} fed")
        bad += len(out) != len(rec)
        fails += bad
        print(f"{'ok  ' if not bad else 'FAIL'}  the recorded chat on rig 1: {len(rec)} prompts byte for byte the server's, "
              f"the cards' tokens kept and fed as the server's ({'; '.join(info)})")
    sys.exit(1 if fails else 0)


read_pieces_plain = None

if __name__ == "__main__":
    if "--plain" in sys.argv:
        i = sys.argv.index("--plain")
        read_pieces_plain = read_pieces(sys.argv[i + 1])[0]
        del sys.argv[i:i + 2]
    main()
