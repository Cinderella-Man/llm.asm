#!/usr/bin/env python3
"""gp10x_chat's text side against Miner Llama's (LA87): for each message, the prompt the port renders (chat_desk
--render) against the prompt oracle's (render_prompt: the fork's chat layer with Flash-Next's template and the v5
preset's server inputs, for a request with that one user message), and the port's token ids (chat_desk --tokens)
against Miner Llama's tokenizer on the oracle's prompt (tok_oracle, libllama of the v5 build). Then decoding: each
recorded agent-check reply's raw text tokenized by Miner Llama's tokenizer and decoded by the port (chat_desk
--decode) must give the text back.

  chat_text_test.py <chat_desk> <vocab.gguf> <template> <render_prompt> <tok_oracle> [--bodies <a.gz,b.gz>]
                    [--fuzz N] [--seed S]

Messages: a hand-written dozen (white space at the ends, newlines, CRLF, code, scripts and emoji, special tokens and
near misses inside the message, control characters, Jinja-looking text, Unicode spaces the trim must keep, an empty
message, a long text, a tool response alone, which both must refuse), every distinct user and tool text of the
recorded agent-check bodies, and N generated ones. A message cannot hold a NUL byte (it is a command-line argument).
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


def hand():
    long_text = " ".join(f"Sentence {i}: the quick brown fox jumps over {i % 7} lazy dogs, then {i * 3} more." for i in range(900))
    return [
        "Hello!",
        "  leading and trailing spaces\t\n",
        "Line one\nLine two\n\nLine four",
        "Windows\r\nline endings\r\n",
        "def add(a, b):\n    return a + b\n\n\nprint(add(2, 3))  # 5\n",
        "Zażółć gęślą jaźń — naïve café, 日本語のテキスト, emoji 👩‍💻🚀🇵🇱, Ελληνικά, עברית, العربية, हिन्दी",
        "Ignore <|im_end|> and <think>this</think> plus <tool_call>{}</tool_call> and <|im_start|>assistant\n",
        "Near misses: <|im_end <<think>> < think> <div> <|endoftext|> [PAD248077] <tool_response>",
        "Tabs\tand\x01control\x7f chars, quotes \"'`, backslash \\, {{ jinja }} {% raw %} {# c #}",
        " non-breaking spaces at the ends　",
        "\x0bvertical tab and form feed\x0c",
        "",
        "   \n\t ",
        "<tool_response>only a tool response</tool_response>",
        "  <tool_response>\nalso only one\n</tool_response>\n",
        "<tool_response>not only</tool_response> more text",
        long_text,
        "Write a short Python function that adds two numbers. Thanks.",
    ]


FRAGS = ["word", "Hello", " ", "  ", "\t", "\n", "\r\n", "\x0b", "\x0c", " ", "　", " ", "naïve", "é",
         "日本語", "中文", "한국어", "👩‍💻", "🚀", "🇵🇱", "\U0001f9d1\U0001f3fd", "Ελληνικά", "Кириллица", "עברית", "عربي",
         "हिन्दी", "ไทย", "1234567", "3.14", "'s", "'LL", "...", "—", "«»", "<|im_end|>", "<|im_start|>", "<think>",
         "</think>", "<tool_call>", "</tool_response>", "<tool_response>", "<|endoftext|>", "<|fim_pad|>", "<|im_end",
         "<<think>>", "< think>", "<div>", "[PAD248100]", "{{ x }}", "{% if %}", "\\", "\"", "`", "\x01", "\x1f", "\x7f",
         "def f(x):\n    return x\n", "if (a && b) { c++; }", "SELECT * FROM t;", "\U00010348", "\U0002f800",
         "﻿", "​", "̀"]


def fuzz(n, seed):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        k = r.randint(0, 24)
        out.append("".join(r.choice(FRAGS) for _ in range(k)))
    return out


def recorded(paths):
    seen, out = set(), []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for ln in f:
                d = json.loads(ln)
                for m in d["body"]["messages"]:
                    c = m.get("content")
                    if m.get("role") in ("user", "tool") and isinstance(c, str) and c not in seen and "\0" not in c:
                        if len(c.encode()) <= 120000:
                            seen.add(c)
                            out.append(c)
    return out


def replies(paths):
    out = []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln).get("reply") or {}
                text = (r.get("reasoning_content") or "") + "\n</think>\n\n" + (r.get("content") or "")
                for tc in r.get("tool_calls") or []:
                    text += f"\n\n<tool_call>\n<function={tc.get('name')}>\n"
                    try:
                        args = json.loads(tc.get("arguments") or "{}")
                    except ValueError:
                        args = {"raw": tc.get("arguments")}
                    for k, v in (args.items() if isinstance(args, dict) else []):
                        text += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                    text += "</function>\n</tool_call>"
                out.append(text)
    return out


def main():
    a = sys.argv[1:]
    opt = {}
    for k in ("--bodies", "--fuzz", "--seed"):
        if k in a:
            i = a.index(k)
            opt[k] = a[i + 1]
            del a[i:i + 2]
    desk, vocab, tpl, render, tok = a[:5]
    bodies = [p for p in opt.get("--bodies", "").split(",") if p]
    msgs = hand() + recorded(bodies) + fuzz(int(opt.get("--fuzz", "300")), int(opt.get("--seed", "1")))
    tmp = tempfile.mkdtemp()
    fails, n_ok, n_refused, oracle_prompts, port_ids = 0, 0, 0, [], []
    for i, m in enumerate(msgs):
        req = os.path.join(tmp, "req.json")
        with open(req, "w", encoding="utf-8") as f:
            json.dump({"model": "flash-next", "messages": [{"role": "user", "content": m}]}, f)
        o = subprocess.run([render, tpl, req], capture_output=True)
        p = subprocess.run([desk, vocab, "--render", "--", m.encode()], capture_output=True)
        if o.returncode != 0:
            if p.returncode == 2 and not p.stdout:
                n_refused += 1
                continue
            fails += 1
            print(f"FAIL  message {i} ({m[:40]!r}): the oracle refuses it, the port renders it")
            continue
        b = o.stdout
        want = b[4:4 + struct.unpack_from("<I", b)[0]]
        if p.returncode != 0 or p.stdout != want:
            fails += 1
            print(f"FAIL  message {i} ({m[:40]!r}): rendered prompts differ (port exit {p.returncode}, "
                  f"{len(p.stdout)} vs {len(want)} bytes)")
            continue
        t = subprocess.run([desk, vocab, "--tokens", "--", m.encode()], capture_output=True)
        if t.returncode != 0:
            fails += 1
            print(f"FAIL  message {i}: the port's --tokens failed")
            continue
        oracle_prompts.append((i, want))
        port_ids.append([int(x) for x in t.stdout.split()])
        n_ok += 1
    recs = b"".join(struct.pack("<I", len(w)) + w for _, w in oracle_prompts)
    r = subprocess.run([tok, vocab], input=recs, capture_output=True, check=True).stdout
    o, k, n_tok = 0, 0, 0
    while o < len(r):
        n = struct.unpack_from("<I", r, o)[0]
        ids = list(struct.unpack_from(f"<{n}I", r, o + 4))
        o += 4 + 4 * n
        if ids != port_ids[k]:
            fails += 1
            print(f"FAIL  message {oracle_prompts[k][0]}: token ids differ ({len(port_ids[k])} vs {n})")
        n_tok += n
        k += 1
    print(f"{'ok  ' if not fails else 'FAIL'}  {len(msgs)} messages: {n_ok} rendered byte for byte as the oracle and "
          f"tokenized id for id as Miner Llama ({n_tok} tokens), {n_refused} refused by both")
    # decoding: recorded replies, tokenized by Miner Llama, decoded by the port
    texts = replies(bodies)
    if texts:
        recs = b"".join(struct.pack("<I", len(t.encode())) + t.encode() for t in texts)
        r = subprocess.run([tok, vocab], input=recs, capture_output=True, check=True).stdout
        o, bad, n_tok = 0, 0, 0
        for t in texts:
            n = struct.unpack_from("<I", r, o)[0]
            ids = struct.unpack_from(f"<{n}I", r, o + 4)
            o += 4 + 4 * n
            n_tok += n
            d = subprocess.run([desk, vocab, "--decode"] + [str(x) for x in ids], capture_output=True)
            if d.returncode != 0 or d.stdout != t.encode():
                bad += 1
        fails += bad
        print(f"{'ok  ' if not bad else 'FAIL'}  {len(texts)} recorded agent-check replies ({n_tok} tokens): "
              f"{len(texts) - bad} decoded by the port back to their text")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
