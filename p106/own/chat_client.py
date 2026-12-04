#!/usr/bin/env python3
"""LA100: a scripted person at the chat's console (p106/docs/own_program.md, "LA100: the chat"): the TCP line console
of own.bin after the switch (own_net.asm, port 8080), of the hosted run (own_load --hosted --con-port), or any program
behind such a console. Standard library only; run it on the rig itself for a hosted run (127.0.0.1).

  chat_client.py <host> <port> <script> <transcript> [--ref <chat json> [--turns N]] [--wait S] [--batch <expected>]

The script, a line each:
  send <message>        the message as a line; then everything up to the program's next prompt ("\\n> ") is kept
  cut <seconds> <message>   the message, then <seconds> later the connection is closed (nc's Ctrl-C: the reply stops
                        after the pass that runs), a new connection made, and its greeting and prompt awaited
  ctrlc <seconds> <message> the same with a line holding only Ctrl-C (0x03) instead of closing the connection
  raw <message>         the message, nothing awaited
  quit [<text>]         "/quit"; then the program's end (the console closes) awaited, with <text> in what came last
                        (default "the chat ended")
  expect <text>         <text> must be in everything received so far
--batch: for a program that prints no prompt (the chat's conversation alone, conv_desk --dry): every "send" line sent
at once, then everything up to the console's close compared byte for byte with <expected> (the same program's output
under Linux on the same lines), the greeting line and own.bin's closing note left out. Everything received goes to
<transcript>. --ref: the "N reply tokens: ..." lines of the transcript's first N turns
compared with the reference's turns (p106/docs/tables/chat_rig1_3turn.json: Miner Llama's server, the same seed).
Prints "ok"/"FAIL" lines and "client: PASS" or "client: FAIL" (exit 0 or 1).
"""
import json
import re
import socket
import sys
import time

fails = []
t0 = time.time()
PROMPT = b"\n> "


def say(s):
    print(f"[{time.time() - t0:8.3f}] {s}", flush=True)


def check(ok, what):
    say(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


class Con:
    def __init__(self, host, port, log, wait):
        self.host, self.port, self.log, self.wait = host, port, log, wait
        self.c, self.buf = None, b""

    def connect(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.c = socket.create_connection((self.host, self.port), timeout=5)
                self.c.settimeout(0.2)
                self.buf = b""
                return True
            except OSError:
                time.sleep(0.5)
        return False

    def until(self, want, timeout):
        """bytes received until `want` has come (or the time is up, or the console closed): -> (got it, the bytes)"""
        end = time.time() + timeout
        while time.time() < end and want not in self.buf:
            try:
                d = self.c.recv(65536)
                if not d:
                    break
                self.buf += d
                self.log.write(d)
                self.log.flush()
            except socket.timeout:
                pass
        i = self.buf.find(want)
        if i < 0:
            out, self.buf = self.buf, b""
            return False, out
        out, self.buf = self.buf[:i + len(want)], self.buf[i + len(want):]
        return True, out

    def send(self, line):
        self.log.write(b"\n<<< " + line + b"\n")
        self.c.sendall(line + b"\n")

    def close(self):
        self.c.close()
        self.c = None


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        print(__doc__)
        sys.exit(2)
    host, port, script, tpath = a[0], int(a[1]), a[2], a[3]
    ref, nturns, wait, batch = None, None, 900.0, None
    i = 4
    while i < len(a):
        if a[i] == "--ref":
            ref = json.load(open(a[i + 1]))
        elif a[i] == "--turns":
            nturns = int(a[i + 1])
        elif a[i] == "--wait":
            wait = float(a[i + 1])
        elif a[i] == "--batch":
            batch = open(a[i + 1], "rb").read()
        i += 2
    log = open(tpath, "wb")
    con = Con(host, port, log, wait)
    check(con.connect(wait), f"connected to {host} port {port}")
    if not con.c:
        return finish()
    if batch is not None:
        ok, g = con.until(b"\n", wait)
        check(ok, f"the greeting ({g!r})")
        for line in open(script, encoding="utf-8"):
            cmd, _, rest = line.rstrip("\n").partition(" ")
            if cmd == "send":
                con.send(rest.encode())
                time.sleep(0.05)
        ok, r = con.until(b"\x00never", wait)
        log.close()
        end = b"\nown.bin: the program ended; this connection closes\n"
        if r.endswith(end):
            r = r[:-len(end)]
        check(r == batch, f"the program's output ({len(r)} bytes) byte for byte as under Linux ({len(batch)} bytes)"
              + ("" if r == batch else f": first difference at {next((k for k in range(min(len(r), len(batch))) if r[k] != batch[k]), min(len(r), len(batch)))}"))
        return finish()
    ok, g = con.until(PROMPT, wait)
    check(ok, f"the greeting and the program's first prompt ({len(g)} bytes)")
    for line in open(script, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        cmd, _, rest = line.partition(" ")
        if cmd == "send":
            con.send(rest.encode())
            ok, r = con.until(PROMPT, wait)
            check(ok, f"{rest[:40]!r}: answered, then the prompt ({len(r)} bytes)")
        elif cmd in ("cut", "ctrlc"):
            secs, _, msg = rest.partition(" ")
            con.send(msg.encode())
            con.until(b"\x00never", float(secs))
            if cmd == "cut":
                say(f"  the connection closed {secs} s into the turn (Ctrl-C in nc)")
                con.close()
                time.sleep(1.0)
                check(con.connect(30), "connected again")
            else:
                say(f"  a line holding only Ctrl-C sent {secs} s into the turn")
                con.send(b"\x03")
            ok, r = con.until(PROMPT, wait)
            check(ok, f"after Ctrl-C: the prompt ({r[-120:]!r})")
        elif cmd == "raw":
            con.send(rest.encode())
        elif cmd == "quit":
            want = (rest or "the chat ended").encode()
            con.send(b"/quit")
            ok, r = con.until(b"\x00never", 120)
            check(want in r, f"/quit: {want.decode()!r} at the end ({r[-160:]!r})")
        elif cmd == "expect":
            log.flush()
            got = open(tpath, "rb").read()
            check(rest.encode() in got, f"{rest!r} received")
        else:
            check(False, f"unknown script line {line!r}")
    if con.c:
        con.close()
    log.close()
    if ref:
        text = open(tpath, "rb").read().decode("utf-8", "replace")
        got = [[int(x) for x in m.group(2).split()] for m in re.finditer(r"gp10x_chat: (\d+) reply tokens:([ \d]*)", text)]
        turns = ref["turns"][:nturns] if nturns else ref["turns"]
        for k, t in enumerate(turns):
            want = t["reply_tokens"]
            have = got[k] if k < len(got) else None
            same = have is not None and have == want
            n = sum(1 for x, y in zip(have or [], want) if x == y) if have else 0
            check(same, f"turn {k + 1}: {len(have) if have else 0} reply ids, Miner Llama's {len(want)}; "
                        f"{'every one the same' if same else f'{n} the same in place'}")
    finish()


def finish():
    say(f"client: {'PASS' if not fails else 'FAIL'}" + ("" if not fails else f" ({len(fails)}: {fails})"))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
