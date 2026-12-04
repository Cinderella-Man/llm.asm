#!/usr/bin/env python3
# p106/own/net_peer.py <mode> <out dir> [args]: the other end of own.bin's network in the QEMU bench (QUEUES LA103;
# p106/docs/own_network.md), in the QEMU image with CAP_NET_ADMIN and /dev/net/tun. It makes the tap QEMU's e1000 is
# plugged into (tap0) and records every frame on it (<out>/<mode>.pcap), then plays one side:
#   router   a home router: a DHCP server on the tap (198.51.100.50 for the rig, the tap itself 198.51.100.1 its
#            gateway), then as a computer on that network: ping the rig's lease, the TCP line console (lines, a
#            reconnect, a second connection taking over, Ctrl-D alone ending own.bin's echo); own.bin must take the lease
#            and never answer a DHCP request itself
#   laptop   a laptop on a cable with no DHCP server (as NetworkManager's client does it): a REQUEST for another
#            network's address (INIT-REBOOT: a NAK expected), then DISCOVER until own.bin, after its own wait, offers
#            10.106.6.2 (no router, no DNS in it), REQUEST, ACK; the tap gets 10.106.6.2/24; ping 10.106.6.1; the line
#            console as above; then a second DHCP server's OFFER on the cable: own.bin must stop serving (no OFFER to a
#            DISCOVER after it)
#   client <port>   only the TCP console through QEMU's user network (hostfwd to 127.0.0.1:<port>)
#   layer <port>    the echo program through own.bin's layer, its stdin and stdout the console (hostfwd)
#   lan <interface> <the rig's MAC> <its address> <seconds>   a computer on the rig's real network while own.bin runs
#            hosted there (the rig's hosted test, QUEUES LA103): own.bin found by its console at the rig's address,
#            then ping and the console; only frames from or to the rig's MAC are recorded (<out>/lan.pcap)
# Each check prints "ok ..." or "FAIL ..."; the last line is "peer: PASS" or "peer: FAIL" (exit 0 or 1).
import fcntl, os, select, socket, struct, sys, threading, time

MODE, OUT = sys.argv[1], sys.argv[2]
TAP = "tap0"
fails = []
t_start = time.time()


def say(s):
    print(f"[{time.time() - t_start:7.3f}] {s}", flush=True)


def check(ok, what):
    say(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def ip_b(s):
    return socket.inet_aton(s)


def ip_s(b):
    return socket.inet_ntoa(b)


def csum(b):
    if len(b) % 2:
        b += b"\0"
    s = sum(struct.unpack(f"!{len(b) // 2}H", b))
    s = (s >> 16) + (s & 0xffff)
    s += s >> 16
    return (~s) & 0xffff


# ---------------------------------------------------------------- the tap and the capture
def tap_make(addr=None):
    fd = os.open("/dev/net/tun", os.O_RDWR)
    fcntl.ioctl(fd, 0x400454ca, struct.pack("16sH", TAP.encode(), 0x0002 | 0x1000))   # TUNSETIFF: IFF_TAP | IFF_NO_PI
    fcntl.ioctl(fd, 0x400454cb, 1)                                                     # TUNSETPERSIST
    os.close(fd)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    flags = struct.unpack("16sH", fcntl.ioctl(s, 0x8913, struct.pack("16sH", TAP.encode(), 0)))[1]   # SIOCGIFFLAGS
    fcntl.ioctl(s, 0x8914, struct.pack("16sH", TAP.encode(), flags | 1))                           # SIOCSIFFLAGS: up
    if addr:
        tap_addr(addr)
    s.close()


def tap_addr(addr, mask="255.255.255.0"):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sa = lambda a: struct.pack("16sH2s4s8s", TAP.encode(), socket.AF_INET, b"\0\0", ip_b(a), b"\0" * 8)
    fcntl.ioctl(s, 0x8916, sa(addr))          # SIOCSIFADDR
    fcntl.ioctl(s, 0x891c, sa(mask))          # SIOCSIFNETMASK
    s.close()


def tap_mac():
    return bytes.fromhex(open(f"/sys/class/net/{TAP}/address").read().strip().replace(":", ""))


class Capture(threading.Thread):
    """Every frame on the tap, both ways, into a pcap; frames from the rig also into a queue for the DHCP side. With
    only_mac, just the frames from or to that MAC address (a real network: nobody else's traffic is kept)."""

    def __init__(self, path, only_mac=None):
        super().__init__(daemon=True)
        self.only = only_mac
        self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3))
        self.sock.bind((TAP, 0))
        self.f = open(path, "wb")
        self.f.write(struct.pack("<IHHiIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
        self.frames = []          # (time, outgoing, frame)
        self.lock = threading.Lock()
        self.stop = False

    def run(self):
        while not self.stop:
            r, _, _ = select.select([self.sock], [], [], 0.2)
            if not r:
                continue
            d, a = self.sock.recvfrom(65535)
            if self.only and self.only not in (d[0:6], d[6:12]):
                continue
            t = time.time()
            self.f.write(struct.pack("<IIII", int(t), int((t % 1) * 1e6), len(d), len(d)) + d)
            self.f.flush()
            with self.lock:
                self.frames.append((t, a[2] == socket.PACKET_OUTGOING, d))

    def since(self, n):
        with self.lock:
            return self.frames[n:], len(self.frames)


def send_frame(frame):
    s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW)
    s.bind((TAP, 0))
    s.send(frame)
    s.close()


# ---------------------------------------------------------------- DHCP on the wire
def udp_frame(src_mac, dst_mac, src_ip, dst_ip, sport, dport, payload):
    udp = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload
    ph = ip_b(src_ip) + ip_b(dst_ip) + struct.pack("!BBH", 0, 17, len(udp))
    c = csum(ph + udp) or 0xffff
    udp = udp[:6] + struct.pack("!H", c) + udp[8:]
    iph = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 1, 0, 64, 17, 0, ip_b(src_ip), ip_b(dst_ip))
    iph = iph[:10] + struct.pack("!H", csum(iph)) + iph[12:]
    return dst_mac + src_mac + b"\x08\x00" + iph + udp


def dhcp_msg(op, xid, chaddr, mtype, opts=(), yiaddr="0.0.0.0", ciaddr="0.0.0.0", flags=0):
    b = struct.pack("!BBBBIHH4s4s4s4s", op, 1, 6, 0, xid, 0, flags, ip_b(ciaddr), ip_b(yiaddr), b"\0" * 4, b"\0" * 4)
    b += chaddr + b"\0" * 10 + b"\0" * 192 + b"\x63\x82\x53\x63"
    b += bytes([53, 1, mtype])
    for code, val in opts:
        b += bytes([code, len(val)]) + val
    b += b"\xff"
    return b + b"\0" * max(0, 300 - len(b))


def dhcp_parse(frame):
    """-> (src_mac, src_ip, sport, dport, dict) for an IPv4 UDP DHCP frame, else None"""
    if len(frame) < 14 + 20 + 8 + 240 or frame[12:14] != b"\x08\x00" or frame[23] != 17:
        return None
    ihl = (frame[14] & 15) * 4
    u = 14 + ihl
    sport, dport = struct.unpack("!HH", frame[u:u + 4])
    if {sport, dport} != {67, 68}:
        return None
    p = frame[u + 8:]
    if p[236:240] != b"\x63\x82\x53\x63":
        return None
    d = {"op": p[0], "xid": struct.unpack("!I", p[4:8])[0], "flags": struct.unpack("!H", p[10:12])[0],
         "ciaddr": ip_s(p[12:16]), "yiaddr": ip_s(p[16:20]), "chaddr": p[28:34], "opts": {}}
    i = 240
    while i < len(p) and p[i] != 255:
        if p[i] == 0:
            i += 1
            continue
        if i + 2 > len(p):
            break
        d["opts"][p[i]] = p[i + 2:i + 2 + p[i + 1]]
        i += 2 + p[i + 1]
    d["type"] = d["opts"].get(53, b"\0")[0]
    return frame[6:12], ip_s(frame[26:30]), sport, dport, d


TYPES = {1: "DISCOVER", 2: "OFFER", 3: "REQUEST", 4: "DECLINE", 5: "ACK", 6: "NAK", 7: "RELEASE", 8: "INFORM"}


def wait_dhcp(cap, pos, pred, timeout):
    """the first DHCP frame from the rig (not outgoing) after frame pos that pred accepts -> (frame info, new pos)"""
    end = time.time() + timeout
    while time.time() < end:
        fr, n = cap.since(pos)
        for t, out, f in fr:
            pos += 1
            if out:
                continue
            x = dhcp_parse(f)
            if x and pred(x):
                return x, pos
        time.sleep(0.05)
    return None, pos


# ---------------------------------------------------------------- ping and the TCP console
def ping(addr, n=3, timeout=1.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
    s.settimeout(timeout)
    got = 0
    for seq in range(1, n + 1):
        body = struct.pack("!BBHHH", 8, 0, 0, 0x7065, seq) + b"net_peer ping".ljust(32, b".")
        body = body[:2] + struct.pack("!H", csum(body)) + body[4:]
        t0 = time.time()
        s.sendto(body, (addr, 0))
        while True:
            try:
                d, a = s.recvfrom(2048)
            except socket.timeout:
                say(f"  ping {addr} seq {seq}: no reply")
                break
            ihl = (d[0] & 15) * 4
            if a[0] == addr and d[ihl] == 0 and struct.unpack("!HH", d[ihl + 4:ihl + 8]) == (0x7065, seq):
                got += 1
                say(f"  ping {addr} seq {seq}: reply in {(time.time() - t0) * 1000:.2f} ms")
                break
        time.sleep(0.2)
    s.close()
    return got


def recv_until(c, want, timeout=5.0):
    c.settimeout(0.2)
    buf, end = b"", time.time() + timeout
    while time.time() < end and want not in buf:
        try:
            d = c.recv(4096)
            if not d:
                break
            buf += d
        except socket.timeout:
            pass
    return buf


def console(addr, port, tag):
    """the line console: greeting, lines echoed, a reconnect, a second connection taking over, Ctrl-D ending it"""
    c = socket.create_connection((addr, port), timeout=5)
    g = recv_until(c, b"own> ", 40)          # QEMU's user network accepts before own.bin is up
    say(f"  {tag}: connected, greeting {g!r}")
    check(b"own.bin (QUEUES LA103)" in g and g.endswith(b"own> "), f"{tag}: the greeting and the prompt on connecting")
    for line in [b"hello rig", b"line two, a bit longer: 0123456789 abcdefghijklmnopqrstuvwxyz", b"", b"tab\there\r"]:
        c.sendall(line + b"\n")
        want = b"echo: " + line.rstrip(b"\r") + b"\nown> "
        r = recv_until(c, want)
        check(want in r, f"{tag}: {line!r} came back ({r!r})")
    # a line in three pieces, 0.3 s apart
    for part in [b"in ", b"three ", b"pieces\n"]:
        c.sendall(part)
        time.sleep(0.3)
    r = recv_until(c, b"echo: in three pieces\nown> ")
    check(b"echo: in three pieces\nown> " in r, f"{tag}: a line sent in three pieces came back whole")
    # two lines in one segment
    c.sendall(b"first\nsecond\n")
    r = recv_until(c, b"echo: second\nown> ")
    check(b"echo: first\nown> " in r and b"echo: second\nown> " in r, f"{tag}: two lines in one segment, both back")
    c.close()
    time.sleep(1.0)
    # a reconnect after a close
    c = socket.create_connection((addr, port), timeout=5)
    g = recv_until(c, b"own> ")
    check(g.endswith(b"own> "), f"{tag}: a reconnect gets the greeting and the prompt")
    c.sendall(b"after a reconnect\n")
    r = recv_until(c, b"echo: after a reconnect\nown> ")
    check(b"echo: after a reconnect\nown> " in r, f"{tag}: a line after the reconnect came back")
    # a second connection while the first is open: it takes over; the first is told and closed
    c2 = socket.create_connection((addr, port), timeout=5)
    g2 = recv_until(c2, b"own> ")
    bye = recv_until(c, b"closes\n", 5)
    check(b"a newer connection took the console" in bye, f"{tag}: the older connection told it was replaced")
    c2.sendall(b"from the newer one\n")
    r = recv_until(c2, b"echo: from the newer one\nown> ")
    check(b"echo: from the newer one\nown> " in r, f"{tag}: the newer connection is the console")
    c.close()
    # idle for 12 s (upstream's TCP closes an idle empty connection after 10 s; the console must stay)
    time.sleep(12)
    c2.sendall(b"still here after 12 s\n")
    r = recv_until(c2, b"echo: still here after 12 s\nown> ")
    check(b"echo: still here after 12 s\nown> " in r, f"{tag}: an idle console stays open (12 s)")
    return c2


def finish(c2, tag):
    c2.sendall(b"\x04\n")
    r = recv_until(c2, b"bye\n", 5)
    check(b"the echo ends here; bye" in r, f"{tag}: Ctrl-D alone ended own.bin's echo ({r!r})")
    c2.close()


# ---------------------------------------------------------------- the modes
def mode_router():
    tap_make("198.51.100.1")
    cap = Capture(f"{OUT}/router.pcap")
    cap.start()
    my = tap_mac()
    open(f"{OUT}/router.ready", "w").close()
    say("router: tap0 198.51.100.1/24, a DHCP server; waiting for the rig")
    pos, rig_mac, leased, served_by_rig = 0, None, False, 0
    end = time.time() + 60
    while time.time() < end and not leased:
        x, pos = wait_dhcp(cap, pos, lambda x: True, 1)
        if not x:
            continue
        smac, sip, sport, dport, d = x
        if d["op"] == 2:
            served_by_rig += 1
            continue
        say(f"  from the rig {smac.hex(':')}: {TYPES.get(d['type'])} xid {d['xid']:08x}")
        rig_mac = smac
        opts = [(54, ip_b("198.51.100.1")), (51, struct.pack("!I", 600)), (1, ip_b("255.255.255.0")),
                (3, ip_b("198.51.100.1")), (6, ip_b("198.51.100.1"))]
        if d["type"] == 1:
            send_frame(udp_frame(my, b"\xff" * 6, "198.51.100.1", "255.255.255.255", 67, 68,
                                 dhcp_msg(2, d["xid"], d["chaddr"], 2, opts, yiaddr="198.51.100.50", flags=d["flags"])))
        elif d["type"] == 3:
            send_frame(udp_frame(my, b"\xff" * 6, "198.51.100.1", "255.255.255.255", 67, 68,
                                 dhcp_msg(2, d["xid"], d["chaddr"], 5, opts, yiaddr="198.51.100.50", flags=d["flags"])))
            leased = True
    check(leased, "router: the rig asked for and was given the lease 198.51.100.50")
    time.sleep(4)      # own.bin pings its gateway (this tap) after the lease
    gw_pings = [f for t, out, f in cap.since(0)[0] if not out and f[12:14] == b"\x08\x00" and f[23] == 1
                and f[14 + (f[14] & 15) * 4] == 8 and f[30:34] == ip_b("198.51.100.1")]
    check(len(gw_pings) >= 3, f"router: the rig pinged its gateway ({len(gw_pings)} echo requests)")
    got = ping("198.51.100.50")
    check(got == 3, f"router: the rig answers ping ({got} of 3)")
    c2 = console("198.51.100.50", 8080, "router")
    finish(c2, "router")
    time.sleep(1)
    replies = [f for t, out, f in cap.since(0)[0] if not out and (x := dhcp_parse(f)) and x[4]["op"] == 2]
    check(not replies and not served_by_rig, f"router: the rig sent no DHCP reply of its own ({len(replies)})")
    cap.stop = True


def mode_laptop():
    tap_make()
    cap = Capture(f"{OUT}/laptop.pcap")
    cap.start()
    my = tap_mac()
    open(f"{OUT}/laptop.ready", "w").close()
    say("laptop: tap0 up, no address, no DHCP server; waiting for the rig's DHCP client")
    x, pos = wait_dhcp(cap, 0, lambda x: x[4]["op"] == 1 and x[4]["type"] == 1, 30)
    check(x is not None, "laptop: the rig asks for an address first (its DHCP client's DISCOVER)")
    t_rig = time.time()
    # NetworkManager first asks for the address it had on another network (INIT-REBOOT): a NAK is expected
    xid = 0x11223344
    send_frame(udp_frame(my, b"\xff" * 6, "0.0.0.0", "255.255.255.255", 68, 67,
                         dhcp_msg(1, xid, my, 3, [(50, ip_b("192.0.2.77")), (12, b"laptop")])))
    nak, pos2 = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 4)
    check(nak is None, "laptop: during the rig's own DHCP wait it answers nobody")
    # DISCOVER every 2 s until the rig offers (it serves only after its own wait, 6 s, finds no server)
    offer, t_offer = None, None
    for i in range(20):
        xid = 0x55660000 + i
        send_frame(udp_frame(my, b"\xff" * 6, "0.0.0.0", "255.255.255.255", 68, 67,
                             dhcp_msg(1, xid, my, 1, [(12, b"laptop"), (55, bytes([1, 3, 6, 15, 51]))])))
        offer, pos = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 2)
        if offer:
            t_offer = time.time()
            break
    check(offer is not None, "laptop: the rig offered an address")
    if not offer:
        return
    d = offer[4]
    say(f"  OFFER {d['yiaddr']} after {t_offer - t_rig:.1f} s, options {sorted(d['opts'])}")
    check(t_offer - t_rig >= 5.0, f"laptop: the rig waited for a server before serving ({t_offer - t_rig:.1f} s)")
    check(d["type"] == 2 and d["yiaddr"] == "10.106.6.2" and d["opts"].get(54) == ip_b("10.106.6.1")
          and d["opts"].get(1) == ip_b("255.255.255.0") and 3 not in d["opts"] and 6 not in d["opts"],
          "laptop: OFFER 10.106.6.2/24 from 10.106.6.1, no router, no DNS")
    # INIT-REBOOT for another network's address now: a NAK at once
    xid = 0x22334455
    send_frame(udp_frame(my, b"\xff" * 6, "0.0.0.0", "255.255.255.255", 68, 67,
                         dhcp_msg(1, xid, my, 3, [(50, ip_b("192.0.2.77")), (12, b"laptop")])))
    nak, pos = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 3)
    check(nak is not None and nak[4]["type"] == 6, "laptop: a REQUEST for another network's address gets a NAK")
    # REQUEST the offer
    xid = 0x33445566
    send_frame(udp_frame(my, b"\xff" * 6, "0.0.0.0", "255.255.255.255", 68, 67,
                         dhcp_msg(1, xid, my, 3, [(50, ip_b("10.106.6.2")), (54, ip_b("10.106.6.1")), (12, b"laptop")])))
    ack, pos = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 3)
    check(ack is not None and ack[4]["type"] == 5 and ack[4]["yiaddr"] == "10.106.6.2",
          "laptop: REQUEST 10.106.6.2 acknowledged")
    tap_addr("10.106.6.2")
    say("  tap0 10.106.6.2/24")
    got = ping("10.106.6.1")
    check(got == 3, f"laptop: ping 10.106.6.1 ({got} of 3)")
    c2 = console("10.106.6.1", 8080, "laptop")
    # a renewal (unicast from the leased address, as at T1): ACKed
    xid = 0x44556677
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    u.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    u.bind(("10.106.6.2", 68))
    u.sendto(dhcp_msg(1, xid, my, 3, [(12, b"laptop")], ciaddr="10.106.6.2"), ("10.106.6.1", 67))
    ren, pos = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 3)
    u.close()
    check(ren is not None and ren[4]["type"] == 5, "laptop: a renewal from 10.106.6.2 acknowledged")
    # a second DHCP server appears on the cable: the rig must stop serving
    other_mac = b"\x02\x00\x00\x00\x00\x99"
    send_frame(udp_frame(other_mac, b"\xff" * 6, "192.0.2.1", "255.255.255.255", 67, 68,
                         dhcp_msg(2, 0x99999999, b"\x02\x00\x00\x00\x00\x98", 2,
                                  [(54, ip_b("192.0.2.1")), (1, ip_b("255.255.255.0"))], yiaddr="192.0.2.20")))
    time.sleep(1)
    c2.sendall(b"one more line\n")      # the console's wait runs the DHCP side
    r = recv_until(c2, b"echo: one more line\nown> ")
    check(b"echo: one more line\nown> " in r, "laptop: a line after the other server's OFFER came back")
    xid = 0x66778899
    send_frame(udp_frame(my, b"\xff" * 6, "0.0.0.0", "255.255.255.255", 68, 67,
                         dhcp_msg(1, xid, my, 1, [(12, b"laptop")])))
    late, pos = wait_dhcp(cap, pos, lambda x: x[4]["op"] == 2 and x[4]["xid"] == xid, 3)
    check(late is None, "laptop: once another DHCP server answered, the rig offers nothing more")
    finish(c2, "laptop")


def mode_client():
    port = int(sys.argv[3])
    c2 = None
    for i in range(60):
        try:
            c2 = console("127.0.0.1", port, "client")
            break
        except (ConnectionError, OSError) as e:
            time.sleep(1)
    check(c2 is not None, "client: the console reached through QEMU's user network")
    if c2:
        finish(c2, "client")


def mode_layer():
    """the echo program (qemu_kbd_echo) through own.bin's layer, its stdin and stdout the console"""
    port = int(sys.argv[3])
    c = None
    for i in range(60):
        try:
            c = socket.create_connection(("127.0.0.1", port), timeout=5)
            break
        except (ConnectionError, OSError):
            time.sleep(1)
    check(c is not None, "layer: the console reached through QEMU's user network")
    if not c:
        return
    g = recv_until(c, b"you> ", 40)
    say(f"  layer: greeting {g!r}")
    check(b"the program's console" in g and g.endswith(b"you> "), "layer: the greeting, then the program's prompt")
    for line, want in [(b"hello layer", b"echo: hello layer (11 bytes, 2 reads)\n"),
                       (b"second line here", b"echo: second line here (16 bytes, 3 reads)\nyou> "),
                       (b"quit", b"echo: quit (4 bytes, 1 reads)\necho test: 3 lines read from stdin\n")]:
        c.sendall(line + b"\n")
        r = recv_until(c, want)
        check(want in r, f"layer: {line!r} through the program ({r!r})")
    r = recv_until(c, b"closes\n")
    check(b"the program ended" in r, f"layer: the program's end told, the connection closed ({r!r})")
    c.close()


def mode_lan():
    global TAP
    TAP, mac, rig_ip, secs = sys.argv[3], bytes.fromhex(sys.argv[4].replace(":", "")), sys.argv[5], int(sys.argv[6])
    cap = Capture(f"{OUT}/lan.pcap", only_mac=mac)
    cap.start()
    open(f"{OUT}/lan.ready", "w").close()
    # This network does not pass DHCP broadcasts between its ports, so the rig is found by its console: own.bin's
    # lease is the address Linux had (the router keeps one per MAC address), and Linux has no port 8080
    say(f"lan: on {TAP}, waiting up to {secs} s for own.bin's console at the rig's address")
    found, end = False, time.time() + secs
    while time.time() < end and not found:
        try:
            c = socket.create_connection((rig_ip, 8080), timeout=1)
            g = recv_until(c, b"own> ", 5)
            c.close()
            found = b"own.bin (QUEUES LA103)" in g
            say(f"  port 8080 answers: {g[:60]!r}")
        except OSError:
            time.sleep(0.5)
    check(found, "lan: own.bin's console answers at the rig's address")
    if not found:
        cap.stop = True
        return
    time.sleep(0.5)
    arp = [f for t, out, f in cap.since(0)[0] if f[6:12] == mac and f[12:14] == b"\x08\x06"]
    say(f"  ARP frames from the rig so far: {len(arp)}")
    got = ping(rig_ip)
    check(got == 3, f"lan: the rig answers ping ({got} of 3)")
    c2 = console(rig_ip, 8080, "lan")
    finish(c2, "lan")
    time.sleep(1)
    replies = [f for t, out, f in cap.since(0)[0] if f[6:12] == mac and (x := dhcp_parse(f)) and x[4]["op"] == 2]
    check(not replies, f"lan: the rig sent no DHCP reply of its own ({len(replies)})")
    cap.stop = True


try:
    {"lan": mode_lan, "router": mode_router, "laptop": mode_laptop, "client": mode_client, "layer": mode_layer}[MODE]()
except Exception as e:
    import traceback
    traceback.print_exc()
    fails.append(f"exception {e!r}")
if MODE in ("router", "laptop"):
    try:                                  # the tap goes when QEMU lets it go
        fd = os.open("/dev/net/tun", os.O_RDWR)
        fcntl.ioctl(fd, 0x400454ca, struct.pack("16sH", TAP.encode(), 0x0002 | 0x1000))
        fcntl.ioctl(fd, 0x400454cb, 0)
        os.close(fd)
    except OSError as e:
        say(f"(the tap stays: {e})")
say(f"peer: {'PASS' if not fails else 'FAIL'}" + ("" if not fails else f" ({len(fails)}: {fails})"))
sys.exit(0 if not fails else 1)
