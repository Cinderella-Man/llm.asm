#!/usr/bin/env python3
"""LA91: the sector map of a file for own.bin's disk reads, made under Linux before the switch from read-only steps
only (p106/docs/own_disk.md). For each file: its extents (FIEMAP on the file, opened read-only, cross-checked with
`filefrag -v`), carried through every device-mapper layer under its filesystem (`dmsetup table`, which shows no key:
dmsetup masks a hex key and a key in the kernel's keyring is only named) to the disk's own sectors (the partition's
start from sysfs), with the dm-crypt layer's cipher, IV mode, IV offset and sector size, checked against the LUKS2
header (`cryptsetup luksDump`, header fields only). The disk: its AHCI controller and port (sysfs), its size, model and
serial (own.bin compares them with what the disk answers to IDENTIFY before it reads anything). Optionally (--ple) the
n-gram table's layout and hash constants from the GGUF headers, so own.bin can ask for a token's 16 rows together.

  table_map.py [--ple <first shard>] [--test-disk bdf=..,port=..,model=..,serial=..[,abar=..]] \\
      <file>[=<the path the program opens>] ... > map.txt

The file is mapped by its real path; the program may open it by another (a symlink): give that after "=". The map
never holds key material. Every command here only reads (FIEMAP without FIEMAP_FLAG_SYNC, filefrag -v, dmsetup table
without --showkeys, cryptsetup luksDump without --dump-volume-key, sysfs), and the tool refuses a layout it does not
understand (a hole, an unwritten or encoded extent, a dm target other than linear and crypt, two crypt layers, a cipher
other than aes-xts-plain64, an integrity option, a disk with logical sectors other than 512 bytes).

--test-disk: the bench's disk is a loop device, not an ATA disk on an AHCI port: the identity own.bin checks (and the
controller and port QEMU gives it) come from the option instead of sysfs; everything above the disk is read as on a rig.

Output lines ("#" comments): version, disk_bdf, disk_port, disk_abar, disk_sectors, disk_model, disk_serial, crypt,
file (as path, size, extents), x (file offset, bytes, disk LBA, dm-crypt sector) per extent, ple (with --ple).
"""
import array
import fcntl
import os
import re
import struct
import subprocess
import sys

FS_IOC_FIEMAP = 0xC020660B
FIEMAP_EXTENT_LAST, FIEMAP_EXTENT_MERGED, FIEMAP_EXTENT_SHARED = 0x1, 0x1000, 0x2000
FIEMAP_OK = FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_MERGED | FIEMAP_EXTENT_SHARED


def die(msg):
    sys.stderr.write(f"table_map: {msg}\n")
    sys.exit(1)


def run(argv):
    p = subprocess.run(argv, capture_output=True, text=True)
    if p.returncode != 0:
        die(f"{' '.join(argv)}: exit {p.returncode}: {p.stderr.strip()[:300]}")
    return p.stdout


def sysread(path):
    with open(path) as f:
        return f.read().strip()


# ---- the file's extents
def fiemap(path):
    """[(logical, physical, length)] in bytes, every extent of the file, from FS_IOC_FIEMAP (no sync flag)."""
    out, start = [], 0
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        while True:
            n = 256
            buf = bytearray(32 + 56 * n)
            struct.pack_into("<QQIIII", buf, 0, start, (1 << 64) - 1 - start, 0, 0, n, 0)
            fcntl.ioctl(fd, FS_IOC_FIEMAP, buf, True)
            got = struct.unpack_from("<I", buf, 20)[0]
            last = False
            for i in range(got):
                lo, ph, ln, _, _, fl = struct.unpack_from("<QQQQQI", buf, 32 + 56 * i)
                if fl & ~FIEMAP_OK:
                    die(f"{path}: extent at {lo} has flags {fl:#x} (unwritten, encoded, inline, delayed or unknown): "
                        "refused")
                out.append((lo, ph, ln))
                last = bool(fl & FIEMAP_EXTENT_LAST)
            if got == 0 or last:
                break
            start = out[-1][0] + out[-1][2]
    finally:
        os.close(fd)
    pos = 0
    for lo, ph, ln in out:
        if lo != pos:
            die(f"{path}: a hole at {pos}..{lo}: refused")
        pos = lo + ln
    if pos < size:
        die(f"{path}: the extents end at {pos}, the file at {size}: refused")
    return size, out


def merged(ext):
    m = []
    for lo, ph, ln in ext:
        if m and m[-1][0] + m[-1][2] == lo and m[-1][1] + m[-1][2] == ph:
            m[-1] = (m[-1][0], m[-1][1], m[-1][2] + ln)
        else:
            m.append((lo, ph, ln))
    return m


def filefrag_check(path, ext):
    """filefrag -v's extents (in its block size) must be FIEMAP's, merged the same way."""
    try:
        txt = run(["filefrag", "-v", path])
    except FileNotFoundError:
        return "filefrag not found: not cross-checked"
    m = re.search(r"\((\d+) blocks? of (\d+) bytes\)", txt)
    bs = int(m.group(2)) if m else 4096
    ff = []
    for line in txt.splitlines():
        m = re.match(r"\s*\d+:\s+(\d+)\.\.\s*(\d+):\s+(\d+)\.\.\s*(\d+):\s+(\d+):", line)
        if m:
            ff.append((int(m.group(1)) * bs, int(m.group(3)) * bs, int(m.group(5)) * bs))
    a = [(lo, ph, -(-ln // bs) * bs) for lo, ph, ln in merged(ext)]
    if merged(ff) != a:
        die(f"{path}: filefrag -v's extents differ from FIEMAP's ({len(ff)} against {len(ext)})")
    return f"filefrag -v: the same {len(ff)} extents"


# ---- the block device stack
def devname(mm):
    for line in open(f"/sys/dev/block/{mm}/uevent"):
        if line.startswith("DEVNAME="):
            return line.split("=", 1)[1].strip()
    die(f"no DEVNAME for {mm}")


def mm_of(spec):
    if re.fullmatch(r"\d+:\d+", spec):
        return spec
    st = os.stat(spec)
    return f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"


def dm_table(mm):
    ma, mi = mm.split(":")
    rows = []
    for line in run(["dmsetup", "table", "-j", ma, "-m", mi]).splitlines():
        f = line.split()
        if len(f) >= 3:
            rows.append((int(f[0]), int(f[1]), f[2], f[3:]))
    if not rows:
        die(f"dm device {mm}: an empty table")
    return rows


def through_layers(mm, chunks, notes):
    """chunks: [(file offset, bytes, byte offset on device mm)] -> the same on the disk, plus the crypt layer:
    [(file offset, bytes, disk byte offset, dm-crypt byte offset or None)], crypt params, the disk's name."""
    crypt = None
    chunks = [(a, n, d, None) for a, n, d in chunks]
    while True:
        sysd = f"/sys/dev/block/{mm}"
        name = devname(mm)
        if os.path.exists(f"{sysd}/dm"):
            dmname = sysread(f"{sysd}/dm/name")
            rows = dm_table(mm)
            kinds = {r[2] for r in rows}
            if not kinds <= {"linear", "crypt"} or len(kinds) != 1:
                die(f"{dmname}: targets {sorted(kinds)}: only linear or crypt tables are understood")
            kind = rows[0][2]
            under = None
            new = []
            if kind == "crypt":
                if crypt:
                    die(f"{dmname}: a second crypt layer: refused")
                if len(rows) != 1 or rows[0][0] != 0:
                    die(f"{dmname}: a crypt table of {len(rows)} lines: refused")
                st, ln, _, a = rows[0]
                cipher, key, ivoff, dev, off = a[0], a[1], int(a[2]), a[3], int(a[4])
                opts = a[6:6 + int(a[5])] if len(a) > 5 else []
                if cipher != "aes-xts-plain64":
                    die(f"{dmname}: cipher {cipher}: only aes-xts-plain64 is understood")
                if key.startswith(":"):
                    kb, kdesc = int(key.split(":")[1]), "keyring"
                elif re.fullmatch(r"[0-9a-fA-F]+", key):
                    kb, kdesc = len(key) // 2, ("masked" if set(key) == {"0"} else "shown")
                else:
                    die(f"{dmname}: an unknown key field")
                if kdesc == "shown":
                    die(f"{dmname}: dmsetup printed a key: refused (this tool never reads key material)")
                if kb not in (32, 64):
                    die(f"{dmname}: a {kb}-byte key: only AES-128-XTS (32) and AES-256-XTS (64) are understood")
                ss, large = 512, 0
                for o in opts:
                    if o.startswith("sector_size:"):
                        ss = int(o.split(":")[1])
                    elif o == "iv_large_sectors":
                        large = 1
                    elif o.startswith("integrity:"):
                        die(f"{dmname}: an integrity option: refused")
                    elif o not in ("allow_discards", "same_cpu_crypt", "submit_from_crypt_cpus",
                                   "no_read_workqueue", "no_write_workqueue", "high_priority"):
                        die(f"{dmname}: option {o}: not understood")
                if ss not in (512, 1024, 2048, 4096):
                    die(f"{dmname}: sector size {ss}")
                under = mm_of(dev)
                crypt = dict(name=dmname, key_bytes=kb, key=kdesc, sector=ss, iv_offset=ivoff, iv_large=large,
                             offset=off, under=under, length=ln)
                for a_, n_, d_, c_ in chunks:
                    if d_ + n_ > ln * 512:
                        die(f"{dmname}: an extent past the device's end")
                    if d_ % ss or n_ % ss:
                        die(f"{dmname}: an extent not aligned to the {ss}-byte crypt sector")
                    new.append((a_, n_, d_ + off * 512, d_))
                notes.append(f"{name} ({dmname}): crypt {cipher}, key {kb} bytes ({kdesc}), iv_offset {ivoff}, "
                             f"sector {ss}{', iv_large_sectors' if large else ''}, on {under} at sector {off}")
            else:
                devs = {r[3][0] for r in rows}
                if len(devs) != 1:
                    die(f"{dmname}: a linear table over several devices: refused")
                under = mm_of(devs.pop())
                for a_, n_, d_, c_ in chunks:
                    while n_:
                        s = d_ // 512
                        row = next((r for r in rows if r[0] <= s < r[0] + r[1]), None)
                        if row is None:
                            die(f"{dmname}: sector {s} is in no segment")
                        st, ln, _, args = row
                        room = (st + ln) * 512 - d_
                        take = min(n_, room)
                        if c_ is not None:
                            die("a linear layer under the crypt layer: refused")
                        new.append((a_, take, d_ - st * 512 + int(args[1]) * 512, None))
                        a_, n_, d_ = a_ + take, n_ - take, d_ + take
                notes.append(f"{name} ({dmname}): linear, {len(rows)} segment(s), on {under}")
            chunks, mm = new, under
            continue
        if os.path.exists(f"{sysd}/partition"):
            start = int(sysread(f"{sysd}/start"))
            parent = os.path.basename(os.path.dirname(os.path.realpath(sysd)))
            notes.append(f"{name}: partition {sysread(f'{sysd}/partition')} of {parent}, start sector {start}")
            if crypt and crypt["under"] == mm:
                crypt["dev"] = f"/dev/{name}"
            chunks = [(a, n, d + start * 512, c) for a, n, d, c in chunks]
            mm = sysread(f"/sys/class/block/{parent}/dev")
            continue
        if crypt and crypt["under"] == mm and "dev" not in crypt:
            crypt["dev"] = f"/dev/{name}"
        return chunks, crypt, name


def luks_check(crypt, notes):
    txt = run(["cryptsetup", "luksDump", crypt["dev"]])
    ver = re.search(r"^Version:\s*(\d+)", txt, re.M)
    seg = re.search(r"^Data segments:\s*\n\s*0: crypt\s*\n((?:\t.*\n)+)", txt, re.M)
    if not ver or not seg:
        die(f"{crypt['dev']}: no LUKS version or data segment 0 in luksDump")
    s = seg.group(1)
    off = int(re.search(r"offset:\s*(\d+)", s).group(1))
    cip = re.search(r"cipher:\s*(\S+)", s).group(1)
    sec = int(re.search(r"sector:\s*(\d+)", s).group(1))
    kbits = [int(k) for k in re.findall(r"^\s*Key:\s*(\d+) bits", txt, re.M)]
    bad = []
    if off != crypt["offset"] * 512:
        bad.append(f"offset {off} against the table's {crypt['offset'] * 512}")
    if cip != "aes-xts-plain64":
        bad.append(f"cipher {cip}")
    if sec != crypt["sector"]:
        bad.append(f"sector {sec} against the table's {crypt['sector']}")
    if kbits and any(k != crypt["key_bytes"] * 8 for k in kbits):
        bad.append(f"keyslot key bits {kbits} against the table's {crypt['key_bytes'] * 8}")
    if bad:
        die(f"{crypt['dev']}: the LUKS header disagrees with dm-crypt's table: {'; '.join(bad)}")
    notes.append(f"{crypt['dev']}: LUKS{ver.group(1)}, data offset {off} bytes, {cip}, sector {sec}, "
                 f"{len(kbits)} keyslot(s): as the table")


# ---- the disk
def disk_identity(disk):
    sysd = f"/sys/block/{disk}"
    real = os.path.realpath(sysd)
    m = re.search(r"/([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])/(ata\d+)/", real)
    if not m:
        die(f"{disk}: not on an ATA port ({real})")
    bdf, ata = m.group(1), m.group(2)
    port = int(sysread(f"/sys/class/ata_port/{ata}/port_no")) - 1
    pci = f"/sys/bus/pci/devices/{bdf}"
    cls = int(sysread(f"{pci}/class"), 16)
    drv = os.path.basename(os.path.realpath(f"{pci}/driver")) if os.path.exists(f"{pci}/driver") else "none"
    if cls != 0x010601 or drv != "ahci":
        die(f"{bdf}: class {cls:06x}, driver {drv}: not an AHCI controller under the ahci driver")
    res = open(f"{pci}/resource").read().split("\n")
    abar = int(res[5].split()[0], 16)
    vpd = open(f"{sysd}/device/vpd_pg80", "rb").read()
    serial = vpd[4:4 + vpd[3]].decode("ascii", "replace").strip()
    return dict(bdf=bdf, port=port, abar=abar, model=sysread(f"{sysd}/device/model"), serial=serial,
                vendor=sysread(f"{sysd}/device/vendor"), ata=ata)


# ---- the GGUF headers (--ple), streamed: only the header is read
GG_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
            11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 20: (32, 18), 30: (1, 2)}
GG_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_header(path):
    f = open(path, "rb")

    def take(n):
        b = f.read(n)
        if len(b) != n:
            die(f"{path}: the GGUF header ends early")
        return b

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def string():
        return take(u64()).decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et, n = u32(), u64()
            if et == 8:
                for _ in range(n):
                    string()
                return None
            sz = struct.calcsize(GG_SCALAR[et])
            raw = take(sz * n)
            return list(array.array({4: "I", 5: "i", 10: "Q", 11: "q"}.get(et, "B"), raw)) if et in (4, 5, 10, 11) \
                else None
        return struct.unpack(GG_SCALAR[t], take(struct.calcsize(GG_SCALAR[t])))[0]

    if take(4) != b"GGUF":
        die(f"{path}: not a GGUF file")
    u32()
    nt, nkv = u64(), u64()
    kv, align = {}, 32
    for _ in range(nkv):
        k, t = string(), u32()
        kv[k] = value(t)
    align = kv.get("general.alignment", 32)
    tens = {}
    for _ in range(nt):
        name = string()
        dims = [u64() for _ in range(u32())]
        typ, off = u32(), u64()
        tens[name] = (dims, typ, off)
    data = -(-f.tell() // align) * align
    return kv, {n: (d, t, data + o) for n, (d, t, o) in tens.items()}


def ple_line(shard1, table_real, table_as, files_as):
    kv, t1 = gguf_header(shard1)
    _, t3 = gguf_header(table_real)
    p = "qwen4exp.ple."
    need = ["ngram_size", "heads_per_ngram", "eos_token_id", "layer_multipliers", "head_offsets", "head_vocab_sizes"]
    if any(p + k not in kv for k in need) or "token_embd.weight" not in t1 or "per_layer_token_embd.weight" not in t3:
        die("--ple: no qwen4exp.ple.* keys, token_embd.weight in the first shard or per_layer_token_embd.weight in the table")

    def row(t):
        dims, typ, off = t
        if typ not in GG_TYPES:
            die(f"--ple: ggml type {typ} not known")
        blk, bsz = GG_TYPES[typ]
        return off, dims[0] // blk * bsz, dims[1] if len(dims) > 1 else 1
    eo, er, en = row(t1["token_embd.weight"])
    po, pr, pn = row(t3["per_layer_token_embd.weight"])
    ng, per, eos = kv[p + "ngram_size"], kv[p + "heads_per_ngram"], kv[p + "eos_token_id"]
    mult, offs, voc = kv[p + "layer_multipliers"], kv[p + "head_offsets"], kv[p + "head_vocab_sizes"]
    nh = (ng - 1) * per
    if not 2 <= ng <= 8 or len(mult) < ng or len(offs) < nh or len(voc) < nh or nh > 64:
        die("--ple: the hash constants do not fit (n-gram 2..8, at most 64 heads)")
    s1as = files_as.get(os.path.realpath(shard1), shard1)
    return (f"ple {s1as} {eo} {er} {en} {table_as} {po} {pr} {pn} {ng} {per} {eos} "
            + " ".join(str(m & ((1 << 64) - 1)) for m in mult[:ng]) + " "
            + " ".join(str(o) for o in offs[:nh]) + " " + " ".join(str(v) for v in voc[:nh]))


def main():
    args = sys.argv[1:]
    ple, test = None, None
    while args and args[0].startswith("--"):
        if args[0] == "--ple" and len(args) > 1:
            ple, args = args[1], args[2:]
        elif args[0] == "--test-disk" and len(args) > 1:
            test, args = dict(kv.split("=", 1) for kv in args[1].split(",")), args[2:]
        else:
            die(__doc__)
    if not args:
        die(__doc__)
    out, disk_name, crypt_all, files_as = [], None, None, {}
    for spec in args:
        real, _, as_path = spec.partition("=")
        as_path = as_path or real
        real = os.path.realpath(real)
        files_as[real] = as_path
        size, ext = fiemap(real)
        notes = [f"{as_path}: {real}, {size} bytes, {len(ext)} extents (FIEMAP); {filefrag_check(real, ext)}"]
        st = os.stat(real)
        mm = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
        chunks, crypt, disk = through_layers(mm, [(lo, ln, ph) for lo, ph, ln in ext], notes)
        if crypt is None:
            die(f"{real}: no crypt layer under it (own.bin reads only the encrypted layout)")
        luks_check(crypt, notes)
        if disk_name and (disk != disk_name or crypt != crypt_all):
            die("the files lie on different disks or crypt layers: one map, one disk")
        disk_name, crypt_all = disk, crypt
        chunks.sort()
        lines = []
        for a, n, d, c in chunks:
            if d % 512:
                die("an extent not on a 512-byte sector")
            lines.append(f"x {a} {n} {d // 512} {c // 512}")
        out.append((as_path, size, lines, notes, real))
    sectors = int(sysread(f"/sys/block/{disk_name}/size"))
    lbs = int(sysread(f"/sys/block/{disk_name}/queue/logical_block_size"))
    if lbs != 512:
        die(f"{disk_name}: logical sectors of {lbs} bytes: only 512 is understood")
    if test:
        ident = dict(bdf=test["bdf"], port=int(test["port"]), abar=int(test.get("abar", "0"), 0),
                     model=test["model"], serial=test["serial"], vendor="test", ata="test")
    else:
        ident = disk_identity(disk_name)
    for as_path, size, lines, notes, real in out:
        last = max(int(l.split()[3]) + int(l.split()[2]) // 512 for l in lines)
        if last > sectors:
            die(f"{as_path}: an extent past the disk's end")
    c = crypt_all
    print(f"# table_map.py: {len(out)} file(s) on {disk_name} ({ident['vendor']} {ident['model']}, {sectors} sectors), "
          f"AHCI {ident['bdf']} port {ident['port']} ({ident['ata']}); read-only steps only, no key material")
    for _, _, _, notes, _ in out:
        for n in notes:
            print(f"# {n}")
    print("version 1")
    print(f"disk_bdf {ident['bdf']}")
    print(f"disk_port {ident['port']}")
    print(f"disk_abar {ident['abar']:#x}")
    print(f"disk_sectors {sectors}")
    print(f"disk_model {ident['model']}")
    print(f"disk_serial {ident['serial']}")
    print(f"crypt aes-xts-plain64 key_bytes {c['key_bytes']} sector {c['sector']} iv_offset {c['iv_offset']} "
          f"iv_large {c['iv_large']} key {c['key']}")
    for as_path, size, lines, notes, real in out:
        print(f"file {as_path} {size} {len(lines)}")
        print("\n".join(lines))
    if ple:
        if len(out) != 1:
            die("--ple: give the table as the one file")
        print(ple_line(ple, out[0][4], out[0][0], files_as))


if __name__ == "__main__":
    main()
