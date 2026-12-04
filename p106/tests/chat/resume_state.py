#!/usr/bin/env python3
"""A state file for gp10x_chat --resume at the desk (LA94): written as gp10x_hold_save writes one (gp10x_resume.asm:
the 4,096-byte header, the .data/.bss image from g_state_lo to g_state_hi, the mapping records, the maps and open
files as text), for a holder that set up no card and mapped nothing, so a resume of it touches no card and makes no
mapping. The image is the binary's own .data and a zeroed .bss (a holder's text side and host tables are untouched:
it never runs chat_cli nor chat_setup), with the values a real holder leaves in the variables the resumed run must
replace planted as stale ones: --hold's state file (a path in the image, so a resume that kept it would write it and
hold), the paths (argv1..3, chat_shard1, chat_state, chat_shard3), the plan (chat_mode, chat_n_ids, chat_ids,
n_pass_prompt, n_seq, tseq) and the start time.

  resume_state.py <gp10x_chat> <out state file> <the hold path planted> [--hash-off] [--magic-off]

--hash-off and --magic-off write a state another build would have written (the hash) or no state at all (the magic),
the checks' controls. Prints the state range and what was planted.
"""
import struct
import subprocess
import sys

FNV0, FNVP, M64 = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1
H_SIZE = 4096


def fnv1a(data):
    h = FNV0
    for b in data:
        h = ((h ^ b) * FNVP) & M64
    return h


def loads(elf):
    """the PT_LOAD segments: (vaddr, file offset, filesz, memsz)"""
    assert elf[:4] == b"\x7fELF" and elf[4] == 2, "not an ELF64 file"
    phoff, = struct.unpack_from("<Q", elf, 32)
    phentsize, phnum = struct.unpack_from("<HH", elf, 54)
    out = []
    for i in range(phnum):
        p_type, _, p_off, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack_from("<IIQQQQQQ", elf, phoff + i * phentsize)
        if p_type == 1:
            out.append((p_vaddr, p_off, p_filesz, p_memsz))
    return out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    binary, out, hold = a[0], a[1], a[2].encode()
    elf = open(binary, "rb").read()
    syms, seen = {}, {}
    for line in subprocess.run(["nm", binary], capture_output=True, text=True, check=True).stdout.splitlines():
        f = line.split()
        if len(f) == 3:
            syms[f[2]] = int(f[0], 16)
            seen[f[2]] = seen.get(f[2], 0) + 1
    planted = ("path", "hold_path", "argv1", "argv2", "argv3", "chat_shard1", "chat_state", "chat_shard3", "chat_mode",
               "chat_n_ids", "n_pass_prompt", "n_seq", "t0", "chat_ids", "tseq", "g_state_lo", "g_state_hi")
    for s in planted:
        assert seen.get(s) == 1, f"{s}: {seen.get(s, 0)} symbols of that name in {binary}"
    lo, hi = syms["g_state_lo"], syms["g_state_hi"]
    img = bytearray(hi - lo)
    for vaddr, off, filesz, memsz in loads(elf):
        a0, a1 = max(lo, vaddr), min(hi, vaddr + filesz)
        if a0 < a1:
            img[a0 - lo:a1 - lo] = elf[off + a0 - vaddr:off + a1 - vaddr]

    def put(sym, data, at=0):
        o = syms[sym] - lo + at
        assert 0 <= o and o + len(data) <= len(img), f"{sym} is outside the state range"
        img[o:o + len(data)] = data

    def q(sym, v):
        put(sym, struct.pack("<Q", v & M64))

    stale = b"/nonexistent/stale-00001-of-00003.gguf\0"
    put("path", hold + b"\0")                              # --hold's state file, as the holder had it
    put("path", stale, 512)
    q("hold_path", syms["path"])
    for s in ("argv1", "argv2", "argv3", "chat_shard1", "chat_state"):
        q(s, syms["path"] + 512)
    put("chat_shard3", stale)
    q("chat_mode", 3)
    q("chat_n_ids", 7)
    q("n_pass_prompt", 9)
    q("n_seq", 99)
    q("t0", 1)
    put("chat_ids", b"\xff" * 256)
    put("tseq", b"\xff" * 256)
    h = bytearray(H_SIZE)
    struct.pack_into("<8s", h, 0, b"XXXXXXXX" if "--magic-off" in sys.argv else b"LA79HOLD")
    exe = fnv1a(elf) ^ (1 if "--hash-off" in sys.argv else 0)
    rec_off = H_SIZE + len(img)
    # magic, version, the binary's hash, lo, hi, image offset and length, records (none), maps, open files, cards, pid
    struct.pack_into("<QQQQQQQQQQQQQQ", h, 8, 1, exe, lo, hi, H_SIZE, len(img), rec_off, 0, rec_off, 0, rec_off, 0,
                     0, 0)
    open(out, "wb").write(bytes(h) + bytes(img))
    print(f"state range {lo:#x}..{hi:#x}: {len(img)} bytes of .data/.bss; binary FNV-1a {fnv1a(elf):016x}; "
          f"planted: hold path, 5 paths, the plan, the start time")


main()
