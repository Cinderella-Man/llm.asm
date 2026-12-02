#!/usr/bin/env python3
"""Carve CUDA fatbins that a program keeps as plain data (not in its .nv_fatbin section).

Miner Llama's hand-written PTX kernels are compiled to fatbins at build time and embedded as byte arrays, so
cuobjdump, which reads only the .nv_fatbin section, does not list them. This finds every fatbin header (magic
0xBA55ED50, version, header size, payload size) in the file, outside the .nv_fatbin section, and writes each one out.

  carve_fatbins.py <binary> <out dir>
"""
import os
import struct
import sys

MAGIC = struct.pack("<I", 0xBA55ED50)


def nv_fatbin_range(data):
    """(start, end) file offsets of the ELF section .nv_fatbin, or None."""
    if data[:4] != b"\x7fELF":
        return None
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    stroff = sh[shstrndx][4]
    for s in sh:
        name = data[stroff + s[0]: data.index(b"\0", stroff + s[0])].decode()
        if name == ".nv_fatbin":
            return s[4], s[4] + s[5]
    return None


def main():
    data = open(sys.argv[1], "rb").read()
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    skip = nv_fatbin_range(data)
    n, pos = 0, 0
    while True:
        pos = data.find(MAGIC, pos)
        if pos < 0:
            break
        version, hsize, fsize = struct.unpack_from("<HHQ", data, pos + 4)
        inside = skip and skip[0] <= pos < skip[1]
        if not inside and version == 1 and hsize == 16 and 0 < fsize < 64 << 20:
            with open(os.path.join(out, f"carved_{pos:x}.fatbin"), "wb") as f:
                f.write(data[pos: pos + hsize + fsize])
            n += 1
            pos += hsize + fsize
        else:
            pos += 4
    print(f"carved {n} fatbins outside .nv_fatbin {skip}")


if __name__ == "__main__":
    main()
