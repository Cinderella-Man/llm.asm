#!/usr/bin/env python3
"""Write one function's machine code (its .text.<name> section) from a CUDA cubin; GNU objcopy does not read cubins.

  elf_text.py <cubin> <function> <out.bin>      (function: the mangled name; '--list' lists the .text sections)
"""
import struct
import sys


def sections(data):
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    stroff = sh[shstrndx][4]
    for s in sh:
        name = data[stroff + s[0]: data.index(b"\0", stroff + s[0])].decode()
        yield name, data[s[4]: s[4] + s[5]]


def main():
    data = open(sys.argv[1], "rb").read()
    if sys.argv[2] == "--list":
        for name, body in sections(data):
            if name.startswith(".text."):
                print(len(body), name[6:])
        return
    for name, body in sections(data):
        if name == ".text." + sys.argv[2]:
            open(sys.argv[3], "wb").write(body)
            return
    sys.exit(f"no section .text.{sys.argv[2]}")


if __name__ == "__main__":
    main()
