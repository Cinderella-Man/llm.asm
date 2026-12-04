#!/usr/bin/env bash
# p106/tests/disk/check_readonly.sh: own.bin's AHCI driver can only read (QUEUES LA91, p106/docs/own_disk.md), in the
# build image, from the fork's top folder. (1) ah_issue, assembled into a harness with a fake port, is offered all 256
# ATA command codes: it must refuse 253 without touching the port and issue the three reads (IDENTIFY, READ DMA EXT,
# READ FPDMA QUEUED) with the write bit clear. (2) The source: PxCI and PxSACT are written only in ah_issue, the FIS's
# command byte is written only there, and the command list's first dword only as "5 | (1 << 16)" (write bit clear).
set -eu
t=$(mktemp -d)
nasm -f elf64 -Werror -I p106/own/ -o "$t/guard.o" p106/tests/disk/ahci_guard_elf.asm
gcc -O2 -Wall -Wextra -no-pie -o "$t/guard" p106/tests/disk/ahci_guard_test.c "$t/guard.o"
"$t/guard"
python3 -I - p106/own/own_ahci.asm p106/own/own_disk.asm p106/own/own_layer.asm p106/own/own.asm <<'PY'
import re, sys
bad = []
for path in sys.argv[1:]:
    fn = None
    for n, line in enumerate(open(path), 1):
        code = line.split(";")[0]
        m = re.match(r"^([A-Za-z_][\w]*):", code)
        if m:
            fn = m.group(1)
        if re.search(r"\bmov\s+(dword\s+)?\[[^\]]*\bAP_(CI|SACT)\b[^\]]*\]\s*,", code) or \
           re.search(r"\b(or|and|xor|add|bts)\s+(dword\s+)?\[[^\]]*\bAP_(CI|SACT)\b", code):
            if fn != "ah_issue":
                bad.append(f"{path}:{n}: PxCI/PxSACT written in {fn}")
        if re.search(r"\[rbx \+ 2\]", code) and path.endswith("own_ahci.asm") and fn != "ah_issue":
            bad.append(f"{path}:{n}: a FIS command byte written in {fn}")
        if "1 << 16" in code and path.endswith("own_ahci.asm") and not re.search(r"dword \[r12 \+ rax\], 5 \| \(1 << 16\)", code):
            bad.append(f"{path}:{n}: a command header written another way")
src = open("p106/own/own_ahci.asm").read()
defs = dict(re.findall(r"^%define (ATA_\w+)\s+(0x[0-9a-f]+)", src, re.M))
if defs != {"ATA_IDENTIFY": "0xec", "ATA_READ_DMA_EXT": "0x25", "ATA_READ_FPDMA": "0x60"}:
    bad.append(f"the ATA command constants are {defs}")
body = src[src.index("\nah_issue:"):src.index(".ok:", src.index("\nah_issue:"))]
if sorted(re.findall(r"cmp\s+eax, (ATA_\w+)", body)) != ["ATA_IDENTIFY", "ATA_READ_DMA_EXT", "ATA_READ_FPDMA"]:
    bad.append("ah_issue's list of allowed commands changed")
for b in bad:
    print(b)
print(f"source: PxCI/PxSACT, the FIS command byte and the command header written only in ah_issue, its list "
      f"{sorted(defs.values())}: {'FAIL' if bad else 'PASS'}")
sys.exit(1 if bad else 0)
PY
rm -rf "$t"
