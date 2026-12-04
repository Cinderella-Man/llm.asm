#!/usr/bin/env bash
# p106/tests/disk/check_xts.sh [reference dir]: own.bin's AES-XTS (p106/own/own_xts.asm) against Linux's dm-crypt, in the
# build image, from the fork's top folder (QUEUES LA91, p106/docs/own_disk.md). The committed references
# (p106/tests/disk/xts{512,4096}.ref with testkey{512,4096}.txt) are 8 sectors of disk_image.sh's test disks; give the
# folder of a full disk_image.sh run (xts{512,4096}.bin, key{512,4096}.txt) to check its 255 sectors a size instead. Also the ISA: AES-NI and SSE2 only, none of the
# instructions the rig's Celeron lacks.
set -eu
REF=${1:-p106/tests/disk}
t=$(mktemp -d)
nasm -f elf64 -Werror -I p106/own/ -o "$t/xts.o" p106/tests/disk/xts_elf.asm
gcc -O2 -Wall -Wextra -o "$t/xts_test" p106/tests/disk/xts_test.c "$t/xts.o"
python3 -I scripts/check_isa.py --profile kbl "$t/xts.o" | head -n 1
for s in 512 4096; do
    k=$REF/key$s.txt; [ -f "$k" ] || k=$REF/testkey$s.txt
    r=$REF/xts$s.bin; [ -f "$r" ] || r=$REF/xts$s.ref
    "$t/xts_test" "$r" "$k"
done
rm -rf "$t"
