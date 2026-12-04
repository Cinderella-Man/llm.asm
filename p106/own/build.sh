#!/usr/bin/env bash
# p106/own/build.sh [out dir]: builds own.bin (the program), own_load (the loader, static, linked at 256 MiB: the reply program's image goes at 4 MiB) and qemu_entry.bin (the QEMU
# bench) in the build image (p106/docker/Dockerfile), from the fork's top folder. QUEUES LA90; p106/docs/own_program.md.
set -eu
OUT=${1:-out/own}
mkdir -p "$OUT"
nasm -f bin -I p106/own/ -I 02-baremetal-os/ -o "$OUT/own.bin" -l "$OUT/own.lst" p106/own/own.asm
nasm -f bin -I p106/own/ -o "$OUT/qemu_entry.bin" p106/own/qemu_entry.asm
gcc -O2 -static -Wl,-Ttext-segment=0x10000000 -Wall -Wextra -o "$OUT/own_load" p106/own/own_load.c
md5sum "$OUT/own.bin" "$OUT/own_load" "$OUT/qemu_entry.bin"
ls -l "$OUT/own.bin" "$OUT/own_load" "$OUT/qemu_entry.bin"
