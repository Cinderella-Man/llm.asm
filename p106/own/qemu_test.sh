#!/usr/bin/env bash
# p106/own/qemu_test.sh [out dir]: own.bin in QEMU (QUEUES LA90), in the QEMU image (p106/docker/Dockerfile.qemu), from
# the fork's top folder. Builds the program and the bench (build.sh), then boots it twice on QEMU's standard VGA at
# 1920x1080x32, entered as kexec_load leaves the CPU (qemu_entry.asm): the normal path (no cards: "NO CARD"), then the
# exception self-test ("fault" on the command line). Each run: a screenshot from QEMU's monitor (PNG), the program's
# serial output, QEMU's log of exceptions and resets.
set -eu
OUT=${1:-out/own}
p106/own/build.sh "$OUT" > "$OUT.build.txt" 2>&1 || { cat "$OUT.build.txt"; exit 1; }
cat "$OUT.build.txt"
run() {                                         # name, command line
    rm -f "$OUT/$1.ppm" "$OUT/$1.serial" "$OUT/$1.qemu.log"
    ( sleep "${WAIT:-10}"; echo "screendump $OUT/$1.ppm"; sleep 2; echo "info registers"; sleep 1; echo quit ) |
        timeout 90 qemu-system-x86_64 -machine pc -cpu max -m 512 -vga std -display none -no-reboot -no-shutdown \
            -kernel "$OUT/qemu_entry.bin" -initrd "$OUT/own.bin" -append "$2" \
            -serial "file:$OUT/$1.serial" -monitor stdio -d int,cpu_reset -D "$OUT/$1.qemu.log" \
            > "$OUT/$1.monitor" 2>&1 || true
    python3 - "$OUT/$1.ppm" "$OUT/$1.png" <<'EOF'
import struct, sys, zlib
src, dst = sys.argv[1], sys.argv[2]
d = open(src, 'rb').read()
parts, i = [], 0
while len(parts) < 4:                           # P6 width height maxval, then the pixels
    while d[i:i + 1].isspace(): i += 1
    j = i
    while not d[j:j + 1].isspace(): j += 1
    parts.append(d[i:j]); i = j
i += 1
w, h = int(parts[1]), int(parts[2])
px = d[i:i + w * h * 3]
raw = b''.join(b'\0' + px[y * w * 3:(y + 1) * w * 3] for y in range(h))
def chunk(t, b): return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b) & 0xffffffff)
open(dst, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
                      chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
print(dst, w, h)
EOF
    echo "== $1: serial"
    cat "$OUT/$1.serial"
    echo "== $1: exceptions and resets QEMU saw"
    grep -E "^check_exception|^ *[0-9]+: v=|Triple fault|CPU Reset" "$OUT/$1.qemu.log" | head -20 || true
}
run normal ""
run fault "fault"
# the framebuffer's GiB mapped through a page directory of its own, as on rig 2 (whose framebuffer is above 8 GiB):
# the same program built with 2 MiB pages for the first 2 GiB only, so QEMU's framebuffer (at 4 GiB - 48 MiB) is above
nasm -f bin -DLOW_GB=2 -I p106/own/ -I 02-baremetal-os/ -o "$OUT/own_lowgb2.bin" p106/own/own.asm
cp "$OUT/own.bin" "$OUT/own_main.bin"
cp "$OUT/own_lowgb2.bin" "$OUT/own.bin"
run lowgb2 ""
cp "$OUT/own_main.bin" "$OUT/own.bin"
