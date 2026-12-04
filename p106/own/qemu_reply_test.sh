#!/usr/bin/env bash
# p106/own/qemu_reply_test.sh <out dir> [<reply program> <its state file>]: own.bin's reply mode in QEMU (QUEUES LA90
# step 2), in the QEMU image (p106/docker/Dockerfile.qemu), from the fork's top folder. Builds own.bin, own_load and the
# bench (build.sh) and qemu_fake_reply; the loader (--qemu 1024 --save-segs) lays the segments out as it would for a
# kexec (own.bin at 64 MiB, the program's image at its link address, the blob of files after own.bin) and qemu_entry
# copies them there and enters own.bin as kexec_load leaves the CPU, on QEMU's standard VGA at 1920x1080x32.
#   fake:  qemu_fake_reply, which checks each kind of system call the reply test makes (files handed over whole and as
#          rows, fresh memory at a fixed address above 64 GiB and anywhere, a card QEMU lacks, readlink, the clock, a
#          call not served, a file written), then prints the reply test's summary lines: the end screen with the
#          tokens as text from the vocabulary GGUF (VOCAB, default /work/flashnext/flashnext_vocab.gguf), PASS
#   real:  with a reply program and its holder's state (LA79's, from rig 2): the reply test itself resumes through the
#          layer (the state file read, its own hash checked, .data/.bss read back) and stops at its first card, which
#          QEMU does not have; the end screen shows its lines and FAIL
# Each run: a screenshot (PNG), the serial output (every line the program and own.bin wrote), QEMU's exception log.
set -eu
OUT=${1:?out dir}
PROG=${2:-}
STATE=${3:-}
VOCAB=${VOCAB:-/work/flashnext/flashnext_vocab.gguf}
mkdir -p "$OUT"
p106/own/build.sh "$OUT" > "$OUT/build.txt" 2>&1 || { cat "$OUT/build.txt"; exit 1; }
cat "$OUT/build.txt"
nasm -f elf64 -Werror -o "$OUT/fake.o" p106/own/qemu_fake_reply.asm
ld -static -nostdlib -o "$OUT/qemu_fake_reply" "$OUT/fake.o"
# the fake's files: one handed over whole, one of which one row is handed over; its holder's state: a header only
# (the loader checks the program's hash against it)
python3 - "$OUT" <<'EOF'
import os, random, struct, sys
out = sys.argv[1]
r = random.Random(90)
open(f"{out}/whole.bin", "wb").write(bytes(r.getrandbits(8) for _ in range(5000)))
big = bytes(r.getrandbits(8) for _ in range(1 << 20))
open(f"{out}/rows.bin", "wb").write(big)
off, n = 300000, 1100
h = 0xcbf29ce484222325
for b in big[off:off + n]:
    h = ((h ^ b) * 0x100000001b3) & ((1 << 64) - 1)
open(f"{out}/rows.txt", "w").write(f"{out}/rows.bin {off} {n}  # one row\n")
open(f"{out}/row_args", "w").write(f"{off} {n} {h:016x}\n")
prog = open(f"{out}/qemu_fake_reply", "rb").read()
h = 0xcbf29ce484222325
for b in prog:
    h = ((h ^ b) * 0x100000001b3) & ((1 << 64) - 1)
hdr = b"LA79HOLD" + struct.pack("<QQQQQQQQQQQQQQ", 1, h, 0x401000, 0x402000, 4096, 4096, 4096, 0, 4096, 0, 4096, 0, 0, 1)
open(f"{out}/fake_state.bin", "wb").write(hdr + bytes(4096 - len(hdr)))
EOF
read -r ROFF RLEN RHASH < "$OUT/row_args"
run() {                                         # name, segments file, seconds before the screenshot
    rm -f "$OUT/$1.ppm" "$OUT/$1.serial" "$OUT/$1.qemu.log"
    ( sleep "$3"; echo "screendump $OUT/$1.ppm"; sleep 2; echo "info registers"; sleep 1; echo quit ) |
        timeout 300 qemu-system-x86_64 -machine pc -cpu max -m 1024 -vga std -display none -no-reboot -no-shutdown \
            -kernel "$OUT/qemu_entry.bin" -initrd "$2" \
            -serial "file:$OUT/$1.serial" -monitor stdio -d int,cpu_reset -D "$OUT/$1.qemu.log" \
            > "$OUT/$1.monitor" 2>&1 || true
    python3 - "$OUT/$1.ppm" "$OUT/$1.png" <<'EOF'
import struct, sys, zlib
src, dst = sys.argv[1], sys.argv[2]
d = open(src, 'rb').read()
parts, i = [], 0
while len(parts) < 4:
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
    echo "== $1: exceptions and resets QEMU saw (after its own two resets)"
    grep -E "^check_exception|^ *[0-9]+: v=|Triple fault|CPU Reset" "$OUT/$1.qemu.log" | head -20 || true
}
echo "== fake: the loader"
"$OUT/own_load" --qemu 1024 --save-segs "$OUT/fake.segs" "$OUT/own.bin" --reply "$OUT/qemu_fake_reply" \
    --state "$OUT/fake_state.bin" --file "$OUT/whole.bin" --rows "$OUT/rows.txt" --vocab "$VOCAB" -- \
    "$OUT/whole.bin" "$OUT/rows.bin" "$ROFF" "$RLEN" "$RHASH"
run fake "$OUT/fake.segs" "${WAIT:-20}"
if [ -n "$PROG" ]; then
    echo "== real: the loader"
    "$OUT/own_load" --qemu 1024 --save-segs "$OUT/real.segs" "$OUT/own.bin" --reply "$PROG" --state "$STATE" \
        --vocab "$VOCAB" -- --resume "$STATE" /shard1.gguf /snap /shard3.gguf
    run real "$OUT/real.segs" "${WAIT_REAL:-60}"
fi
