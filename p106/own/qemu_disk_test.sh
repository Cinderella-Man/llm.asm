#!/usr/bin/env bash
# p106/own/qemu_disk_test.sh <out dir> <disk dir>: own.bin reads the table from an encrypted SATA disk in QEMU (QUEUES
# LA91, p106/docs/own_disk.md), in the disk image (p106/docker/Dockerfile.disk; no privileges), from the fork's top
# folder, with /models a writable folder of its own (docker -v <dir>:/models). <disk dir>: p106/own/disk_image.sh's
# output (disk512.img and disk4096.img with their maps and test keys).
#
# Builds own.bin, own_load, the bench (build.sh) and qemu_disk_reply (the stand-in that reads the table as the reply
# test reads Flash-Next's); makes a fake first shard (token_embd rows that begin with their token), the n-gram layout
# (the map's "ple" line: the test table's rows, made-up hash constants), the stand-in's plan (disk_plan.py: 2 tokens of
# context, 24 fed, 2000 random rows), a draft (the fed tokens, one of them wrong), and "the rows Linux read" (/models/table.gguf,
# a sparse file with the generator's bytes at the first 4 tokens' 64 rows and 40 more), which own.bin checks the disk's
# against before the program runs. Then QEMU (-machine pc, 1 GiB, an ICH9 AHCI controller at 00:04.0 with the disk on
# port 1; snapshot=on, as IDE drives cannot be read-only: any write would go to a throwaway overlay) boots qemu_entry -> own.bin with the segments own_load wrote, and its log traces every ATA
# command the emulated drive executed. Runs:
#   ncq512    the 512-byte-sector disk (key in the keyring under Linux), NCQ: stand-in PASS, check all the same
#   dma4096   the 4096-byte-sector disk, READ DMA EXT (--disk-flags 2), the HBA reset path (1)
#   guard     the 512 disk, own.bin asks its own driver for a WRITE DMA EXT once (4): refused, nothing sent
#   badrow    control: one of "the rows Linux read" changed: the check must count 1 differ and the end screen FAIL
#   nodraft   the 512 disk without the draft: the rows still asked for 16 together, nothing ahead
#   wrongdisk control: the map names another disk (its serial): IDENTIFY only, not one read; the rows Linux read are
#             served from RAM, the rest -EIO; the end screen FAIL
#   hosted    own_load --hosted (as under Linux on a rig): the raw sectors read by the loader from disk512.img
# Read-only test: in every run's trace (QEMU's own: ide_bus_exec_cmd, execute_ncq_command_*, ide_sector_write) only
# IDENTIFY (0xec), READ DMA EXT (0x25) and NCQ reads, from SeaBIOS as from own.bin; no NCQ write, no unsupported command,
# no sector written; the disk images' sha256 as before (the folder is mounted read-only too).
set -eu
OUT=${1:?out dir}
DISK=${2:?disk dir}
mkdir -p "$OUT"
p106/own/build.sh "$OUT" > "$OUT/build.txt" 2>&1 || { cat "$OUT/build.txt"; exit 1; }
cat "$OUT/build.txt"
nasm -f elf64 -Werror -o "$OUT/disk_reply.o" p106/own/qemu_disk_reply.asm
nasm -f elf64 -Werror -o "$OUT/ple.o" 00-engine/kernels/sm61/gp10x_ple.asm
ld -static -nostdlib -z noexecstack -o "$OUT/qemu_disk_reply" "$OUT/disk_reply.o" "$OUT/ple.o"
python3 -I scripts/check_isa.py --profile kbl "$OUT/own.bin" 2>/dev/null | head -n 1 || true
for S in 512 4096; do sha256sum "$DISK/disk$S.img" | cut -d' ' -f1 > "$OUT/before$S.sha256"; done
python3 -I - "$OUT" "$DISK" <<'EOF'
import os, random, struct, sys
out, disk = sys.argv[1], sys.argv[2]
r = random.Random(91)
HDR, ROW, NROWS = 4194301, 90, 3495253                     # disk_image.sh's table
def row(q):
    k = (37 * q + (q >> 8)) & 0xff
    return struct.pack("<Q", q) + bytes((k + i) & 0xff for i in range(82))
# a fake first shard: token_embd at EMB_OFF, rows of EMB_ROW bytes beginning with their token
EMB_OFF, EMB_ROW, VOCAB = 1000, 256, 4096
with open(f"{out}/shard1.gguf", "wb") as f:
    f.write(bytes(EMB_OFF))
    for t in range(VOCAB):
        f.write(struct.pack("<Q", t) + bytes(EMB_ROW - 8))
# the n-gram layout: 3-grams, 8 heads, made-up multipliers and head sizes inside the table
NG, PER, EOS = 3, 8, VOCAB - 1
mult = [r.getrandbits(64) for _ in range(NG)]
offs = [h * 210000 for h in range(16)]
voc = [199999 - 2 * h for h in range(16)]
ple_line = (f"ple {out}/shard1.gguf {EMB_OFF} {EMB_ROW} {VOCAB} /models/table.gguf {HDR} {ROW} {NROWS} {NG} {PER} {EOS} "
            + " ".join(map(str, mult)) + " " + " ".join(map(str, offs)) + " " + " ".join(map(str, voc)))
for s in (512, 4096):
    m = open(f"{disk}/map{s}.txt").read()
    open(f"{out}/map{s}.txt", "w").write(m + ple_line + "\n")
# the rows of a token (handover_rows.py's rule)
def ple_rows(tok, preds):
    ctx, cut = [tok], False
    for s_ in range(1, NG):
        v = -1 if cut else preds[NG - 1 - s_]
        if v < 0 or v == EOS:
            cut = True
        ctx.append(EOS if cut else v)
    rows = []
    for n in range(2, NG + 1):
        mixed = 0
        for i in range(n):
            mixed ^= (ctx[i] * mult[i]) & ((1 << 64) - 1)
        for g in range(PER):
            h = (n - 2) * PER + g
            rows.append(mixed % voc[h] + offs[h])
    return rows
ctx = [r.randrange(VOCAB - 1) for _ in range(NG - 1)]
feed = [r.randrange(VOCAB - 1) for _ in range(24)]
open(f"{out}/tokens.txt", "w").write("context " + " ".join(map(str, ctx)) + "\nfeed " + " ".join(map(str, feed)) + "\n")
draft = list(feed)
draft[7] = (draft[7] + 1) % (VOCAB - 1)                     # one wrong guess
open(f"{out}/draft.txt", "w").write("context " + " ".join(map(str, ctx)) + "\nfeed " + " ".join(map(str, draft)) + "\n")
# "the rows Linux read": the first 4 tokens' rows and 40 more, in a sparse /models/table.gguf
hist, picked = list(ctx), []
for t in feed[:4]:
    picked += ple_rows(t, hist)
    hist = hist[1:] + [t]
picked += [r.randrange(NROWS) for _ in range(40)]
size = HDR + ROW * NROWS
for name, bad in (("table.gguf", None), ("table_bad.gguf", picked[5])):
    os.makedirs("/models", exist_ok=True)
    with open(f"/models/{name}", "wb") as f:
        f.truncate(size)
        for q in picked:
            b = bytearray(row(q))
            if q == bad:
                b[40] ^= 1
            f.seek(HDR + ROW * q)
            f.write(b)
lines = [f"/models/table.gguf {HDR + ROW * q} {ROW}  # row {q}" for q in picked]
open(f"{out}/rows.txt", "w").write("\n".join(lines) + "\n")
print(f"tokens: {len(feed)} after {len(ctx)} of context; Linux's rows: {len(picked)}")
EOF
python3 -I p106/own/disk_plan.py "$OUT/map512.txt" "$OUT/tokens.txt" "$OUT/qemu_disk_reply" "$OUT/plan.bin" "$OUT/fake_state.bin"
fail=0
run() {   # name, sector size, extra loader options...
    local name=$1 s=$2
    shift 2
    echo "== $name: the loader"
    "$OUT/own_load" --qemu 1024 --save-segs "$OUT/$name.segs" "$OUT/own.bin" --reply "$OUT/qemu_disk_reply" \
        --state "$OUT/fake_state.bin" --file "$OUT/shard1.gguf" --file "$OUT/plan.bin" --rows "$OUT/rows.txt" \
        --disk "$OUT/map$s.txt" --disk-key-file "$DISK/key${s%w}.txt" "$@" -- "$OUT/plan.bin" || { fail=1; return; }
    rm -f "$OUT/$name.ppm" "$OUT/$name.serial" "$OUT/$name.qemu.log"
    ( sleep "${WAIT:-40}"; echo "screendump $OUT/$name.ppm"; sleep 2; echo quit ) |
        timeout 300 qemu-system-x86_64 -machine pc -cpu max -m 1024 -vga std -display none -no-reboot -no-shutdown \
            -kernel "$OUT/qemu_entry.bin" -initrd "$OUT/$name.segs" \
            -drive "if=none,id=d0,file=$DISK/disk${s%w}.img,format=raw,snapshot=on" \
            -device ahci,id=ahci0,addr=0x4 -device "ide-hd,drive=d0,bus=ahci0.1,serial=LA91T${s%w},model=LA91 TEST DISK" \
            -serial "file:$OUT/$name.serial" -monitor stdio -d int,cpu_reset,trace:ide_bus_exec_cmd,trace:execute_ncq_command_read,trace:execute_ncq_command_write,trace:execute_ncq_command_unsup,trace:ide_sector_write,trace:ahci_reset_port,trace:ahci_reset \
            -D "$OUT/$name.qemu.log" > "$OUT/$name.monitor" 2>&1 || true
    python3 -I - "$OUT/$name.ppm" "$OUT/$name.png" <<'EOF'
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
EOF
    echo "== $name: serial (own.bin's lines about the disk and the stand-in's)"
    grep -E "disk|AHCI|IDENTIFY|port started|reads:|check:|groups|guard|stand-in|rows|tokens|PASS|FAIL|EXCEPTION" "$OUT/$name.serial" || true
    echo "== $name: ATA commands the drive executed (QEMU's trace), before own.bin's link reset (the firmware's) and after"
    local fw ours n
    n=$(grep -n "ahci_reset_port" "$OUT/$name.qemu.log" | tail -n 1 | cut -d: -f1)
    n=${n:-0}
    fw=$(head -n "$n" "$OUT/$name.qemu.log" | grep -oE "ide_bus_exec_cmd.*cmd 0x[0-9a-f]+|execute_ncq_command_[a-z]+|ide_sector_write" |
         sed -E 's/.*(cmd 0x[0-9a-f]+)/\1/' | sort | uniq -c || true)
    ours=$(tail -n +"$((n + 1))" "$OUT/$name.qemu.log" | grep -oE "ide_bus_exec_cmd.*cmd 0x[0-9a-f]+|execute_ncq_command_[a-z]+|ide_sector_write" |
           sed -E 's/.*(cmd 0x[0-9a-f]+)/\1/' | sort | uniq -c || true)
    echo "firmware (SeaBIOS):"; echo "$fw"
    echo "own.bin:"; echo "$ours"
    echo "$ours" > "$OUT/$name.trace"
    if echo "$ours" | grep -vE "cmd 0xec$|cmd 0x25$|execute_ncq_command_read$|^$" | grep -q .; then
        echo "$name: own.bin sent a command other than IDENTIFY, READ DMA EXT or an NCQ read: FAIL"
        fail=1
    fi
    if echo "$fw$ours" | grep -qE "ide_sector_write|execute_ncq_command_write|execute_ncq_command_unsup|cmd 0x(3[0-9a-f]|c[ab5]|e8|06|92|f4)$"; then
        echo "$name: a write command reached the drive: FAIL"
        fail=1
    fi
    grep -E "^check_exception|Triple fault|CPU Reset" "$OUT/$name.qemu.log" | head -5 || true
}
expect() {   # name, pattern that must be in the serial
    if grep -qE "$2" "$OUT/$1.serial"; then echo "ok    $1: $2"; else echo "FAIL  $1: no '$2'"; fail=1; fi
}
run ncq512 512 --disk-draft "$OUT/draft.txt"
expect ncq512 "disk stand-in: PASS"
expect ncq512 "^PASS.?$"
expect ncq512 "the program's rows that Linux had read too: [0-9]+, every one the same"
expect ncq512 "check: ([0-9]+) rows Linux read before the switch, read again from the disk: \\1 the same, 0 differ, 0 read errors"
expect ncq512 "READ FPDMA QUEUED \(NCQ\), up to 32 in flight"
expect ncq512 "tokens: 24 \(rows asked for together for 24; draft tokens asked ahead 24, the program fed 23 of them\)"
run dma4096 4096 --disk-draft "$OUT/draft.txt" --disk-flags 3
expect dma4096 "disk stand-in: PASS"
expect dma4096 "READ DMA EXT, queued in the command list"
expect dma4096 "HBA reset done"
expect dma4096 "check: ([0-9]+) rows Linux read before the switch, read again from the disk: \\1 the same, 0 differ"
run guard 512 --disk-draft "$OUT/draft.txt" --disk-flags 4
expect guard "the guard refused it; nothing was sent to the disk"
expect guard "disk stand-in: PASS"
cp /models/table.gguf /models/table_good.gguf
cp /models/table_bad.gguf /models/table.gguf
run badrow 512 --disk-draft "$OUT/draft.txt"
cp /models/table_good.gguf /models/table.gguf
expect badrow "the same, 1 differ"
expect badrow "rows unlike Linux's: [1-9]"
expect badrow "^FAIL.?$"
run nodraft 512
expect nodraft "disk stand-in: PASS"
expect nodraft "draft tokens asked ahead 0"
sed 's/^disk_serial .*/disk_serial ANOTHER-DISK/' "$OUT/map512.txt" > "$OUT/map512w.txt"
run wrongdisk 512w --disk-draft "$OUT/draft.txt"
expect wrongdisk "serial NOT the map's: another disk, nothing is read"
expect wrongdisk "not up: the table could not be read from it; reads served from the rows Linux read: [1-9]"
expect wrongdisk "^FAIL.?$"
if grep -E "^ +[0-9]+ (execute_ncq_command_read|cmd 0x25)$" "$OUT/wrongdisk.trace" > /dev/null 2>&1; then
    echo "FAIL  wrongdisk: own.bin read from a disk that is not the map's"; fail=1
else
    echo "ok    wrongdisk: own.bin sent no read to a disk that is not the map's"
fi
# hosted (as under Linux on a rig): the same program and disk code, the raw sectors read by the loader from the image
echo "== hosted: own_load --hosted, the raw sectors from disk512.img (no AHCI)"
"$OUT/own_load" --hosted "$OUT/own.bin" --reply "$OUT/qemu_disk_reply" --state "$OUT/fake_state.bin" \
    --file "$OUT/shard1.gguf" --file "$OUT/plan.bin" --rows "$OUT/rows.txt" --disk "$OUT/map512.txt" \
    --disk-key-file "$DISK/key512.txt" --disk-draft "$OUT/draft.txt" --disk-dev "$DISK/disk512.img" -- "$OUT/plan.bin" \
    > "$OUT/hosted.serial" 2>&1 || true
grep -E "disk|check:|groups|stand-in: [0-9]|random rows|tokens: |program's reads|^PASS|^FAIL|exited" "$OUT/hosted.serial" | grep -v "^  disk stand-in" || true
expect hosted "disk stand-in: PASS"
expect hosted "hosted: the raw sectors read by the loader"
expect hosted "check: ([0-9]+) rows Linux read before the switch, read again from the disk: \\1 the same, 0 differ"
for S in 512 4096; do
    if [ "$(sha256sum "$DISK/disk$S.img" | cut -d' ' -f1)" = "$(cat "$OUT/before$S.sha256")" ]; then
        echo "ok    disk$S.img unchanged"
    else
        echo "FAIL  disk$S.img changed"; fail=1
    fi
done
[ "$fail" = 0 ] && echo "qemu_disk_test: PASS" || echo "qemu_disk_test: FAIL"
exit "$fail"
