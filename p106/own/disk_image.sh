#!/usr/bin/env bash
# p106/own/disk_image.sh <out dir> <crypt sector: 512 or 4096>: the test disk for own.bin's table reads (QUEUES LA91,
# p106/docs/own_disk.md), built the way the rig's SSD is: a GPT disk whose third partition is LUKS2 (aes-xts-plain64,
# a 512-bit key), holding an LVM volume group whose logical volume carries an ext4 filesystem with the table file on
# it. Run in the disk image (p106/docker/Dockerfile.disk) as a privileged container with the host's /dev, from the
# fork's top folder:
#   docker run --rm --privileged -v /dev:/dev -v <src>:/src -v <out>:/out -w /src llmasm-p106-disk \
#       p106/own/disk_image.sh /out 512
# The host's kernel makes the loop and device-mapper devices: every one is named la91t<sector>... and removed at the
# end (also on failure); LVM sees only that one crypt device (a filter on every command), the volume group never
# activates by itself, and nothing else on the host is touched.
#
# The table file (table.bin): a header of HDR bytes, then rows of 90 bytes; row r = r as 8 bytes (little-endian), then
# 82 bytes (k + i) & 0xff for i = 0..81, k = (37 r + (r >> 8)) & 0xff. It is written in pieces between filler files
# (removed after), and the logical volume is extended past another volume, so the file's extents are scattered and
# cross an LVM segment boundary.
# Writes to <out>: disk<S>.img (the raw disk QEMU reads), pass<S> (the test passphrase), key<S>.txt (the test volume
# key as `cryptsetup luksDump --dump-volume-key` prints it: the step the rig would use, with its owner's OK), map<S>.txt
# (table_map.py's map, made on the mounted filesystem), xts<S>.bin (sectors read raw from the disk image and the same
# sectors read through Linux's dm-crypt: the XTS check's reference), table<S>.sha256, info<S>.txt.
set -eu
OUT=${1:?out dir}
S=${2:?crypt sector size}
case "$S" in 512|4096) ;; *) echo "sector size 512 or 4096" >&2; exit 2 ;; esac
T=la91t$S
IMG=$OUT/disk$S.img
VG=${T}vg
CRYPT=${T}_crypt
MNT=/tmp/$T.mnt
HDR=${HDR:-4194301}
ROWS=${ROWS:-3495253}
P3START=$(( S == 512 ? 10243 : 10251 ))         # an odd first sector: no 4 KiB alignment on the disk
LVMC="devices { filter=[\"a|^/dev/mapper/$CRYPT\$|\",\"r|.*|\"] global_filter=[\"a|^/dev/mapper/$CRYPT\$|\",\"r|.*|\"] \
obtain_device_list_from_udev=0 use_devicesfile=0 } activation { udev_sync=0 udev_rules=0 monitoring=0 } \
global { event_activation=0 }"
export DM_DISABLE_UDEV=1
LOOP=""
cleanup() {
    set +e
    mountpoint -q "$MNT" && umount "$MNT"
    [ -e "/dev/mapper/$VG-table_lv" ] && lvm vgchange --config "$LVMC" -an "$VG" > /dev/null
    for d in "$VG-table_lv" "$VG-pad1" "$VG-pad2"; do [ -e "/dev/mapper/$d" ] && dmsetup remove "$d"; done
    [ -e "/dev/mapper/$CRYPT" ] && cryptsetup close "$CRYPT"
    [ -n "$LOOP" ] && losetup -d "$LOOP"
    rmdir "$MNT" 2> /dev/null
}
trap cleanup EXIT
for d in "$CRYPT" "$VG-table_lv"; do
    if [ -e "/dev/mapper/$d" ]; then echo "/dev/mapper/$d exists already: stopped" >&2; trap - EXIT; exit 1; fi
done
mkdir -p "$OUT" "$MNT"
rm -f "$IMG"
truncate -s 640M "$IMG"
sfdisk -q "$IMG" <<EOF
label: gpt
start=2048, size=4096, type=uefi
start=6144, size=4096, type=linux
start=$P3START, size=$(( (1310686 - P3START + 1) / 8 * 8 )), type=linux
EOF
LOOP=$(losetup -f --show -P "$IMG")
P3=${LOOP}p3
for i in $(seq 50); do [ -b "$P3" ] && break; sleep 0.1; done
[ -b "$P3" ] || { echo "no $P3" >&2; exit 1; }
head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$OUT/pass$S"
cryptsetup luksFormat --batch-mode --type luks2 --cipher aes-xts-plain64 --key-size 512 --sector-size "$S" \
    --pbkdf pbkdf2 --pbkdf-force-iterations 1000 --key-file "$OUT/pass$S" "$P3"
KR=""
[ "$S" = 4096 ] && KR=--disable-keyring               # the 512 disk keeps its key in the kernel's keyring, as the rig
cryptsetup open $KR --key-file "$OUT/pass$S" "$P3" "$CRYPT"
lvm pvcreate --config "$LVMC" -q "/dev/mapper/$CRYPT" > /dev/null
lvm vgcreate --config "$LVMC" -q --setautoactivation n "$VG" "/dev/mapper/$CRYPT" > /dev/null
lvm lvcreate --config "$LVMC" -q -Zn -L 8M -n pad1 "$VG" > /dev/null
lvm lvcreate --config "$LVMC" -q -Zn -L 140M -n table_lv "$VG" > /dev/null
lvm lvcreate --config "$LVMC" -q -Zn -L 12M -n pad2 "$VG" > /dev/null
lvm lvextend --config "$LVMC" -q -L +320M "$VG/table_lv" > /dev/null
lvm lvs --config "$LVMC" --segments -o lv_name,seg_start_pe,seg_size_pe,seg_pe_ranges "$VG" > "$OUT/info$S.txt"
mkfs.ext4 -q -b 4096 -O ^flex_bg -E lazy_itable_init=0,lazy_journal_init=0 -L la91table "/dev/mapper/$VG-table_lv"
mount "/dev/mapper/$VG-table_lv" "$MNT"
python3 -I - "$MNT" "$HDR" "$ROWS" <<'EOF'
import hashlib, os, struct, sys
mnt, hdr, rows = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pat = bytes(range(256)) * 2
h = hashlib.sha256()
def emit(f, b):
    f.write(b); h.update(b)
with open(f"{mnt}/table.bin", "wb") as f:
    emit(f, bytes((i * 7) & 0xff for i in range(hdr)))
    r, piece, fill = 0, 0, 0
    while r < rows:
        n = min(rows - r, 40000 + (piece % 5) * 9000)
        emit(f, b"".join(struct.pack("<Q", q) + pat[((37 * q + (q >> 8)) & 0xff):][:82] for q in range(r, r + n)))
        r += n
        piece += 1
        f.flush(); os.fsync(f.fileno())
        with open(f"{mnt}/fill{fill}", "wb") as g:          # a filler between the pieces, removed below
            g.write(b"\xee" * ((1 + piece % 3) << 18)); g.flush(); os.fsync(g.fileno())
        fill += 1
for i in range(fill):
    if i % 4 != 3:
        os.unlink(f"{mnt}/fill{i}")
print(f"table.bin: {hdr} header bytes, {rows} rows of 90 bytes, {os.path.getsize(f'{mnt}/table.bin')} bytes, "
      f"sha256 {h.hexdigest()}")
open(f"{mnt}/../table.sha256", "w").write(h.hexdigest() + "\n")
EOF
mv "/tmp/table.sha256" "$OUT/table$S.sha256"
sync
python3 -I p106/tools/table_map.py --test-disk "bdf=0000:00:04.0,port=1,model=LA91 TEST DISK,serial=LA91T$S" \
    "$MNT/table.bin=/models/table.gguf" > "$OUT/map$S.txt"
grep -c '^x ' "$OUT/map$S.txt" | sed 's/^/extents: /'
grep '^#' "$OUT/map$S.txt"
{ echo "== dmsetup table (keys masked by dmsetup)"; dmsetup table "$CRYPT" | sed -E 's/ [0-9a-f]{64,} / <hex key, masked> /'
  dmsetup table "$VG-table_lv"; echo "== the partition"; sfdisk -d "$IMG"; } >> "$OUT/info$S.txt"
# the test volume key, the way the rig's would be read (with the passphrase; never written there)
cryptsetup luksDump --batch-mode --dump-volume-key --key-file "$OUT/pass$S" "$P3" > "$OUT/key$S.txt"
umount "$MNT"
blockdev --flushbufs "/dev/mapper/$CRYPT"
# the XTS reference: sectors of the dm-crypt device (plaintext, read through dm-crypt with O_DIRECT) and the same
# sectors read from the image file (ciphertext): u64 count, u32 sector size, u32 0, u64 payload offset (bytes on the
# disk), then per sector: u64 dm-crypt sector number (512-byte units), ciphertext, plaintext
python3 -I - "$OUT/xts$S.bin" "$IMG" "/dev/mapper/$CRYPT" "$S" "$P3START" <<'EOF'
import mmap, os, random, struct, subprocess, sys
out, img, dev, ss, p3 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
tab = subprocess.run(["dmsetup", "table", os.path.basename(dev)], capture_output=True, text=True, check=True).stdout.split()
off, length = int(tab[7]), int(tab[1])
n = length * 512 // ss
r = random.Random(91 + ss)
picks = sorted(set([0, 1, 2, n // 2, n - 1] + [r.randrange(n) for _ in range(250)]))
fd = os.open(dev, os.O_RDONLY | os.O_DIRECT)
buf = mmap.mmap(-1, ss)
with open(img, "rb") as f, open(out, "wb") as o:
    o.write(struct.pack("<QIIQ", len(picks), ss, 0, (p3 + off) * 512))
    for k in picks:
        os.preadv(fd, [buf], k * ss)
        f.seek((p3 + off) * 512 + k * ss)
        c = f.read(ss)
        o.write(struct.pack("<Q", k * ss // 512) + c + bytes(buf))
os.close(fd)
print(f"xts reference: {len(picks)} sectors of {ss} bytes, payload at disk byte {(p3 + off) * 512}")
EOF
sha256sum "$IMG" | cut -d' ' -f1 > "$OUT/disk$S.sha256"
echo "disk$S.img: $(stat -c %s "$IMG") bytes, sha256 $(cat "$OUT/disk$S.sha256")"
