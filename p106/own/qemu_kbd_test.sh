#!/usr/bin/env bash
# p106/own/qemu_kbd_test.sh <out dir> [run ...]: own.bin's keyboard in QEMU (QUEUES LA93; p106/docs/own_keyboard.md), in
# the QEMU image (p106/docker/Dockerfile.qemu), from the fork's top folder. Builds own.bin, own_load and the bench
# (build.sh) and qemu_kbd_echo (reads lines from its stdin and prints them back); the loader (--qemu 1024 --save-segs)
# lays the segments out as for a kexec and qemu_entry enters own.bin as kexec_load leaves the CPU, on QEMU's standard
# VGA at 1920x1080x32 with an xHCI controller (qemu-xhci) and a USB keyboard (usb-kbd). The program's first read of
# stdin takes the controller over and finds the keyboard; once the serial line says "keyboard: ready" the keys go in
# through QEMU's monitor (sendkey), 0.25 s apart:
#   line 1  "Hello, World!" after the program's own prompt "you> " (Shift, punctuation)
#   line 2  "lin2 test", Left x5, Backspace, "e 2", End, "!": "line 2 test!" after the editor's prompt "> " (a
#           screenshot with the cursor inside the line before End)
#   line 3  Up, Enter: line 2 again from the history
#   line 4  Caps Lock, "x", Caps Lock, "y", "z" held 1.5 s: "Xy" and z repeated
#   then Ctrl-D on an empty line: the end of input; the program prints how many lines it read and exits 0: the end
#   screen says PASS
# Runs (default all): direct (the keyboard on a USB 2 port, high speed), hub (a full speed hub, the keyboard on its
# port 1), stick (a USB stick on QEMU's port 1, which it takes as a SuperSpeed device on a USB 3 port, as the rig's
# sticks are: never touched; a hub on port 2 with a second stick on its port 1, full speed on USB 2: looked at and left
# unconfigured, and the keyboard on its port 2; QEMU's trace from own.bin's controller reset shows no slot for the
# first stick, no configuration for the second and no mass-storage request to either), high (own.bin built with
# XH_TEST_BAR: the controller's registers moved to 5 GiB before use, inside QEMU's 64-bit PCI window, so they are
# mapped as on rig 2, whose firmware puts them above 4 GiB).
# Each run: screenshots (PNG), the serial output, QEMU's log (exceptions, resets, the USB trace), and the checks.
set -eu
OUT=${1:?out dir}
shift
RUNS=${*:-direct hub stick high}
mkdir -p "$OUT"
p106/own/build.sh "$OUT" > "$OUT/build.txt" 2>&1 || { cat "$OUT/build.txt"; exit 1; }
cat "$OUT/build.txt"
nasm -f elf64 -Werror -o "$OUT/echo.o" p106/own/qemu_kbd_echo.asm
ld -static -nostdlib -o "$OUT/qemu_kbd_echo" "$OUT/echo.o"
md5sum "$OUT/qemu_kbd_echo"
# its holder's state: a header only (the loader checks the program's hash against it)
python3 - "$OUT" <<'EOF'
import struct, sys
out = sys.argv[1]
prog = open(f"{out}/qemu_kbd_echo", "rb").read()
h = 0xcbf29ce484222325
for b in prog:
    h = ((h ^ b) * 0x100000001b3) & ((1 << 64) - 1)
hdr = b"LA79HOLD" + struct.pack("<QQQQQQQQQQQQQQ", 1, h, 0x401000, 0x402000, 4096, 4096, 4096, 0, 4096, 0, 4096, 0, 0, 1)
open(f"{out}/echo_state.bin", "wb").write(hdr + bytes(4096 - len(hdr)))
EOF
"$OUT/own_load" --qemu 1024 --save-segs "$OUT/echo.segs" "$OUT/own.bin" --reply "$OUT/qemu_kbd_echo" \
    --state "$OUT/echo_state.bin" -- 0
dd if=/dev/zero of="$OUT/stick.img" bs=1M count=8 status=none
dd if=/dev/zero of="$OUT/stick2.img" bs=1M count=8 status=none
topng() {
    python3 - "$1" "$2" <<'EOF'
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
}
feed() {                                        # serial file, screenshot prefix: the monitor's commands
    local ser=$1 pre=$2 i
    for i in $(seq 1 600); do grep -q "keyboard: ready" "$ser" 2>/dev/null && break; sleep 0.2; done
    sleep 1
    keys() { local k; for k in "$@"; do echo "sendkey $k"; sleep 0.25; done; }
    keys shift-h e l l o comma spc shift-w o r l d shift-1 ret
    sleep 1
    keys l i n 2 spc t e s t left left left left left backspace e spc 2
    sleep 1
    echo "screendump $pre.edit.ppm"
    sleep 2
    keys end shift-1 ret
    sleep 1
    keys up ret
    sleep 1
    keys caps_lock x caps_lock y
    echo "sendkey z 1500"
    sleep 2.5
    keys ret
    sleep 1
    echo "screendump $pre.typed.ppm"
    sleep 2
    keys ctrl-d
    for i in $(seq 1 300); do grep -qE "^(PASS|FAIL|FAULT)" "$ser" 2>/dev/null && break; sleep 0.2; done
    sleep 2
    echo "screendump $pre.end.ppm"
    sleep 2
    echo quit
}
run() {                                         # name, QEMU's USB devices
    local name=$1
    shift
    rm -f "$OUT/$name".*.ppm "$OUT/$name.serial" "$OUT/$name.qemu.log"
    : > "$OUT/$name.serial"
    feed "$OUT/$name.serial" "$OUT/$name" |
        timeout 300 qemu-system-x86_64 -machine pc -cpu max -m 1024 -vga std -display none -no-reboot -no-shutdown \
            -kernel "$OUT/qemu_entry.bin" -initrd "${SEGS:-$OUT/echo.segs}" "$@" \
            -trace "usb_xhci_reset" -trace "usb_xhci_slot_*" -trace "usb_set_addr" -trace "usb_set_config" \
            -trace "usb_msd_*" -trace "usb_hub_set_port_feature" \
            -serial "file:$OUT/$name.serial" -monitor stdio -d int,cpu_reset -D "$OUT/$name.qemu.log" \
            > "$OUT/$name.monitor" 2>&1 || true
    local s
    for s in edit typed end; do
        [ -f "$OUT/$name.$s.ppm" ] && topng "$OUT/$name.$s.ppm" "$OUT/$name.$s.png" && rm -f "$OUT/$name.$s.ppm"
    done
    echo "== $name: serial"
    tr -d '\r' < "$OUT/$name.serial"
    echo "== $name: exceptions and resets QEMU saw (after its own two resets)"
    grep -E "^check_exception|^ *[0-9]+: v=|Triple fault|CPU Reset" "$OUT/$name.qemu.log" | head -20 || true
    # QEMU's USB trace from own.bin's controller reset on (the last usb_xhci_reset: SeaBIOS drives the controller,
    # and talks to the keyboard and the stick, before qemu_entry runs)
    local last
    last=$(grep -n "usb_xhci_reset" "$OUT/$name.qemu.log" | tail -1 | cut -d: -f1)
    sed -n "${last:-1},\$p" "$OUT/$name.qemu.log" | grep -E "^usb_" > "$OUT/$name.usb.txt" || true
    echo "== $name: QEMU's USB trace from own.bin's controller reset (line ${last:-?} of its log; SeaBIOS's before it)"
    grep -vE "usb_msd_(cmd|data|send|packet)" "$OUT/$name.usb.txt" | head -40
    echo "== $name: checks"
    local ser fail=0
    ser=$(tr -d '\r' < "$OUT/$name.serial")
    chk() { if printf '%s\n' "$ser" | grep -qE "$2"; then echo "  ok   $1"; else echo "  FAIL $1"; fail=1; fi; }
    chk "the keyboard found and set up" "keyboard: ready"
    chk "line 1 (the program's prompt, Shift, punctuation)" "^echo: Hello, World! \(13 bytes, 2 reads\)$"
    chk "line 2 (Left, Backspace, insert, End)" "^echo: line 2 test! \(12 bytes, 2 reads\)$"
    [ "$(printf '%s\n' "$ser" | grep -c '^echo: line 2 test! (12 bytes, 2 reads)$')" = 2 ] && echo "  ok   line 2 twice" || { echo "  FAIL line 2 twice"; fail=1; }
    chk "line 4 (Caps Lock, a held key repeating)" "^echo: Xyzzzzz+ \("
    chk "Ctrl-D: the end of input" "^echo test: the end of input$"
    chk "four lines read" "^echo test: 4 lines read from stdin$"
    chk "the end screen" "^keyboard \(LA93\): .* 4 lines typed"
    chk "PASS" "^PASS$"
    if [ "$name" = stick ]; then
        chk "the USB 2 stick (on the hub) looked at and left unconfigured" "port [0-9]+\.1: 46f4:0001 .*no boot keyboard, left unconfigured"
        if grep -qE "^usb_xhci_slot_address .*port 1$" "$OUT/$name.usb.txt"; then
            echo "  FAIL the SuperSpeed stick (QEMU port 1, a USB 3 port) got a slot"; fail=1
        else
            echo "  ok   the SuperSpeed stick on a USB 3 port never touched (no slot for QEMU port 1)"
        fi
        # usb_msd_reset is QEMU's device reset (a USB bus reset: the hub port reset that addressing needs, and QEMU's
        # own reset inside Address Device); every other usb_msd_ event is a mass-storage request (Get Max LUN, a
        # command block, data, status)
        if grep -E "^usb_msd_" "$OUT/$name.usb.txt" | grep -qv "^usb_msd_reset"; then
            echo "  FAIL a mass-storage request reached a stick after own.bin's reset"; fail=1
        else
            echo "  ok   no mass-storage request reached either stick after own.bin's reset ($(grep -c '^usb_msd_reset' "$OUT/$name.usb.txt") bus resets of the USB 2 stick's port: QEMU's usb_msd trace)"
        fi
        if awk '/^usb_xhci_slot_address .*port 2\.1$/ { s = $3; sub(",", "", s); on = 1; next }
                on && /^usb_xhci_slot_configure/ && $3 == s { bad = 1 }
                on && /^usb_xhci_slot_disable/ && $3 == s { done = 1; on = 0 }
                END { exit !(done && !bad) }' "$OUT/$name.usb.txt"; then
            echo "  ok   the USB 2 stick's slot (QEMU port 2.1) addressed, never configured, then disabled"
        else
            echo "  FAIL the stick's slot: see $name.usb.txt"; fail=1
        fi
    fi
    if [ "$name" = high ]; then
        chk "the registers moved above 4 GiB and mapped there" "registers moved from 00febb0000, registers at 0140000000"
    fi
    z=$(printf '%s\n' "$ser" | sed -n 's/^echo: Xy\(z*\) (.*/\1/p' | head -1)
    echo "  (z held 1.5 s gave ${#z} z's: 1 press and its repeats)"
    echo "== $name: $([ $fail = 0 ] && echo PASS || echo FAIL)"
    return $fail
}
rc=0
for r in $RUNS; do
    case $r in
    direct) run direct -device qemu-xhci,id=xhci -device usb-kbd,bus=xhci.0,port=1 || rc=1 ;;
    hub)    run hub -device qemu-xhci,id=xhci -device usb-hub,bus=xhci.0,port=1 -device usb-kbd,bus=xhci.0,port=1.1 || rc=1 ;;
    stick)  run stick -device qemu-xhci,id=xhci -drive if=none,id=stick,format=raw,file="$OUT/stick.img" \
                -drive if=none,id=stick2,format=raw,file="$OUT/stick2.img" \
                -device usb-storage,bus=xhci.0,port=1,drive=stick -device usb-hub,bus=xhci.0,port=2 \
                -device usb-storage,bus=xhci.0,port=2.1,drive=stick2 -device usb-kbd,bus=xhci.0,port=2.2 || rc=1 ;;
    high)   nasm -f bin -DXH_TEST_BAR=0x140000000 -I p106/own/ -I 02-baremetal-os/ -o "$OUT/own_high.bin" p106/own/own.asm
            "$OUT/own_load" --qemu 1024 --save-segs "$OUT/echo_high.segs" "$OUT/own_high.bin" --reply "$OUT/qemu_kbd_echo" \
                --state "$OUT/echo_state.bin" -- 0 > "$OUT/high.load.txt"
            SEGS="$OUT/echo_high.segs" run high -device qemu-xhci,id=xhci -device usb-kbd,bus=xhci.0,port=1 || rc=1 ;;
    *) echo "unknown run $r"; rc=1 ;;
    esac
done
exit $rc
