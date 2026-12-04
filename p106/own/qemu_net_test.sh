#!/usr/bin/env bash
# p106/own/qemu_net_test.sh <out dir> [run ...]: own.bin's network in QEMU (QUEUES LA103; p106/docs/own_network.md), in
# the QEMU image (p106/docker/Dockerfile.qemu) started with --cap-add NET_ADMIN --device /dev/net/tun (the tap runs),
# from the fork's top folder. QEMU has no model of the rigs' RTL8168, so these runs drive upstream's e1000 driver under
# the same seam: everything but the chip driver (the stack's glue, the DHCP decision, the DHCP server, ping, the TCP
# console, the layer's stdin and stdout). The loader (--qemu 1024 --save-segs) lays the segments out as for a kexec and
# qemu_entry enters own.bin as kexec_load leaves the CPU, with an e1000 (QEMU's 82540EM) on:
#   slirp   QEMU's user network: its DHCP server (10.0.2.2) leases 10.0.2.15, own.bin pings that gateway; the peer
#           (p106/own/net_peer.py client) reaches the console through a host forward of port 8080
#   router  a tap with net_peer.py router: a DHCP server and a computer on that network (ping, the console); own.bin
#           must take the lease and never serve
#   laptop  a tap with net_peer.py laptop: no DHCP server; own.bin serves 10.106.6.2 after its wait, NAKs another
#           network's address, ACKs a renewal, answers ping and the console, and stops serving when a second server's
#           OFFER shows up
#   layer   the echo program of the keyboard bench (qemu_kbd_echo) run by the layer as the reply test is, its stdin and
#           stdout the network console (own_load --reply ... --net), through QEMU's user network
#   chat    (LA100; VOCAB=<a GGUF with Flash-Next's vocabulary>) the chat program's own text code with no card
#           (conv_desk --dry: gp10x_chat_text.asm, gp10x_chat_conv.asm) through the layer: the vocabulary's header handed
#           over as rows (the layer copies it into fresh memory at the program's mapping, as the first shard's after the
#           switch), lines read as the chat reads them (ppoll, read) from the network console; p106/own/chat_client.py
#           sends LA97's messages and compares everything the program wrote with its output under Linux
#   chatint (LA100, with VOCAB) the chat's other terminal calls through the layer and the network console
#           (qemu_chat_int: rt_sigaction, rt_sigprocmask, TCGETS, getrandom, dup, dup2; rt_sigpending and rt_sigtimedwait
#           between the words of a slow reply): a reply cut by closing the connection and one by a line of Ctrl-C
# Each run: the serial output, the peer's checks, a pcap of the tap (router, laptop), a screenshot of the end screen.
set -eu
OUT=${1:?out dir}
shift
RUNS=${*:-slirp router laptop layer}
VOCAB=${VOCAB:-}
mkdir -p "$OUT"
p106/own/build.sh "$OUT" > "$OUT/build.txt" 2>&1 || { cat "$OUT/build.txt"; exit 1; }
cat "$OUT/build.txt"
nasm -f elf64 -Werror -o "$OUT/echo.o" p106/own/qemu_kbd_echo.asm
ld -static -nostdlib -o "$OUT/qemu_kbd_echo" "$OUT/echo.o"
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
L="$OUT/own_load --qemu 1024 --save-segs"
$L "$OUT/seg_slirp.segs" "$OUT/own.bin" --net > "$OUT/load_slirp.txt"
$L "$OUT/seg_tap.segs" "$OUT/own.bin" --net --net-expect-peer > "$OUT/load_tap.txt"
$L "$OUT/seg_layer.segs" "$OUT/own.bin" --reply "$OUT/qemu_kbd_echo" --state "$OUT/echo_state.bin" --net -- 0 > "$OUT/load_layer.txt"
cat "$OUT/load_tap.txt"
if [ -n "$VOCAB" ]; then                        # LA100: the chat's text code through the layer
    PREP_ONLY=1 p106/own/chat_desk_test.sh "$OUT/desk" "$VOCAB"
    D=$OUT/desk
    $L "$OUT/seg_chat.segs" "$OUT/own.bin" --reply "$D/conv_desk" --state "$D/desk_state.bin" --rows "$D/rows.txt" \
        --file "$D/replies.bin" --net -- "$VOCAB" --dry "$D/replies.bin" > "$OUT/load_chat.txt"
    $L "$OUT/seg_chatint.segs" "$OUT/own.bin" --reply "$D/qemu_chat_int" --state "$D/int_state.bin" --net -- 10 \
        > "$OUT/load_chatint.txt"
fi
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
monitor() {                                     # serial file, screenshot: the end screen, then quit
    local ser=$1 shot=$2 i
    for i in $(seq 1 900); do grep -qE "^(PASS|FAIL|FAULT)" "$ser" 2>/dev/null && break; sleep 0.2; done
    sleep 2
    echo "screendump $shot"
    sleep 2
    echo quit
}
run() {                                         # name, segments, peer mode, peer args, QEMU's network
    local name=$1 segs=$2 mode=$3 parg=$4
    shift 4
    rm -f "$OUT/$name".* "$OUT/$mode.ready"
    : > "$OUT/$name.serial"
    if [ "$mode" = chat ]; then                 # LA100: chat_client.py against the program's output under Linux
        python3 -u p106/own/chat_client.py 127.0.0.1 $parg "$OUT/desk/script.txt" "$OUT/$name.transcript" --wait 120 \
            --batch "$OUT/desk/expected.txt" > "$OUT/$name.peer" 2>&1 &
    elif [ "$mode" = chatint ]; then
        python3 -u p106/own/chat_client.py 127.0.0.1 $parg "$OUT/desk/int_script.txt" "$OUT/$name.transcript" \
            --wait 120 > "$OUT/$name.peer" 2>&1 &
    else
        python3 -u p106/own/net_peer.py "$mode" "$OUT" $parg > "$OUT/$name.peer" 2>&1 &
    fi
    local peer=$!
    if [ "$mode" = router ] || [ "$mode" = laptop ]; then
        for i in $(seq 1 100); do [ -f "$OUT/$mode.ready" ] && break; sleep 0.1; done
    fi
    monitor "$OUT/$name.serial" "$OUT/$name.end.ppm" |
        timeout 200 qemu-system-x86_64 -machine pc -cpu max -m 1024 -vga std -display none -no-reboot -no-shutdown \
            -kernel "$OUT/qemu_entry.bin" -initrd "$segs" "$@" \
            -serial "file:$OUT/$name.serial" -monitor stdio -d int,cpu_reset -D "$OUT/$name.qemu.log" \
            > "$OUT/$name.monitor" 2>&1 || true
    wait "$peer" || true
    [ -f "$OUT/$name.end.ppm" ] && topng "$OUT/$name.end.ppm" "$OUT/$name.end.png" && rm -f "$OUT/$name.end.ppm"
    echo "== $name: serial"
    tr -d '\r' < "$OUT/$name.serial"
    echo "== $name: the peer"
    cat "$OUT/$name.peer"
    echo "== $name: exceptions and resets QEMU saw (after its own two resets)"
    grep -E "^check_exception|^ *[0-9]+: v=|Triple fault|CPU Reset" "$OUT/$name.qemu.log" | head -20 || true
    local v p
    v=$(tr -d '\r' < "$OUT/$name.serial" | grep -E "^(PASS|FAIL|FAULT)" | tail -n 1 || true)
    p=$(grep -E "^\[.*\] (peer|client): " "$OUT/$name.peer" | sed -E 's/.*(peer|client): //' | cut -d' ' -f1 || true)
    echo "== $name: own.bin ${v:-no verdict}, the peer ${p:-no verdict}"
    if [ "$name" = chatint ] && [ "$p" = PASS ]; then  # the calls at the start (before any connection: on the screen)
        tr -d '\r' < "$OUT/$name.serial" | grep -aqF "rt_sigaction 0, rt_sigprocmask 0, TCGETS -25, getrandom 8 (two draws differ: 1), dup 3, dup2 1, close 0" || p=FAIL
        echo "== chatint: the calls at the start: $p"
    fi
    echo "$name own.bin=${v:-none} peer=${p:-none}" >> "$OUT/summary.txt"
}
: > "$OUT/summary.txt"
TAPNET="-netdev tap,id=n0,ifname=tap0,script=no,downscript=no -device e1000,netdev=n0,mac=52:54:00:4c:41:03"
USERNET="-netdev user,id=n0,hostfwd=tcp:127.0.0.1:18080-:8080 -device e1000,netdev=n0,mac=52:54:00:4c:41:03"
for r in $RUNS; do
    case $r in
        slirp)  run slirp "$OUT/seg_slirp.segs" client 18080 $USERNET ;;
        router) run router "$OUT/seg_tap.segs" router "" $TAPNET ;;
        laptop) run laptop "$OUT/seg_tap.segs" laptop "" $TAPNET ;;
        layer)  run layer "$OUT/seg_layer.segs" layer 18080 $USERNET ;;
        chat)   run chat "$OUT/seg_chat.segs" chat 18080 $USERNET ;;
        chatint) run chatint "$OUT/seg_chatint.segs" chatint 18080 $USERNET ;;
        *) echo "unknown run $r"; exit 2 ;;
    esac
done
echo "== summary"
cat "$OUT/summary.txt"
! grep -vE "own.bin=PASS peer=PASS$" "$OUT/summary.txt"
