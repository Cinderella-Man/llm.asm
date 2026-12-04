#!/usr/bin/env bash
# p106/own/chat_desk_test.sh <out dir> <vocabulary GGUF>: the chat's own text code through own.bin's layer with no card
# (QUEUES LA100; p106/docs/own_program.md, "LA100: the chat"), in the build image (hosted: Linux's system call user
# dispatch; no QEMU needed), from the fork's top folder. The program is conv_desk --dry (p106/chat/conv_desk.asm: the
# chat program's text side and conversation, gp10x_chat_text.asm and gp10x_chat_conv.asm, with no card): it maps the
# vocabulary GGUF and reads it from the mapping (here: the file's range from offset 0 handed over as rows, which the
# layer copies into fresh memory at the mapping, as the first shard's header after the switch), reads its lines from
# stdin as the chat does (ppoll, then read: conv_getline) and prints each turn's prompt ids and cache decision. Its
# stdin and stdout are the hosted console on 127.0.0.1 (own_load --con-port); p106/own/chat_client.py sends LA97's
# three messages and /quit and compares everything the program wrote with the same program's output under Linux on the
# same lines. A second run cuts the connection while the program waits for a line (not an end of input: the next
# connection carries on). A third runs qemu_chat_int (the chat's other terminal calls: rt_sigaction, rt_sigprocmask,
# TCGETS, getrandom, dup, dup2, and rt_sigpending/rt_sigtimedwait between the words of a slow "reply"): one reply
# whole, one cut by closing the connection (nc's Ctrl-C), one by a line holding only Ctrl-C. PREP_ONLY=1: only the program, its state, the files and the output under Linux (for
# qemu_net_test.sh's chat run, the same through own.bin's network console in QEMU).
set -eu
OUT=${1:?out dir}
VOCAB=${2:?vocabulary gguf}
mkdir -p "$OUT"
p106/own/build.sh "$OUT" > "$OUT/build.txt" 2>&1 || { cat "$OUT/build.txt"; exit 1; }
inc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
nasm -f elf64 -Werror $inc -o "$OUT/t.o" 00-engine/kernels/sm61/gp10x_chat_text.asm
nasm -f elf64 -Werror $inc -o "$OUT/c.o" 00-engine/kernels/sm61/gp10x_chat_conv.asm
nasm -f elf64 -Werror $inc -o "$OUT/tok.o" shared/tokenizer.asm
nasm -f elf64 -Werror -o "$OUT/d.o" p106/chat/conv_desk.asm
ld -static -nostdlib -o "$OUT/conv_desk" "$OUT/d.o" "$OUT/t.o" "$OUT/c.o" "$OUT/tok.o"
nasm -f elf64 -Werror -o "$OUT/i.o" p106/own/qemu_chat_int.asm
ld -static -nostdlib -o "$OUT/qemu_chat_int" "$OUT/i.o"
python3 -I - "$OUT" "$VOCAB" <<'EOF'
import json, os, struct, sys
out, vocab = sys.argv[1], sys.argv[2]
for name, state in (("conv_desk", "desk_state.bin"), ("qemu_chat_int", "int_state.bin")):
    prog = open(f"{out}/{name}", "rb").read()
    h = 0xcbf29ce484222325
    for b in prog:
        h = ((h ^ b) * 0x100000001b3) & ((1 << 64) - 1)
    hdr = b"LA79HOLD" + struct.pack("<QQQQQQQQQQQQQQ", 1, h, 0x401000, 0x402000, 4096, 4096, 4096, 0, 4096, 0, 4096, 0, 0, 1)
    open(f"{out}/{state}", "wb").write(hdr + bytes(4096 - len(hdr)))
open(f"{out}/int_script.txt", "w").write(
    "send a whole reply\nexpect reply done: 10 words\n"
    "cut 0.9 cut by closing the connection\n"
    "ctrlc 0.9 cut by a line of Ctrl-C\nexpect ^C after\n"
    "send whole again\nquit 5 lines, 2 stopped by Ctrl-C\n")
ref = json.load(open("p106/docs/tables/chat_rig1_3turn.json"))
with open(f"{out}/replies.bin", "wb") as f:
    for t in ref["turns"] + ref["turns"][:1]:    # (the first message again after /reset: its reply again)
        f.write(struct.pack("<I", len(t["reply_tokens"])) + struct.pack(f"<{len(t['reply_tokens'])}I", *t["reply_tokens"]))
msgs = [t["message"] for t in ref["turns"]] + ["", "/reset", ref["turns"][0]["message"], "/quit"]
open(f"{out}/msgs.txt", "w").write("".join(m + "\n" for m in msgs))
open(f"{out}/script.txt", "w").write("".join(f"send {m}\n" for m in msgs))
open(f"{out}/rows.txt", "w").write(f"{vocab} 0 {os.path.getsize(vocab)}  # the vocabulary GGUF whole: its header\n")
EOF
"$OUT/conv_desk" "$VOCAB" --dry "$OUT/replies.bin" < "$OUT/msgs.txt" > "$OUT/expected.txt"
echo "under Linux: $(wc -l < "$OUT/expected.txt") lines, $(wc -c < "$OUT/expected.txt") bytes"
[ "${PREP_ONLY:-0}" = 1 ] && exit 0               # (qemu_net_test.sh's chat run: the files only)
PORT=${PORT:-18100}
fail=0
for run in whole cut; do
    "$OUT/own_load" "$OUT/own.bin" --hosted --no-cards --con-port $PORT --reply "$OUT/conv_desk" --state "$OUT/desk_state.bin" \
        --rows "$OUT/rows.txt" --file "$OUT/replies.bin" -- "$VOCAB" --dry "$OUT/replies.bin" > "$OUT/hosted_$run.txt" 2>&1 &
    pid=$!
    if [ $run = cut ]; then                     # a connection that goes away while the program waits: not the end
        python3 -I - $PORT <<'EOF'
import socket, sys, time
for _ in range(100):
    try:
        c = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5); break
    except OSError:
        time.sleep(0.1)
c.recv(4096); time.sleep(0.5); c.close(); time.sleep(0.5)
EOF
    fi
    python3 -I p106/own/chat_client.py 127.0.0.1 $PORT "$OUT/script.txt" "$OUT/transcript_$run.bin" --wait 60 \
        --batch "$OUT/expected.txt" > "$OUT/client_$run.txt" 2>&1 || fail=1
    wait $pid || true
    cat "$OUT/client_$run.txt"
    grep -aE "^layer:|^console|^the console|not served|exited with|^(PASS|FAIL)" "$OUT/hosted_$run.txt" | head -20
    grep -aqE "^PASS" "$OUT/hosted_$run.txt" || fail=1
done
"$OUT/own_load" "$OUT/own.bin" --hosted --no-cards --con-port $PORT --reply "$OUT/qemu_chat_int" --state "$OUT/int_state.bin" \
    -- 10 > "$OUT/hosted_int.txt" 2>&1 &
pid=$!
python3 -I p106/own/chat_client.py 127.0.0.1 $PORT "$OUT/int_script.txt" "$OUT/transcript_int.bin" --wait 60 \
    > "$OUT/client_int.txt" 2>&1 || fail=1
wait $pid || true
cat "$OUT/client_int.txt"
grep -aE "^layer:|^console|^the console|not served|exited with|^(PASS|FAIL)" "$OUT/hosted_int.txt" | head -20
grep -aqE "^PASS" "$OUT/hosted_int.txt" || fail=1
CALLS="rt_sigaction 0, rt_sigprocmask 0, TCGETS -25, getrandom 8 (two draws differ: 1), dup 3, dup2 1, close 0"
grep -aqF "$CALLS" "$OUT/hosted_int.txt" && echo "ok   the calls at the start: $CALLS" ||
    { echo "FAIL the calls at the start: $(grep -a "chat calls" "$OUT/hosted_int.txt" | head -1)"; fail=1; }
[ $fail = 0 ] && echo "chat_desk_test: PASS" || echo "chat_desk_test: FAIL"
exit $fail
