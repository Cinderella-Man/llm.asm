#!/usr/bin/env bash
# gp10x_chat's hold and resume at the desk (LA94): the program built for census r15 (rig/build_chat.sh), then no card:
#   - the state range: every .data/.bss symbol of the program between g_state_lo and g_state_hi (so the holder's state
#     file carries all of it), only gp10x_resume.asm's own after it;
#   - the resumed command line on a state file written as gp10x_hold_save writes one (resume_state.py: a holder that
#     set up no card, with stale paths, plan, start time and --hold's state file planted in its image), so the resume
#     makes no mapping and touches no card:
#       --inputs after the resume: every pass's inputs for r15's message and Miner Llama's reply ids must be the
#         census's byte for byte (as check_chat_inputs.sh), so the text side, the plan and the input code run on this
#         run's arguments over the holder's state;
#       the run after the resume: the plan of this run's message and options on stderr, nothing on stdout, no hold (the
#         planted --hold file not written), then the input code's step (8), which stops here because the shard folder
#         has no third shard; a message refused after the resume stops before it;
#   - the hold's command line: no message; it goes to the setup (step 1 fails here, no driver) and writes no state;
#     wrong argument counts give the usage;
#   - controls: a state of another build (its hash) and a file that is no state are refused at the resume's steps 2
#     and 1.
# In the build image, the inputs of check_chat_inputs.sh:
#   CUBINS=<Miner Llama's cubins and llmasm_router.sm_61.cubin> KTABLE=<kernel_named.tsv> CHAT_R15=<census r15, as
#   check_chat_inputs.sh takes it> p106/tests/chat/check_chat_resume.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
R="$CHAT_R15"
msg="Write a short Python function that adds two numbers. Thanks."
ok()  { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }
python3 -I p106/tools/launch_census/prompt_inputs.py "$R" "$R/head1.bin" "$R/head3.bin" "$R/rows.bin" "$tmp/pin" \
    "$tmp/prompt_inputs.inc" 42 --reply "$R/reply_ml.json" > "$tmp/pinputs.log" || { cat "$tmp/pinputs.log"; exit 1; }
python3 -I p106/tools/launch_census/chat_inputs.py "$tmp/prompt_inputs.inc" "$R" "$R/head1.bin" "$R/head3.bin" \
    "$R/rows.bin" "$tmp/chat_inputs.inc" 42 > /dev/null || exit 1
CUBINS="$CUBINS" KTABLE="$KTABLE" RUN="$R" PINC="$tmp/prompt_inputs.inc" CINC="$tmp/chat_inputs.inc" \
    LIST_ARGS="--tensors p106/docs/tables/flash_next_v5_tensors.tsv --cublas-router" \
    p106/rig/build_chat.sh "$tmp/bin" > "$tmp/build.log" 2>&1 || { tail -n 5 "$tmp/build.log"; exit 1; }
tail -n 1 "$tmp/build.log"
B="$tmp/bin/gp10x_chat"

# the state range
nasm -f elf64 -Werror -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I 00-engine/kernels/sm86/dense/ -I shared/ \
    -o "$tmp/resume.o" 00-engine/kernels/sm61/gp10x_resume.asm || exit 1
python3 -I - "$B" "$tmp/resume.o" <<'PY' || fail=1
import subprocess, sys
def syms(f):
    out = []
    for line in subprocess.run(["nm", f], capture_output=True, text=True, check=True).stdout.splitlines():
        p = line.split()
        if len(p) == 3 and p[1] in "bBdD" and not p[2].startswith("_"):
            out.append((int(p[0], 16), p[2]))
    return out
b = syms(sys.argv[1])
own = {n for _, n in syms(sys.argv[2])}
a = {n: v for v, n in b}
lo, hi = a["g_state_lo"], a["g_state_hi"]
before = [n for v, n in b if v < lo]
after = [n for v, n in b if v >= hi and n != "g_state_hi"]
inside = [n for v, n in b if lo <= v < hi]
need = ["hold_path", "argv1", "argv2", "argv3", "tseq", "chat_mode", "chat_seed", "chat_max", "chat_ids", "chat_n_ids",
        "chat_shard3", "chat_reply_ids", "vtable", "vstrings", "vsize", "g_gpus", "ps_cells", "ps_idxs", "mt", "t0"]
missing = [n for n in need if n not in inside]
foreign = [n for n in after if n not in own]
ok = not before and not missing and not foreign and "g_resumed" in after
print(f"{'ok  ' if ok else 'FAIL'}  the state range {lo:#x}..{hi:#x} ({hi - lo} bytes): {len(inside)} symbols of the "
      f"program in it (the text side's, the input code's, the driver layer's included), {len(after)} of gp10x_resume "
      f"after it, {len(before)} before it" + (f"; not in it: {missing}" if missing else "")
      + (f"; after it but not gp10x_resume's: {foreign[:8]}" if foreign else "") + (f"; before it: {before[:8]}" if before else ""))
sys.exit(0 if ok else 1)
PY

# the state files and the shard folders: all three fake shards, and the first alone (no third shard)
python3 -I p106/tests/chat/fake_shards.py "$R/head1.bin" "$R/head3.bin" "$R/rows.bin" "$R/prompt_tokens.json" \
    "$R/reply_ml.json" "$tmp/shards" || exit 1
S1="$tmp/shards/flashnext-00001-of-00003.gguf"
mkdir -p "$tmp/one"
ln -s "$S1" "$tmp/one/flashnext-00001-of-00003.gguf"
H="$tmp/held_again.bin"
python3 -I p106/tests/chat/resume_state.py "$B" "$tmp/state.bin" "$H" || exit 1
python3 -I p106/tests/chat/resume_state.py "$B" "$tmp/state_hash.bin" "$H" --hash-off > /dev/null || exit 1
python3 -I p106/tests/chat/resume_state.py "$B" "$tmp/state_magic.bin" "$H" --magic-off > /dev/null || exit 1
ids=$(python3 -I -c 'import json,sys; print(" ".join(str(t["id"] if isinstance(t, dict) else t) for t in json.load(open(sys.argv[1]))["tokens"]))' "$R/reply_ml.json")

# --inputs after the resume: every pass's inputs, byte for byte the census's
mkdir -p "$tmp/made"
# shellcheck disable=SC2086
timeout 300 "$B" --resume "$tmp/state.bin" "$S1" --inputs "$tmp/made" "$msg" --reply $ids > "$tmp/in.out" 2> "$tmp/in.err"
rc=$?
grep "^resume: " "$tmp/in.err" | head -n 2
if [ $rc = 0 ] && [ ! -s "$tmp/in.out" ] && grep -q "^resume: .*, 0 cards$" "$tmp/in.err"; then
    ok "--inputs after the resume: exit 0, the resume's report on stderr, nothing on stdout"
else
    bad "--inputs after the resume: exit $rc; $(tail -n 2 "$tmp/in.err" | tr '\n' ' ')"
fi
python3 -I - "$tmp/pin" "$tmp/made" <<'PY' || fail=1
import os, sys
want, got = sys.argv[1:3]
w = sorted(f for f in os.listdir(want) if f.startswith("pin_"))
g = sorted(f for f in os.listdir(got) if f.startswith("pin_"))
same = sum(open(os.path.join(want, f), "rb").read() == open(os.path.join(got, f), "rb").read() for f in w if f in g)
ok = w == g and same == len(w)
print(f"{'ok  ' if ok else 'FAIL'}  after the resume, the prompt: {same} of {len(w)} card-inputs byte for byte "
      f"prompt_inputs.py's (the census's){'' if w == g else f'; the port wrote {len(g)} files'}")
sys.exit(0 if ok else 1)
PY
python3 -I -c 'import json,sys; t=[x["id"] if isinstance(x, dict) else x for x in json.load(open(sys.argv[1]))["tokens"]]; print("\n".join(f"reply token {i + 1}: the port {x}, Miner Llama {x}, the same" for i, x in enumerate(t)))' \
    "$R/reply_ml.json" > "$tmp/out.txt"
if python3 -I p106/tools/launch_census/reply_check.py "$R" "$tmp/made" "$tmp/out.txt" > "$tmp/rc.txt"; then
    ok "after the resume, the reply: $(tail -n 1 "$tmp/rc.txt" | sed 's/.*card-passes/card-passes/')"
else
    bad "after the resume, the reply:"; tail -n 5 "$tmp/rc.txt"
fi

# the run after the resume: this run's plan, no hold, on to the input code (stopped by the missing third shard)
run() {     # run <name> <args...>: the program with a time limit; out, err, rc in $tmp/<name>.*
    local n=$1; shift
    timeout 60 "$B" "$@" > "$tmp/$n.out" 2> "$tmp/$n.err"; echo $? > "$tmp/$n.rc"
}
run r1 --resume "$tmp/state.bin" "$tmp/one/flashnext-00001-of-00003.gguf" "$msg" --max-tokens 24 --seed 42
if [ "$(cat "$tmp/r1.rc")" = 2 ] && [ ! -s "$tmp/r1.out" ] && [ ! -e "$H" ] \
    && grep -q "^gp10x_chat: prompt 64 tokens, 16 passes, the last of 4 tokens; seed 42; at most 24 reply tokens$" "$tmp/r1.err" \
    && grep -q "^gp10x_chat: resumed from the held state" "$tmp/r1.err" \
    && grep -q "^gp10x_chat: failed at step 8 " "$tmp/r1.err" && ! grep -q "^hold: " "$tmp/r1.err"; then
    ok "the run after the resume: r15's message planned (64 tokens, 16 passes, seed 42, at most 24), no hold, on to the input code"
else
    bad "the run after the resume: exit $(cat "$tmp/r1.rc"); $(tail -n 3 "$tmp/r1.err" | tr '\n' ' ')"
fi
run r2 --resume "$tmp/state.bin" "$tmp/one/flashnext-00001-of-00003.gguf" --seed 7 "$msg"
if [ "$(cat "$tmp/r2.rc")" = 2 ] && grep -q "^gp10x_chat: prompt 64 tokens, 16 passes, the last of 4 tokens; seed 7$" "$tmp/r2.err" \
    && grep -q "^gp10x_chat: failed at step 8 " "$tmp/r2.err" && [ ! -e "$H" ]; then
    ok "the run after the resume, options before the message: seed 7, no token limit"
else
    bad "options before the message: exit $(cat "$tmp/r2.rc"); $(tail -n 3 "$tmp/r2.err" | tr '\n' ' ')"
fi
long=$(printf 'one %.0s' $(seq 1 2100))     # a prompt past the lists' reach (LA87: any length up to 2,047 tokens runs)
run r3 --resume "$tmp/state.bin" "$tmp/one/flashnext-00001-of-00003.gguf" "$long"
if [ "$(cat "$tmp/r3.rc")" = 2 ] && grep -q "^gp10x_chat: no pass list for the prompt's pass at position 2044 " "$tmp/r3.err" \
    && ! grep -q "failed at step" "$tmp/r3.err"; then
    ok "a message refused after the resume (2,100 words, a prompt past the lists' reach): stops before the input code"
else
    bad "the refused message: exit $(cat "$tmp/r3.rc"); $(tail -n 2 "$tmp/r3.err" | tr '\n' ' ')"
fi

# the hold's command line: no message, to the setup, no state written; wrong counts: the usage
run h1 --hold "$tmp/h1.bin" "$S1" "$tmp/nostate"
if [ "$(cat "$tmp/h1.rc")" = 2 ] && grep -q "^gp10x_chat: --hold: the model and the start state" "$tmp/h1.err" \
    && grep -q "^gp10x_chat: failed at step 1 " "$tmp/h1.err" && [ ! -e "$tmp/h1.bin" ]; then
    ok "--hold: no message taken, on to the setup (step 1 needs the driver), no state written"
else
    bad "--hold: exit $(cat "$tmp/h1.rc"); $(tail -n 2 "$tmp/h1.err" | tr '\n' ' ')"
fi
n=0
for args in "--hold $tmp/h2.bin" "--hold $tmp/h2.bin $S1" "--hold $tmp/h2.bin $S1 $tmp/nostate $msg" "--resume $tmp/state.bin" "--resume $tmp/state.bin $S1"; do
    # shellcheck disable=SC2086
    run u $args
    [ "$(cat "$tmp/u.rc")" = 2 ] && grep -q "^usage: gp10x_chat --hold" "$tmp/u.err" && [ ! -e "$tmp/h2.bin" ] && n=$((n + 1))
done
[ $n = 5 ] && ok "wrong argument counts: 5 of 5 give the usage" || bad "wrong argument counts: $n of 5 give the usage"

# controls
run c1 --resume "$tmp/state_hash.bin" "$S1" "$msg"
grep -q "^resume: failed at step 2," "$tmp/c1.err" && [ "$(cat "$tmp/c1.rc")" = 2 ] \
    && ok "control (a state of another build): refused at step 2" || bad "control (another build): $(tail -n 1 "$tmp/c1.err")"
run c2 --resume "$tmp/state_magic.bin" "$S1" "$msg"
grep -q "^resume: failed at step 1," "$tmp/c2.err" && [ "$(cat "$tmp/c2.rc")" = 2 ] \
    && ok "control (not a state file): refused at step 1" || bad "control (not a state): $(tail -n 1 "$tmp/c2.err")"
rm -rf "$tmp"
[ $fail = 0 ] && echo "chat_resume: PASS" || { echo "chat_resume: FAIL"; exit 1; }
