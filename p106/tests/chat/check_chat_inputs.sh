#!/usr/bin/env bash
# gp10x_chat's inputs at the desk (LA87, with LA80): the whole program built (rig/build_chat.sh: the launch-list
# templates, their input kinds lists_kinds.inc, the port's own start state) run in its --inputs mode, which touches no
# card: for census r15's message every prompt pass's inputs, and for Miner Llama's reply ids (as if drawn) every reply
# pass's, made at run time by the program's input code from the tokens its own tokenizer gave, each where its pass's
# list (the template patched for the pass) uploads it, must be the census's, byte for byte:
#   - the prompt: against prompt_inputs.py's files (made fresh here from the census's uploads, each checked there
#     against Miner Llama's upload of that pass): the embeddings, the n-gram rows, positions, cache rows, pool ranges,
#     the pool tables' update, the state slot, the sampler's integer and its draw from seed 42, on all nine cards;
#   - the reply: against Miner Llama's uploads of each reply pass (reply_check.py), as gp10x_reply_test's reply_in/.
# The shards are the rig's; here sparse stand-ins (fake_shards.py) hold the real header and, at the real offsets, the
# rows fetch_rows.py read from the real shards for the run's tokens. With LISTS_WORK (the censuses, as check_lists.sh
# takes them) the committed lists_kinds.inc is made again from them and census r15's checked kinds (chat_inputs.py,
# made fresh here) and must be the same; and the prompts that are not a multiple of 4 tokens: for the messages of
# censuses r18a (999 tokens: the last pass 3 tokens), r18b (65: 1 token), r18c (62: 2 tokens) and r20a (2,038: 2
# tokens, at the lists' reach) and their replies' ids, every input the program makes is compared with Miner Llama's
# upload of that pass and card (chat_tails.py; the embeddings and n-gram rows by size, the desk's shards holding only
# r15's rows).
# In the build image:
#   CUBINS=<Miner Llama's cubins and llmasm_router.sm_61.cubin> KTABLE=<kernel_named.tsv> CHAT_R15=<census r15:
#   launches.tsv, allocs.tsv, snap/index.tsv, uploads/, prompt_tokens.json, reply_ml.json (its reply ids), head1.bin and
#   head3.bin (the shards' first bytes), rows.bin (fetch_rows.py's rows of the prompt and the reply)> [LISTS_WORK=...]
#   p106/tests/chat/check_chat_inputs.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
R="$CHAT_R15"
msg="Write a short Python function that adds two numbers. Thanks."
python3 -I p106/tools/launch_census/prompt_inputs.py "$R" "$R/head1.bin" "$R/head3.bin" "$R/rows.bin" "$tmp/pin" \
    "$tmp/prompt_inputs.inc" 42 --reply "$R/reply_ml.json" > "$tmp/pinputs.log" || { cat "$tmp/pinputs.log"; exit 1; }
head -n 2 "$tmp/pinputs.log"
if [ -n "${LISTS_WORK:-}" ]; then
    python3 -I p106/tools/launch_census/chat_inputs.py "$tmp/prompt_inputs.inc" "$R" "$R/head1.bin" "$R/head3.bin" \
        "$R/rows.bin" "$tmp/chat_inputs.inc" 42 | head -n 1 || exit 1
    zcat p106/lists/gp10x_lists_tpl.inc.gz > "$tmp/tpl.inc"
    python3 -I p106/tools/launch_census/lists_kinds.py "$LISTS_WORK" "$tmp/tpl.inc" p106/lists/copies.tsv \
        "$tmp/prompt_inputs.inc" "$tmp/chat_inputs.inc" "$tmp/lists_kinds.inc" r15w1 "$R" r18a r18b r18c r19 \
        > "$tmp/lk.log" || { tail -n 5 "$tmp/lk.log"; exit 1; }
    if cmp -s "$tmp/lists_kinds.inc" p106/lists/lists_kinds.inc; then
        echo "ok    lists_kinds.inc made again from the censuses: the same ($(tail -n 1 "$tmp/lk.log" | cut -c1-80)...)"
    else
        echo "FAIL  lists_kinds.inc made again from the censuses differs from the committed one"; fail=1
    fi
fi
CUBINS="$CUBINS" KTABLE="$KTABLE" RUN="$R" PINC="$tmp/prompt_inputs.inc" \
    p106/rig/build_chat.sh "$tmp/bin" > "$tmp/build.log" 2>&1 || { tail -n 5 "$tmp/build.log"; exit 1; }
tail -n 2 "$tmp/build.log" | head -n 1
python3 -I p106/tests/chat/fake_shards.py "$R/head1.bin" "$R/head3.bin" "$R/rows.bin" "$R/prompt_tokens.json" \
    "$R/reply_ml.json" "$tmp/shards" || exit 1
ids=$(python3 -I -c 'import json,sys; print(" ".join(str(t["id"] if isinstance(t, dict) else t) for t in json.load(open(sys.argv[1]))["tokens"]))' "$R/reply_ml.json")
mkdir -p "$tmp/made"
# shellcheck disable=SC2086
"$tmp/bin/gp10x_chat" "$tmp/shards/flashnext-00001-of-00003.gguf" --inputs "$tmp/made" "$msg" --reply $ids \
    2> "$tmp/inputs.err" || { cat "$tmp/inputs.err"; exit 1; }
cat "$tmp/inputs.err"
python3 -I - "$tmp/pin" "$tmp/made" <<'PY' || fail=1
import os, sys
want, got = sys.argv[1:3]
w = sorted(f for f in os.listdir(want) if f.startswith("pin_"))
g = sorted(f for f in os.listdir(got) if f.startswith("pin_"))
same = sum(open(os.path.join(want, f), "rb").read() == open(os.path.join(got, f), "rb").read() for f in w if f in g)
n = sum(os.path.getsize(os.path.join(want, f)) for f in w)
ok = w == g and same == len(w)
print(f"{'ok  ' if ok else 'FAIL'}  the prompt: {same} of {len(w)} card-inputs ({n} bytes) byte for byte prompt_inputs.py's "
      f"(the census's){'' if w == g else f'; the port wrote {len(g)} files'}")
sys.exit(0 if ok else 1)
PY
# control: another seed must change the prompt's last pass's draw (card 8) and nothing else
mkdir -p "$tmp/made43"
"$tmp/bin/gp10x_chat" "$tmp/shards/flashnext-00001-of-00003.gguf" --inputs "$tmp/made43" "$msg" --seed 43 2> /dev/null
n43=$(cd "$tmp/made43" && for f in pin_*; do cmp -s "$f" "$tmp/pin/$f" || echo "$f"; done)
if [ "$(echo "$n43" | wc -w)" = 1 ] && echo "$n43" | grep -q "^pin_p15_c8_"; then
    echo "control (seed 43): caught, only $n43 differs (the sampler's draw)"
else
    echo "FAIL  control (seed 43): files that differ: $(echo $n43 | cut -c1-120)"; fail=1
fi
if [ -n "${LISTS_WORK:-}" ]; then
    for f in "$tmp"/shards/*.gguf; do truncate -s 32G "$f"; done     # every other row reads as zeros
    for run in r18a r18b r18c r20a; do
        [ -f "$LISTS_WORK/$run/uploads/index.tsv" ] || { echo "      $run: no uploads in LISTS_WORK, not checked"; continue; }
        tab=p106/docs/tables/census_r18_replies.json
        case $run in r20*) tab=p106/docs/tables/census_r20_replies.json ;; esac
        python3 -I - "$tab" "$run" "$tmp/$run" <<'PY' || { fail=1; continue; }
import json, sys
r = json.load(open(sys.argv[1]))["runs"][sys.argv[2]]
ids = [t["id"] if isinstance(t, dict) else t for t in r["reply_tokens"]]
ids = ids[:2048 - len(r["prompt_tokens"])]          # the reply passes within the lists' reach
open(sys.argv[3] + ".msg", "w", encoding="utf-8").write(r["message"])
open(sys.argv[3] + ".ids", "w").write(" ".join(map(str, ids)))
PY
        mkdir -p "$tmp/made_$run"
        # shellcheck disable=SC2046
        "$tmp/bin/gp10x_chat" "$tmp/shards/flashnext-00001-of-00003.gguf" --inputs "$tmp/made_$run" \
            "$(cat "$tmp/$run.msg")" --reply $(cat "$tmp/$run.ids") 2> "$tmp/$run.err" || { cat "$tmp/$run.err"; fail=1; continue; }
        python3 -I p106/tests/chat/chat_tails.py "$LISTS_WORK" "$run" "$tmp/made_$run" p106/lists/copies.tsv || fail=1
        rm -rf "$tmp/made_$run"
    done
fi
python3 -I -c 'import json,sys; t=[x["id"] if isinstance(x, dict) else x for x in json.load(open(sys.argv[1]))["tokens"]]; print("\n".join(f"reply token {i + 1}: the port {x}, Miner Llama {x}, the same" for i, x in enumerate(t)))' \
    "$R/reply_ml.json" > "$tmp/out.txt"
if python3 -I p106/tools/launch_census/reply_check.py "$R" "$tmp/made" "$tmp/out.txt" > "$tmp/rc.txt"; then
    echo "ok    the reply: $(tail -n 1 "$tmp/rc.txt" | sed 's/.*card-passes/card-passes/')"
else
    echo "FAIL  the reply:"; tail -n 5 "$tmp/rc.txt"; fail=1
fi
rm -rf "$tmp"
[ $fail = 0 ] && echo "chat_inputs: PASS" || { echo "chat_inputs: FAIL"; exit 1; }
