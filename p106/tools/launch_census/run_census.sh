#!/usr/bin/env bash
# LA03's kernel census on a rig: Miner Llama's server started with the release preset (its settings.env, sourced as
# the release does), the launch logger preloaded (liblaunchlog.so) and CUDA graphs off so every launch goes through
# the logged calls; one chat request with a short prompt, then the server stopped. Everything else is the preset.
#   BIN=<engine tree with bin/llama-server> MODEL=<first shard> DRAFT=<MTP draft gguf> SETTINGS=<settings.env>
#   LOGLIB=<liblaunchlog.so> OUT=<folder> [PORT=8099] [TOKENS=24] [LAUNCH_PARAMS=1: every parameter block]
#   [ALLOCS=1: every allocation, in $OUT/allocs.tsv] [SNAP_DIR=... SNAP_FIRST=... SNAP_LEN=... SNAP_PEEK=...: one
#   card's buffers before and after a window of its launches, as launch_log.c says] [SEED=<n>: the request's sampling
#   seed, so two runs draw the same tokens] [UPLOAD_DIR=...: the bytes of every upload, as launch_log.c says]
#   [EXTRA_ARGS=...: server options after the preset's, which override it (LA58: "-ub 4 --ubatch-taper off", every
#   prompt pass a 4-token pass; with the draft the server needs micro-batches over 4 tokens, as it keeps a call's last
#   4 together for the draft's rollback)] [NO_DRAFT=1: no MTP draft (no -md)] [MSG=<the user's message>]
#   [ALIGN=<n>: the first of MSG and MSG with a short sentence
#   added whose templated prompt is a multiple of n tokens, so a prompt fed n tokens a pass has no shorter pass]
#   [REM=<r>: with ALIGN, a prompt of n*k+r tokens instead (LA84: the prompt's last pass r tokens); when no sentence
#   gives it, the server is stopped and no request sent]
#   [REQ_TIMEOUT=<s>: the request's limit, 600 by default (census r14's five snapshot windows took the prompt past it,
#   and the server cancelled the request in the reply's first pass)]
#   run_census.sh   (also writes the templated prompt and its token ids, from the server's /apply-template and
#   /tokenize, to prompt_template.json and prompt_tokens.json)
set -u
: "${BIN:?}" "${MODEL:?}" "${DRAFT:?}" "${SETTINGS:?}" "${LOGLIB:?}" "${OUT:?}"
PORT=${PORT:-8099}
TOKENS=${TOKENS:-24}
mkdir -p "$OUT"
# shellcheck disable=SC1090
. "$SETTINGS"
env_args=$(printf '%s\n' $PRESET_ENV | grep -v '^GGML_CUDA_GRAPHS_FORCE=' | tr '\n' ' ')
md_args="-md $DRAFT"
[ -n "${NO_DRAFT:-}" ] && md_args=""
date +%s.%N > "$OUT/start"
env $env_args GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD="$LOGLIB" LAUNCH_LOG="$OUT/launches.tsv" LAUNCH_PARAMS="${LAUNCH_PARAMS:-0}" \
    ${ALLOCS:+ALLOC_LOG="$OUT/allocs.tsv"} \
    "$BIN/bin/llama-server" -m "$MODEL" $md_args $PRESET_ARGS ${EXTRA_ARGS:-} --host 127.0.0.1 --port "$PORT" --log-timestamps \
    > "$OUT/server.log" 2>&1 &
pid=$!
for _ in $(seq 1 600); do                        # the load: up to 10 minutes
    curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && break
    kill -0 $pid 2>/dev/null || { echo "the server ended during its load"; tail -n 20 "$OUT/server.log"; exit 1; }
    sleep 1
done
date +%s.%N > "$OUT/ready"
# the prompt as the server templates and tokenizes it (its own /apply-template and /tokenize), for the port's inputs
MSG=${MSG:-Write a short Python function that adds two numbers.}
ALIGN=${ALIGN:-1}
REM=${REM:-0}
found=
for add in "" " Thanks." " Thank you." " Please." " Keep it short." " Use type hints." " Add a docstring." \
           " Thanks!" " Thanks a lot." " Be brief." " Explain briefly." " Show an example." " Keep it simple." \
           " Many thanks." " Cheers."; do
    python3 -I -c 'import json,sys; print(json.dumps({"messages": [{"role": "user", "content": sys.argv[1]}]}))' \
        "$MSG$add" > "$OUT/template_request.json"
    curl -s -m 60 "http://127.0.0.1:$PORT/apply-template" -H 'Content-Type: application/json' \
        -d @"$OUT/template_request.json" > "$OUT/prompt_template.json"
    python3 -I -c 'import json,sys; p=json.load(open(sys.argv[1]))["prompt"]; print(json.dumps({"content": p, "add_special": True, "parse_special": True, "with_pieces": True}))' \
        "$OUT/prompt_template.json" > "$OUT/tokenize_request.json" 2>/dev/null &&
        curl -s -m 60 "http://127.0.0.1:$PORT/tokenize" -H 'Content-Type: application/json' -d @"$OUT/tokenize_request.json" \
        > "$OUT/prompt_tokens.json"
    n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["tokens"]))' "$OUT/prompt_tokens.json" 2>/dev/null)
    echo "message \"$MSG$add\": ${n:-?} prompt tokens"
    [ -n "$n" ] && [ $((n % ALIGN)) -eq "$REM" ] && { found=1; break; }
done
if [ -z "$found" ]; then
    echo "no message gives a prompt of ${ALIGN}k+$REM tokens; no request sent"
    kill $pid; wait $pid 2>/dev/null; exit 1
fi
body=$(python3 -I -c 'import json,sys; b={"messages": [{"role": "user", "content": sys.argv[1]}], "max_tokens": int(sys.argv[2]), "stream": False}
if sys.argv[3]: b["seed"] = int(sys.argv[3])
print(json.dumps(b))' "$MSG$add" "$TOKENS" "${SEED:-}")
curl -s -m "${REQ_TIMEOUT:-600}" "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$OUT/reply.json"
date +%s.%N > "$OUT/done"
kill $pid
wait $pid 2>/dev/null
echo "launches: $(wc -l < "$OUT/launches.tsv"), reply: $(head -c 300 "$OUT/reply.json")"
