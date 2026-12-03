#!/usr/bin/env bash
# LA03's kernel census on a rig: Miner Llama's server started with the release preset (its settings.env, sourced as
# the release does), the launch logger preloaded (liblaunchlog.so) and CUDA graphs off so every launch goes through
# the logged calls; one chat request with a short prompt, then the server stopped. Everything else is the preset.
#   BIN=<engine tree with bin/llama-server> MODEL=<first shard> DRAFT=<MTP draft gguf> SETTINGS=<settings.env>
#   LOGLIB=<liblaunchlog.so> OUT=<folder> [PORT=8099] [TOKENS=24] [LAUNCH_PARAMS=1: every parameter block]
#   [ALLOCS=1: every allocation, in $OUT/allocs.tsv] [SNAP_DIR=... SNAP_FIRST=... SNAP_LEN=... SNAP_PEEK=...: one
#   card's buffers before and after a window of its launches, as launch_log.c says] [SEED=<n>: the request's sampling
#   seed, so two runs draw the same tokens] run_census.sh
set -u
: "${BIN:?}" "${MODEL:?}" "${DRAFT:?}" "${SETTINGS:?}" "${LOGLIB:?}" "${OUT:?}"
PORT=${PORT:-8099}
TOKENS=${TOKENS:-24}
mkdir -p "$OUT"
# shellcheck disable=SC1090
. "$SETTINGS"
env_args=$(printf '%s\n' $PRESET_ENV | grep -v '^GGML_CUDA_GRAPHS_FORCE=' | tr '\n' ' ')
date +%s.%N > "$OUT/start"
env $env_args GGML_CUDA_DISABLE_GRAPHS=1 LD_PRELOAD="$LOGLIB" LAUNCH_LOG="$OUT/launches.tsv" LAUNCH_PARAMS="${LAUNCH_PARAMS:-0}" \
    ${ALLOCS:+ALLOC_LOG="$OUT/allocs.tsv"} \
    "$BIN/bin/llama-server" -m "$MODEL" -md "$DRAFT" $PRESET_ARGS --host 127.0.0.1 --port "$PORT" --log-timestamps \
    > "$OUT/server.log" 2>&1 &
pid=$!
for _ in $(seq 1 600); do                        # the load: up to 10 minutes
    curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && break
    kill -0 $pid 2>/dev/null || { echo "the server ended during its load"; tail -n 20 "$OUT/server.log"; exit 1; }
    sleep 1
done
date +%s.%N > "$OUT/ready"
body='{"messages":[{"role":"user","content":"Write a short Python function that adds two numbers."}],"max_tokens":'$TOKENS',"stream":false'${SEED:+,\"seed\":$SEED}'}'
curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$OUT/reply.json"
date +%s.%N > "$OUT/done"
kill $pid
wait $pid 2>/dev/null
echo "launches: $(wc -l < "$OUT/launches.tsv"), reply: $(head -c 300 "$OUT/reply.json")"
