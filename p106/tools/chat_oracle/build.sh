#!/usr/bin/env bash
# Build render_prompt (Miner Llama's prompt for a chat-completions request, by the fork's own chat layer) on the build
# host, in the p106 build image (no cmake needed). LLAMA_TREE: the fork's sources at the v5 build's commit (common/,
# include/, ggml/include/, vendor/nlohmann/, src/*.h). The llama and ggml functions common/ refers to are left
# unresolved: rendering a template calls none of them (no model, no vocabulary).
#   LLAMA_TREE=... p106/tools/chat_oracle/build.sh <out binary>
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=$(realpath -m "$1")
cd "$LLAMA_TREE"
tmp=$(mktemp -d)
printf 'int LLAMA_BUILD_NUMBER = 0;\nchar const * LLAMA_COMMIT = "";\nchar const * LLAMA_COMPILER = "";\nchar const * LLAMA_BUILD_TARGET = "";\n' > "$tmp/build-info.cpp"
files=$(ls common/*.cpp common/jinja/*.cpp common/parsers/*.cpp | grep -v -E \
    "arg.cpp|download.cpp|console.cpp|hf-cache.cpp|llguidance.cpp|subproc.cpp|speculative.cpp|ngram-|pipe-|fit.cpp|imatrix-loader.cpp|preset.cpp|debug.cpp|file-lock.cpp")
g++ -O1 -std=c++17 -w -I common -I include -I ggml/include -I vendor -I src -o "$out" \
    "$root/p106/tools/chat_oracle/render_prompt.cpp" $files "$tmp/build-info.cpp" -Wl,--unresolved-symbols=ignore-all -lpthread
rm -rf "$tmp"
echo "built $out"
