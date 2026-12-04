#!/usr/bin/env bash
# gp10x_chat --chat's conversation at the desk (LA97; gp10x_chat_conv.asm through conv_desk): every chat's prompt byte
# for byte as Miner Llama's server renders the multi-turn request a chat client sends (the replies sent back with their
# reasoning), its ids id for id as its tokenizer, the server's decision of which cached ids it keeps (text reuse, the
# hybrid memory's rule), every token's text with special tokens on as libllama's, the line reading, and the chat end to
# end with no card (chat_loop_test.py); then deliberate mistakes in gp10x_chat_conv.asm and the text side must each be
# caught.
# In the build image:
#   FLASHNEXT_VOCAB=<vocabulary-only gguf> CHAT_TEMPLATE=<Flash-Next's template> CHAT_ORACLE=<render_prompt>
#   MASK_ORACLE_DIR=<tok_oracle and the v5 build's CPU libllama/libggml*.so.1> LLAMA_TREE=<the fork's sources>
#   [AGENT_BODIES=<recorded agent-check bodies .gz, comma-separated>] p106/tests/chat/check_chat_loop.sh [chats: 300]
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
n_chats=${1:-300}
tmp=$(mktemp -d)
fail=0
d=p106/tests/chat
V="$FLASHNEXT_VOCAB"
export LD_LIBRARY_PATH="$MASK_ORACLE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
inc="-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/"
build() {   # build <text side source> <conversation source> <out binary>
    nasm -f elf64 -Werror $inc -o "$tmp/t.o" "$1" && nasm -f elf64 -Werror $inc -o "$tmp/c.o" "$2" \
        && nasm -f elf64 -Werror $inc -o "$tmp/tok.o" shared/tokenizer.asm \
        && nasm -f elf64 -Werror -o "$tmp/d.o" p106/chat/conv_desk.asm \
        && ld -static -nostdlib -o "$3" "$tmp/d.o" "$tmp/t.o" "$tmp/c.o" "$tmp/tok.o"
}
T=00-engine/kernels/sm61/gp10x_chat_text.asm
C=00-engine/kernels/sm61/gp10x_chat_conv.asm
build $T $C "$tmp/conv_desk" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/conv_desk" | head -n 1
g++ -O2 -std=c++17 -w -I "$LLAMA_TREE/include" -I "$LLAMA_TREE/ggml/include" -o "$tmp/piece_oracle" $d/piece_oracle.cpp \
    -L "$MASK_ORACLE_DIR" -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 || exit 1
"$tmp/piece_oracle" "$V" --special > "$tmp/p_sp.bin" || exit 1
"$tmp/piece_oracle" "$V" > "$tmp/p_plain.bin" || exit 1
pieces() {  # pieces <conv_desk> -> "<tokens> <the same> <with text>"; exit 1 when any differs
    "$1" "$V" --pieces-sp > "$tmp/p_port.bin" || return 1
    python3 -I - "$tmp/p_port.bin" "$tmp/p_sp.bin" <<'PY'
import struct, sys
def rd(p):
    b = open(p, "rb").read(); n = struct.unpack_from("<I", b)[0]; o = 4; out = []
    for _ in range(n):
        e = b[o]; k = struct.unpack_from("<I", b, o + 1)[0]; out.append((e, b[o + 5:o + 5 + k])); o += 5 + k
    return out
a, r = rd(sys.argv[1]), rd(sys.argv[2])
same = sum(x == y for x, y in zip(a, r)) if len(a) == len(r) else -1
print(len(r), same, sum(1 for _, t in r if t))
sys.exit(0 if same == len(r) else 1)
PY
}
test_py() { # test_py <conv_desk> [chats]
    python3 -I $d/chat_loop_test.py "$1" "$V" "$CHAT_TEMPLATE" "$CHAT_ORACLE" "$MASK_ORACLE_DIR/tok_oracle" "$tmp/p_sp.bin" \
        --plain "$tmp/p_plain.bin" ${AGENT_BODIES:+--bodies "$AGENT_BODIES"} --r18 p106/docs/tables/census_r18_replies.json \
        --rig1 p106/docs/tables/chat_rig1_3turn.json --n "${2:-300}"
}

if set -- $(pieces "$tmp/conv_desk"); then
    echo "ok    the whole vocabulary with special tokens on: $2 of $1 tokens as libllama's token_to_piece(special = true), $3 with text"
else
    echo "FAIL  the whole vocabulary with special tokens on: $2 of $1 tokens the same"; fail=1
fi
test_py "$tmp/conv_desk" "$n_chats" || fail=1

[ -n "${CHAT_LOOP_QUICK:-}" ] && { rm -rf "$tmp"; [ $fail = 0 ] && echo "chat_loop: PASS (no controls)" || { echo "chat_loop: FAIL"; exit 1; }; exit 0; }

# controls: a mistake in the conversation's code (or the text side) must fail its part
control() { # <name> <file: T or C> <perl substitution> <check: pieces | chats>
    local src=$T other=$C
    [ "$2" = C ] && { src=$C; other=$T; }
    perl -0pe "$3" $src > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" $src && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    if [ "$2" = C ]; then build $T "$tmp/mut.asm" "$tmp/mut_desk"; else build "$tmp/mut.asm" $C "$tmp/mut_desk"; fi \
        || { echo "FAIL  control '$1' does not build"; fail=1; return; }
    if [ "$4" = pieces ]; then
        pieces "$tmp/mut_desk" > /dev/null && { echo "FAIL  control '$1' was accepted"; fail=1; return; }
    else
        test_py "$tmp/mut_desk" 40 > /dev/null && { echo "FAIL  control '$1' was accepted"; fail=1; return; }
    fi
    echo "control ($1): caught"
}
control "control tokens without their text" T 's/    cmp     eax, 3                              ; control\n    je      \.raw\n//' pieces
control "the reasoning not trimmed" C 's/(    add     rsi, \[r15 \+ T_AOFF\]\n    mov     rcx, \[r15 \+ T_ALEN\]\n    call    cv_trim\n    call    cv_put\n    lea     rsi, \[k_mid\])/my $x = $1; $x =~ s{    call    cv_trim\n}{}; $x/e' chats
control "no text reuse" C 's/    test    r10, r10\n    jz      \.rule\n/    jmp     .rule\n/' chats
control "the cache kept on any shared prefix" C 's/    xor     eax, eax                            ; no checkpoint below it: the whole prompt again\n//' chats
rm -rf "$tmp"
[ $fail = 0 ] && echo "chat_loop: PASS" || { echo "chat_loop: FAIL"; exit 1; }
