#!/usr/bin/env bash
# The port's full-row grammar mask (gp10x_gbnf.asm, gbnf_mask) against Miner Llama's grammar sampler with Flash-Next's
# own vocabulary, step by step (mask_test.py): the agent check's tool-call grammar on recorded replies and random
# grammars on texts tokenized by Miner Llama's tokenizer. Controls: four deliberate mistakes in the mask must each be
# caught. In the build image:
#   MASK_ORACLE_DIR=<mask_oracle, tok_oracle, pieces.bin and the v5 build's CPU libllama/libggml*.so.1>
#   FLASHNEXT_VOCAB=<vocabulary-only gguf> AGENT_BODIES=<recorded agent-check bodies .gz, comma-separated>
#   p106/tests/gbnf/check_mask.sh [replies tokens random]
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
d=p106/tests/gbnf
o="$MASK_ORACLE_DIR"
export LD_LIBRARY_PATH="$o${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nasm -f elf64 -Werror -o "$tmp/gbnf.o" 00-engine/kernels/sm61/gp10x_gbnf.asm || exit 1
nasm -f elf64 -Werror -o "$tmp/harness.o" $d/gbnf_harness.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/gbnf.o" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/gbnf.o" | head -n 1
args=("$o/mask_oracle" "$o/tok_oracle" "$FLASHNEXT_VOCAB" "$o/pieces.bin" p106/tests/grammar/flash_next_agent_tools.gbnf "$AGENT_BODIES")
python3 -I $d/mask_test.py "$tmp/harness" "${args[@]}" "${1:-20}" "${2:-300}" "${3:-600}" 3 || fail=1
control() { # <name> <perl substitution>
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_gbnf.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_gbnf.asm && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    nasm -f elf64 -Werror -o "$tmp/mut.o" "$tmp/mut.asm" && ld -static -nostdlib -o "$tmp/mh" "$tmp/harness.o" "$tmp/mut.o" || return
    if python3 -I $d/mask_test.py "$tmp/mh" "${args[@]}" 12 300 400 5 > "$tmp/c.txt"; then
        echo "FAIL  control '$1' was accepted"; fail=1
    else
        echo "control ($1): caught: $(grep -m1 FAIL "$tmp/c.txt" | cut -c1-90)"
    fi
}
control "end of generation allowed with no empty stack" 's/    xor     ebp, ebp\n    mov     rcx, \[r15 \+ G_N_STACKS\]\n    mov     rdx, \[r15 \+ G_STACKS\]\n\.ae:/    mov     ebp, 1\n    mov     rcx, [r15 + G_N_STACKS]\n    mov     rdx, [r15 + G_STACKS]\n.ae:/'
control "a token stack takes a token whose start characters already took" 's/(characters took part of it: only if they took all of it\n)    jnz     \.rej\n/$1/'
control "a token ending inside a character never checked against the class" 's/    test    r10d, r10d\n    jz      \.cn                                 ; used up, nothing split: taken here/    jmp     .cn/'
control "opaque tokens taken as text" 's/    test    dword \[r9\], 0x80000000              ; a character element: an opaque token never\n    jnz     \.rej\n//'
rm -rf "$tmp"
[ $fail = 0 ] && echo "mask: PASS" || { echo "mask: FAIL"; exit 1; }
