#!/usr/bin/env bash
# The port's GBNF parser and grammar start-up (00-engine/kernels/sm61/gp10x_gbnf.asm) against the fork's own
# (src/llama-grammar.cpp, compiled as it is: gbnf_oracle.cpp) on the agent check's grammar, llama.cpp's sample grammars,
# random grammars and random edits: the rules as parsed, after the start-up (left factoring, the left-recursion check)
# the first stacks, texts taken by the grammar (UTF-8 across pieces, characters matched) and token sequences (token
# elements by id, opaque tokens), and every class against split characters; controls: eleven deliberate mistakes in
# the port must each be caught. In the build image:
#   LLAMA_TREE=<the fork's sources with src/llama-grammar.cpp> p106/tests/gbnf/check_gbnf.sh
set -u
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
d=p106/tests/gbnf
nasm -f elf64 -Werror -o "$tmp/gbnf.o" 00-engine/kernels/sm61/gp10x_gbnf.asm || exit 1
nasm -f elf64 -Werror -o "$tmp/harness.o" $d/gbnf_harness.asm || exit 1
ld -static -nostdlib -o "$tmp/harness" "$tmp/harness.o" "$tmp/gbnf.o" || exit 1
g++ -O1 -std=c++17 -w -I "$LLAMA_TREE/src" -I "$LLAMA_TREE/include" -I "$LLAMA_TREE/ggml/include" -o "$tmp/oracle" \
    $d/gbnf_oracle.cpp -Wl,--unresolved-symbols=ignore-all || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/gbnf.o" | head -n 1
files="p106/tests/grammar/flash_next_agent_tools.gbnf $d/samples/*.gbnf"
python3 -I $d/gbnf_test.py "$tmp/harness" "$tmp/oracle" 6000 1 $files || fail=1
python3 -I $d/gbnf_test.py --init "$tmp/harness" "$tmp/oracle" 6000 3 $files || fail=1
python3 -I $d/gbnf_test.py --stacks "$tmp/harness" "$tmp/oracle" 6000 5 $files || fail=1
python3 -I $d/gbnf_test.py --accept "$tmp/harness" "$tmp/oracle" 3000 7 $files || fail=1
python3 -I $d/gbnf_test.py --tokens "$tmp/harness" "$tmp/oracle" 3000 9 $files || fail=1
python3 -I $d/gbnf_test.py --partial "$tmp/harness" "$tmp/oracle" 3000 11 $files || fail=1
control() { # <name> <perl substitution> [--init]
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_gbnf.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_gbnf.asm && { echo "FAIL  control '$1' changed nothing"; fail=1; return; }
    nasm -f elf64 -Werror -o "$tmp/mut.o" "$tmp/mut.asm" && ld -static -nostdlib -o "$tmp/mh" "$tmp/harness.o" "$tmp/mut.o" || return
    if python3 -I $d/gbnf_test.py ${3:-} "$tmp/mh" "$tmp/oracle" 1500 9 $files > "$tmp/c.txt"; then
        echo "FAIL  control '$1' was accepted"; fail=1
    else
        echo "control ($1): caught: $(grep -m1 FAIL "$tmp/c.txt" | cut -c1-80)"
    fi
}
control "a class's second character as CHAR, not CHAR_ALT" 's/mov     edx, T_CHAR_ALT\n/mov     edx, T_CHAR\n/'
control "x* whose S' rule refers to the wrong rule" 's/cmove   edx, r11d/nop/'
control "a group's repetition count from 0 symbols" 's/cmovnz  eax, r9d/nop/'
control "left factoring follows references in its own new rules" 's/cmp     r12, \[lf_norig\]                     ; generated rules do not follow references\n    jae     \.unres/nop/' --init
control "left recursion through a rule that may be empty not seen" 's/(    jne     \.kn\n\.stop:)/    jmp     .stop\n$1/' --init
control "a stack loses the element after a rule reference" 's/(    cmp     eax, T_ALT\n    jbe     \.noafter)/    jmp     .noafter\n$1/' --stacks
control "a character range's low end left out" 's/    cmp     ebx, ecx\n    jb      \.adv2/    cmp     ebx, ecx\n    jbe     .adv2/' --accept
control "a character split across pieces finished without its last byte" 's/(\.contd:\n    test    r11d, r11d\n    jle     \.main\n    test    r10d, r10d\n    jnz     \.main)/.contd:\n    test    r11d, r11d\n    jle     .main\n    cmp     r10d, 1\n    ja      .main/' --accept
control "opaque tokens taken as text" 's/    mov     qword \[tk_opq\], 1\n/    nop\n/' --tokens
control "a token range's high end left out" 's/    cmp     ebx, eax\n    ja      \.a2/    cmp     ebx, eax\n    jae     .a2/' --tokens
control "an overlong 2-byte start not refused" 's/    cmp     edx, 2\n    jb      \.ret /    cmp     edx, 0\n    jb      .ret /' --partial
rm -rf "$tmp"
[ $fail = 0 ] && echo "gbnf: PASS" || { echo "gbnf: FAIL"; exit 1; }
