#!/usr/bin/env bash
# The model loader (gp10x_load.asm with gguf_p106.asm, gp10x_split.asm) on nine fake cards. In the build image:
#   OGKM=<open-gpu-kernel-modules 580.178.04> GGUFPY=<Miner Llama gguf-py> p106/tests/load/check_load.sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/"
for f in nvrm_gp10x gp10x_launch gp10x_split gguf_p106 gp10x_load; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $inc -o "$tmp/test.o" p106/tests/load/gp10x_load_test.asm
ld -static -nostdlib -o "$tmp/gp10x_load_test" "$tmp/test.o" "$tmp"/nvrm_gp10x.o "$tmp"/gp10x_launch.o "$tmp"/gp10x_split.o \
    "$tmp"/gguf_p106.o "$tmp"/gp10x_load.o
cflags=(-O1 -w -include "$OGKM/src/common/sdk/nvidia/inc/cpuopsys.h")
for d in src/common/sdk/nvidia/inc kernel-open/common/inc kernel-open/nvidia-uvm src/nvidia/arch/nvalloc/unix/include src/common/inc; do
    cflags+=(-I "$OGKM/$d")
done
gcc "${cflags[@]}" -I p106/tests/headers -o "$tmp/fakerm" p106/tests/fakerm/fakerm.c
python3 -I scripts/check_isa.py --profile kbl "$tmp/gp10x_load.o" | head -n 1
python3 -I p106/tests/load/load_test.py "$GGUFPY" "$tmp/fakerm" "$tmp/gp10x_load_test" "$tmp/model"
# LA40: an MTP draft file, every tensor on card 8 at Miner Llama's draft buffer offsets
python3 -I p106/tests/load/load_test.py "$GGUFPY" "$tmp/fakerm" "$tmp/gp10x_load_test" "$tmp/draft" --draft
# negative controls: each must make the test fail
neg() {     # neg <name> <perl substitution on gp10x_load.asm> [--draft]
    perl -0pe "$2" 00-engine/kernels/sm61/gp10x_load.asm > "$tmp/mut.asm"
    cmp -s "$tmp/mut.asm" 00-engine/kernels/sm61/gp10x_load.asm && { echo "negative control $1: nothing changed"; exit 1; }
    nasm -f elf64 -Werror $inc -o "$tmp/gp10x_load.o" "$tmp/mut.asm"
    ld -static -nostdlib -o "$tmp/neg" "$tmp/test.o" "$tmp"/nvrm_gp10x.o "$tmp"/gp10x_launch.o "$tmp"/gp10x_split.o \
        "$tmp"/gguf_p106.o "$tmp"/gp10x_load.o
    rm -rf "$tmp/model"
    if python3 -I p106/tests/load/load_test.py "$GGUFPY" "$tmp/fakerm" "$tmp/neg" "$tmp/model" ${3:-} > "$tmp/neg.txt"; then
        echo "negative control $1: ACCEPTED - the test cannot tell"; exit 1
    fi
    echo "negative control $1: refused: $(grep -E "differing: [1-9]|padding.s size: " "$tmp/neg.txt" | cut -c1-110 | tr '\n' ' ')"
}
neg "(a staging half refilled before its copy is done)" 's/(    lea     rdi, \[rdi \+ rax \* 2 \+ ST_SEM\]   ; the semaphore\n)    call    gpu_wait_u64\n(\.free:)/$1$2/'
neg "(file order: the tensors not sorted)" 's/    jbe     \.ins_put                        ; a key not above it/    jmp     .ins_put                        ; a key not above it/'
neg "(no padding after quantized rows)" 's/    add     rdx, rax\n    add     rdx, \[r13 \+ GT_BYTES\]/    add     rdx, [r13 + GT_BYTES]/'
neg "(the padding left as it was)" 's/(\.pad:\n.*\n)    call    pad_bytes\n/$1    jmp     .tensor_next\n/'
neg "(256-byte steps)" 's/%define ALIGN           128/%define ALIGN           256/'
neg "(output tensors on card 0)" 's/    mov     eax, \[rcx \+ rsi \* 4\]            ; the output layer.s card/    mov     eax, [rcx]/'
neg "(draft: its token embeddings after its output head)" 's/    jne     \.place_key                      ; token_embd: 0/    jne     .place_dkey/' --draft
neg "(draft: on the card before the last)" 's/(\.place_draft:\n(?:.*\n){2})    dec     eax\n/$1    sub     eax, 2\n/' --draft
neg "(draft: the target's bases overwritten)" 's/    jne     \.cards_bytes                    ; the draft.s call/    jmp     .cards_bytes                    ; the draft.s call/;s/    mov     rcx, \[rel ld_bases\]\n    mov     \[rcx \+ r14 \* 8\], rax/    lea     rcx, [rel g_ld_base]\n    mov     [rcx + r14 * 8], rax/' --draft
rm -rf "$tmp"
