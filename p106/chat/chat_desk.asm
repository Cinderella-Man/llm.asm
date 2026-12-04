; chat_desk.asm - gp10x_chat's text side alone (LA87): the desk modes of gp10x_chat_text.asm (--render, --tokens,
; --decode, --pieces) with no card code, for the checks (p106/tests/chat/check_chat_text.sh). The run and --inputs
; need the whole program (p106/rig/build_chat.sh).
;   chat_desk <first GGUF shard, or a copy of its header> --render | --tokens "<message>" | --decode <id>... | --pieces
; Build: nasm (-I 00-engine/kernels/sm61/qwen35_unicode/ -I 00-engine/kernels/sm86/qwen35-moe/ -I shared/) this file,
; 00-engine/kernels/sm61/gp10x_chat_text.asm and shared/tokenizer.asm; ld -static -nostdlib. No libc.
bits 64
default rel

extern chat_cli, chat_str
global _start

section .rodata
s_full: db "chat_desk: the text side only; the run and --inputs need the whole gp10x_chat (p106/rig/build_chat.sh)", 10, 0

section .text
_start:
    mov     rdi, [rsp]
    lea     rsi, [rsp + 8]
    call    chat_cli                            ; the desk modes end the process there
    mov     edi, 2
    lea     rsi, [s_full]
    call    chat_str
    mov     edi, 2
    mov     eax, 60
    syscall
