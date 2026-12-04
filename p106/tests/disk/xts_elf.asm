; xts_elf.asm - own.bin's AES-XTS (p106/own/own_xts.asm) as an ELF object for xts_test.c (QUEUES LA91)
bits 64
default rel
section .text
global xts_setkey, xts_decrypt
%include "own_xts.asm"
section .note.GNU-stack noalloc noexec nowrite progbits
