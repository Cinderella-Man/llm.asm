; ahci_guard_elf.asm - own.bin's AHCI driver (p106/own/own_ahci.asm) as an ELF object for ahci_guard_test.c (QUEUES LA91):
; the printing macros and own.bin's helpers as stubs, a fake port (plain memory for the registers and the command
; list), and guard_issue(cmd, tag) calling ah_issue the way ah_read does.
bits 64
default rel
%include "own_disk.inc"
%define C_BAD 3
%define C_TEXT 1
%macro PS 1
%endmacro
%macro PHEX 2
%endmacro
%macro PHEXD 2
%endmacro
%macro PDEC 1
%endmacro
%macro PDECD 1
%endmacro
%macro COLOR 1
%endmacro
%macro NL 0
%endmacro
section .text
global guard_issue, guard_setup, fake_regs, fake_mem
%include "own_ahci.asm"
pci_sel:
pci_rd16:
pci_rd8:
pci_wr16:
pr_bdf:
pr_str:
now:
delay_ms:
    xor     eax, eax
    ret
dk_alloc:
    lea     rax, [fake_mem]
    ret
; guard_setup(): ah_px and ah_mem at the fake port, NCQ on, every tag free
guard_setup:
    lea     rax, [fake_regs]
    mov     [rel ah_px], rax
    lea     rax, [fake_mem]
    mov     [rel ah_mem], rax
    mov     dword [rel ah_busy], 0
    ret
; guard_issue(edi = ATA command, esi = tag) -> eax: 0 issued, -3 refused
guard_issue:
    push    rbx
    mov     eax, edi
    mov     ecx, esi
    xor     edi, edi
    mov     esi, 8
    lea     rdx, [fake_mem + 0x4000]
    mov     r8d, 4096
    call    ah_issue
    pop     rbx
    ret
section .bss
alignb 4096
fake_regs:      resb 0x80
alignb 4096
fake_mem:       resb 0x8000
g_tsc_hz:       resq 1
dk_rec:         resq 1
ah_abar:        resq 1
ah_px:          resq 1
ah_mem:         resq 1
ah_sectors:     resq 1
ah_issued:      resq 1
ah_t_issue:     resq 32
ah_cap:         resd 1
ah_pi:          resd 1
ah_last:        resd 1
ah_busy:        resd 1
ah_tags:        resd 1
ah_depth:       resd 1
ah_ncq:         resd 1
ah_ncq_dev:     resd 1
ah_qdepth:      resd 1
ah_refused:     resd 1
ah_dead:        resb 1
cur_color:      resb 1
ah_model:       resb 48
ah_serial:      resb 24
section .note.GNU-stack noalloc noexec nowrite progbits
