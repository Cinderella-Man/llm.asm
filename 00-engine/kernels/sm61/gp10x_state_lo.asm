; ============================================================================
; gp10x_state_lo.asm - where the state a hold saves begins (gp10x_resume.asm, QUEUES LA79): link this object first,
; so g_state_lo is the start of the program's .data (and so of .data and .bss together).
; ============================================================================
bits 64
global g_state_lo

section .data
align 16
g_state_lo:
