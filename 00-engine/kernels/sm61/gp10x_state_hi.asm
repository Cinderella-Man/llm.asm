; ============================================================================
; gp10x_state_hi.asm - where the state a hold saves ends (gp10x_resume.asm, QUEUES LA79): link this object after every
; object but gp10x_resume.o, so g_state_hi follows every .bss but the resume module's own, which is never saved.
; ============================================================================
bits 64
global g_state_hi

section .bss
alignb 16
g_state_hi:
