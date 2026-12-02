; isa_probe.asm - one instruction from one ISA extension, then exit(0).
; Built once per extension with -DPROBE_<NAME>. Under qemu-x86_64 -cpu "$RIG_CPU" the probes the P106 rig's
; Celeron 3865U has must exit 0 and the ones it lacks must die with SIGILL (status 132). This checks that the
; emulated CPU really refuses AVX, AVX2, FMA, F16C, BMI1 and BMI2, so it can be trusted to catch them in the engine.
bits 64
default rel
section .text
global _start
_start:
%ifdef PROBE_SSE2
    paddd       xmm0, xmm1
%elifdef PROBE_SSSE3
    pmaddubsw   xmm0, xmm1
%elifdef PROBE_SSE41
    pmulld      xmm0, xmm1
%elifdef PROBE_SSE42
    crc32       eax, ecx
%elifdef PROBE_POPCNT
    popcnt      eax, ecx
%elifdef PROBE_LZCNT
    lzcnt       eax, ecx
%elifdef PROBE_MOVBE
    movbe       eax, [rsp]
%elifdef PROBE_AVX
    vaddps      ymm0, ymm1, ymm2
%elifdef PROBE_AVX2
    vpaddd      ymm0, ymm1, ymm2
%elifdef PROBE_FMA
    vfmadd231ps xmm0, xmm1, xmm2
%elifdef PROBE_F16C
    vcvtph2ps   xmm0, xmm1
%elifdef PROBE_BMI1
    andn        eax, ecx, edx
%elifdef PROBE_BMI2
    shlx        eax, ecx, edx
%else
%error "define one PROBE_<NAME>"
%endif
    mov         eax, 60
    xor         edi, edi
    syscall
