# The engine's host code on the P106 rig's CPU

**Result (2026-12-02):** the host programs a Flash-Next engine is built from now build for the rig's Celeron 3865U
(Kaby Lake: SSE up to 4.2, no AVX, FMA, F16C or BMI) and pass their tests both natively and under
`qemu-x86_64 -cpu "$RIG_CPU"`, which faults on exactly the instructions the Celeron lacks. The default AVX2 builds are
byte-identical to before, so nothing changes for anyone else. One runner checks it all:
`p106/tests/check_host_kbl.sh` (in the build image, about 10 s).

## What runs on the Celeron now

| Program | Offending instructions before | After | Tests |
|---|---:|---:|---|
| `qwen35`, the Qwen3.5/3.6 MoE engine (host side; its GPU code is Ampere's and is replaced) | 281 | 0 | builds and links |
| `asm-llm-server`, the OpenAI HTTP server | 0 | 0 | upstream's suite (`check_upstream.sh`) |
| `llm-asm`, the CLI (GGUF inspection, VRAM planning, chat front end) | 165 | 0 | 17 tests natively (2 skipped by design); 13 under the rig CPU, the other 2 read the executable file itself and cannot take a qemu wrapper |
| `test_math`, the shared maths (exp, sin/cos, RoPE, RMSNorm, SiLU, Q8_0 matmul) | 887 | 0 | passes natively and under the rig CPU, within the same tolerances as the AVX2 build |
| `test_gguf_loader`, the GGUF loader and weight staging | 492 in the dense engine | 0 | 14 byte-exact staging comparisons (Q8_0, Q4_K, Q6_K) natively and under the rig CPU |

Counts are `scripts/check_isa.py --profile kbl` (a profile added here: every VEX form, BMI1/BMI2, ADX and AVX-512 fail;
SSE up to 4.2, POPCNT, LZCNT, MOVBE, RDRAND/RDSEED, CLFLUSHOPT and XSAVE pass).

The Q8_0 matmul differs from the AVX2 build in the last bits (max error against FP32 1.431e-06 against 9.537e-07, both
under the test's 1e-05), because without FMA each multiply-add rounds twice. Everything else gives the same results.

## What changed

- **Build flags.** Upstream's `SSE2=1` profile existed only for the bootable OS: the top-level `Makefile` never passed
  `-DSSE2` to the Linux programs and always built `matmul.o` from the AVX2 source. Now `AFLAGS` carries `-DSSE2` and
  `matmul.o` comes from the profile's source (`matmul_sse2.asm`), as for the OS. The engine's own Makefiles take
  `ASMFLAGS=-DSSE2=1` (`qwen35`, the CLI) or `NASMFLAGS=... -DSSE2=1` (the dense engine's objects).
- **`shared/syscalls.asm`, `01-qwen3-inference/test_math.asm`, the dense `test_gguf_loader.asm`:** their scalar AVX
  instructions assemble as legacy SSE through upstream's `shared/sse2_compat.inc`, as `math.asm` already did; the maths
  test calls the 4-wide SSE2 exp (`fast_expf_x4`, now exported in SSE2 builds).
- **The dense GGUF loader's row packers** (`gguf_loader.asm`: FP16 norms, Q8_0 copies, FP32/FP16 to Q8_0
  quantization, Q4_K and Q6_K planes) have SSE2 forms beside the AVX2 ones.
- **`shared/f16_sse2.inc`:** FP16 conversions without F16C. `H2F4S` (half to float, 4 lanes) and `f32_to_f16_rne`
  (float to half, round to nearest even). Both give the same bits as the CPU's F16C instructions on **every** input:
  all 65,536 halves and all 4,294,967,296 floats (`p106/tests/f16_exhaustive.asm`, run natively on a CPU with F16C).

## Tests added

| Test | What it checks | Result |
|---|---|---|
| `tests/check_host_kbl.sh` | the table above, end to end | PASS |
| `tests/f16_exhaustive.asm` | `H2F4S` against `vcvtph2ps` on 65,536 halves; `f32_to_f16_rne` against `vcvtps2ph` on 4,294,967,296 floats | 0 and 0 mismatches |
| `tests/pack_rows_test.py` with `pack_rows_test.asm` | the FP32 and FP16 row packers of the SSE2 build against the AVX2+F16C build, on random, wide-range, zero, huge, subnormal-scale, overflowing and tie rows, K = 32, 256, 1024, natively and under the rig CPU | identical in all 12 cases |
| default builds before and after | `asm-llm-gpu`, `qwen35`, `multi-arch`, `asm-llm-server`, `llm-asm`, `asm-llm-gpu-os`, `test_math`, `test_gguf_loader` built at the previous commit and now | all byte-identical |

## What did not work at first

1. **The emulated rig CPU caught a build that only looked ported.** The first `SSE2=1` maths test died with SIGILL
   under qemu: the Makefile had not passed `-DSSE2` to the Linux objects, so `math.asm` still used AVX.
2. **The SSE2 matmul was never linked:** the generic object rule built `matmul.o` from `matmul.asm` whatever the
   profile.
3. **Upstream's half-to-float method is not exact for signalling NaNs.** Its comment says it is exact for every input,
   checked against `vcvtph2ps`; the exhaustive test found 256 groups of four that differ, all signalling-NaN halves
   (`0x7c01`–`0x7dff` and the same with the sign set), because `vcvtph2ps` sets the quiet bit and the integer method
   keeps the NaN signalling. `H2F4S` sets it. Upstream's own `H2F4` in `matmul_sse2.asm` is unchanged (a NaN weight
   scale is not a real case there).
4. The loader's existing test never fed FP16 or FP32 matrices, so the new float-to-half rounding was untested until
   the two tests above.

## Not done

The dense engine (`asm-llm-gpu`, 492 offending instructions), `multi-arch` (416) and the PID-1 boot program (471) are
not ported: the Flash-Next engine does not need them (the boot program comes back with QUEUES row LA60). Their remaining
AVX code is mostly the dense sampler (`sampling.asm`).
