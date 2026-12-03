# glibc's `expf`, as the rig computes it

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_expf.asm` gives the same bits as glibc 2.39's `expf` on the
rig's Celeron for every one of the 4,294,967,296 float inputs (NaNs, infinities, denormal results and the overflow
and underflow edges included).

## Why it matters

Miner Llama's host samplers take their softmax through libm's `expf` (`src/llama-sampler.cpp`: the dist sampler's
softmax, which the MTP draft runs on the host over the card's ten candidates, and the target's host path). The draft's
probabilities `q` decide both which token it drafts and whether the verifier accepts it, so a softmax one bit off can
send a sampled reply down another path. Matching Miner Llama token for token at temperature 1.0 needs the same
`expf`, not just an accurate one.

## Which `expf`

glibc picks its `expf` at load time: an FMA build on CPUs with FMA and AVX2, a plain SSE2 build otherwise. The rig's
Celeron 3865U has neither, so it runs the SSE2 build of `sysdeps/ieee754/flt-32/e_expf.c` (Arm's optimized-routines
method): `z = x · 32/ln 2` in double, rounded to an integer `k` by adding 1.5 · 2^52, `r = z − k`, `2^(k/32)` from a
32-entry table with k's high bits added into the exponent, a cubic in `r`, and one rounding to float. The two builds
are different functions: they disagree on 2 of the 4.3 billion inputs (`0x1.04845ep+5` and `-0x1.f8cbb2p+5`), so a
port checked on an FMA machine without care would be checked against the wrong one.

The table and constants are glibc's own: read out of the build image's `libm.so.6` (where the 32 table entries equal
2^(i/32) correctly rounded, minus the exponent offset), not retyped from a listing.

## Tests (`p106/tests/expf/check_expf.sh`, in the build image)

| Test | Result |
|---|---|
| every float through glibc's SSE2 build (held there with `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA`) and the port, bits compared | 4,294,967,296 compared, 0 differ (1.5 s on 16 threads) |
| under qemu with the rig's CPU model (no FMA, so glibc selects SSE2 itself): 2^20 floats around each of the two FMA-sensitive inputs, around ±0, the ±88 edges, the underflow edge and ±infinity | 0 differ in each |
| control: glibc's FMA build against the port | 2 differ: the check sees a one-bit difference |
| control: the port with one term of its cubic doubled | refused (16,353,707 of 16,777,216 differ) |
| host ISA | 49 instructions, none outside the Kaby Lake Celeron's |

`errno` is not set on overflow or underflow (glibc sets `ERANGE`); nothing in the samplers reads it.
