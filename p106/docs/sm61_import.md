# Importing compiled Pascal kernels as NASM source

**Result (2026-12-02):** every sm_61 instruction in Miner Llama v5's build (9,939,852 in 10,075 functions, 206
cubins) turns into NASM assembly source, and NASM alone rebuilds all 206 cubins' machine code byte for byte.
9,939,825 instructions become readable macro calls; 27 stay as raw 64-bit words because the learned encoding refuses
their operand values (21 `LOP3.LUT`, 6 `STS.64`). This is how the port starts each Flash-Next kernel: Miner Llama's own
compiled kernel, now as source the engine builds with `nasm`, then edited by hand where a profile shows the time.

## What the source looks like

`examples/k_compute_batched_ptrs.asm` (one of Miner Llama's kernels, 402 instructions), its first bundles:

```nasm
%include "sass_sm61_forms.inc"
; ---- _Z22k_compute_batched_ptrsPKvS0_PcPS0_PPvlllmmmmmmll
sm61_fn0:
%define S61_KBASE sm61_fn0
    S61_CTRL S61C(6,1,7,7,0,0), S61C(1,1,0,7,0,0), S61C(1,1,1,7,0,0)
    MOV__RC 7, 0, 1, 0, 0x20                                 ; MOV R1, c[0x0][0x20]
    S2R__RSR_CTAID_X 7, 0, 0                                 ; S2R R0, SR_CTAID.X
    S2R__RSR_TID_X 7, 0, 2                                   ; S2R R2, SR_TID.X
    S61_CTRL S61C(1,1,2,7,0,0), S61C(13,1,3,7,0,0), S61C(1,1,7,7,1,1)
    S2R__RSR_CTAID_Y 7, 0, 6                                 ; S2R R6, SR_CTAID.Y
```

- `S61_CTRL` is the bundle's control word: for each of its three instructions `S61C(stall, yield, write barrier, read
  barrier, wait mask, reuse flags)` (7 means no barrier).
- Each instruction is its form's macro from `00-engine/kernels/sm61/sass_sm61_forms.inc` (3,301 macros, generated):
  `FORM guard_predicate, guard_negated, operands…` with registers and predicates as numbers (RZ 255, PT 7), constant
  banks as bank and byte offset, immediates as integers and float immediates as their bit patterns, and branch targets
  as local labels (`.a118`). The original instruction text follows as a comment.
- A macro checks at assembly time that its operands fit what the learned encoding supports (a value bit the samples
  never changed, bits the samples never separated) and stops the build with `%error` otherwise.

## How it is made

```sh
# in the p106 build image; cubins from cuobjdump -xelf all <binary>
python3 -I p106/tools/sm61/gen_nasm.py p106/tools/sm61/model/model.json.gz sass_sm61_forms.inc forms_index.json
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz forms_index.json <cubin> <out.asm> --test <dir of sass_sm61_forms.inc>
```

`import_cubin.py` lists the cubin with `nvdisasm`, writes each function as above, and with `--test` assembles the file
with `nasm -f bin` and compares every byte with the original. An instruction is written as a macro only when the
learned encoding gives exactly its word; otherwise as `dq <word>` with its text, so the output is always exact.
`p106/tests/check_import_example.sh` assembles the committed example and checks it against the original's SHA-256
(`6c0c868d…`; the original bytes come from the cubin with `tools/sm61/elf_text.py`, since GNU objcopy does not read
CUDA ELF files).

## Results

| Check | Result |
|---|---|
| Cubins whose imported source NASM rebuilds byte for byte | 206 of 206 |
| Instructions as macros | 9,939,825 |
| Instructions as raw words | 27 (21 `LOP3.LUT`, 6 `STS.64`) |
| Time, all 206 cubins, 24 processes on the build host | 5 min 4 s (the largest cubin: 1,438,812 instructions) |
| Held-out encoding test after the changes below | 105,535 samples: 104,683 exact, 304 refused, 0 wrong |

Per cubin: `tables/sm61_import_check.txt`.

## What did not work at first

1. **`k0` is a register.** The first label scheme named functions `k0`, `k1`…; NASM 2.16 reads `k0`–`k7` as AVX-512
   mask registers, so the labels and the branch-target arithmetic built on them failed. Now `sm61_fnN`.
2. **A 90 MB macro library.** One `%if` per value bit made every assembly parse 90 MB; one mask comparison per operand
   brought it to 1.3 MB.
3. **612,075 raw instructions (6.2 %)** in the first full run. Refusals, not errors: value bits that had only ever
   moved together in the samples were tied together. Two changes brought it to 27: the corpus now also keeps every
   sample that shows an operand bit in a state not seen before (272 more samples), and bits of one operand placed at
   the same shift (value bit j at word bit j + d) count as one field, so they no longer need to move together
   (`LOP32I.AND R108, R108, 0x1010101` had been refused because only masks like `0xffff0000` set bits 16–31).

## Not covered yet

- **Moving kernels.** The imported functions keep their own layout; constant-bank tables that hold code addresses
  (indirect jumps `JMX` and `BRX`, 5,733 instructions in the corpus) and calls to helper functions are correct as long
  as a function's bytes stay together, which the engine's loader will keep.
- **Which kernels Flash-Next needs:** the census of kernels Miner Llama launches for Flash-Next (QUEUES row LA03) needs a
  rig; until then the whole build is importable.
