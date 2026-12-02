# Pascal (sm_61) machine code: the encoding, learned from Miner Llama's own kernels

**Result (2026-12-02):** an encoder for P106 machine code, learned from the 9,939,852 instructions that Miner Llama
v5's CUDA build compiled for sm_61. It covers every instruction form in that code (3,301 forms, 84 opcodes),
re-encodes every distinct instruction exactly (527,837 of 527,837), and on instructions held out of its training it is
exact 104,683 times, refuses 304 (0.29 %) and is never wrong (0 of 105,535). The control word of each 32-byte bundle is
decoded and re-encoded exactly in all 3,313,284 bundles. This is the base of the port's assembler and of the importer
that turns Miner Llama's compiled kernels into assembly source.

## Where the instructions come from

Miner Llama's release build of `pascal-p106-v5` at `2d839da1d` (the engine the v5 Flash-Next preset runs), built with
CUDA 12.9.86 for `sm_61`: its `llama-server` holds 206 cubins in its `.nv_fatbin` section, all sm_61, with 10,075
functions. `cuobjdump -xelf all` extracts them and `nvdisasm -hex -c` lists every instruction with its 64-bit word.
(The project's hand-written PTX kernels live on a branch not merged into `2d839da1d`; the v5 Flash-Next file does not
use the IQ types they serve.)

Opcode counts in that code (all 9,939,852 instructions; `tables/sm61_forms.tsv.gz` has every form):

| Opcode | Instructions | Share |
|---|---:|---:|
| XMAD (16 × 16 + 32 integer multiply-add) | 1,952,639 | 19.6 % |
| IADD | 814,283 | 8.2 % |
| IDP (`dp4a`, 8-bit dot product) | 777,896 | 7.8 % |
| FFMA | 520,127 | 5.2 % |
| LDS | 466,949 | 4.7 % |
| SHR | 390,022 | 3.9 % |
| LOP32I | 371,019 | 3.7 % |
| LDG | 365,924 | 3.7 % |
| FADD | 295,740 | 3.0 % |
| ISETP | 287,748 | 2.9 % |

`XMAD` is the most frequent instruction because Pascal has no 32-bit integer multiply: each one is built from three
`XMAD`s, mostly for addresses. That is the instruction overhead the project's PTX kernels removed (`ptx_kernels.md` in
llms-on-crypto-mining-rigs), and the first target for hand-written code.

## The bundle and the control word

Pascal code comes in 32-byte bundles: one 64-bit control word, then three 64-bit instructions. The control word holds a
21-bit field per instruction (bit 63 unused):

| Bits | Field |
|---|---|
| 0–3 | stall: cycles before the next instruction issues |
| 4 | yield |
| 5–7 | write barrier set when the result is ready (7: none) |
| 8–10 | read barrier set when the sources have been read (7: none) |
| 11–16 | wait mask: barriers to wait on before issuing |
| 17–20 | operand reuse flags |

Checked on all 3,313,284 control words of the corpus: the top bit is never set, and decoding each into three fields and
encoding them again gives the same word every time. (The layout is the one the maxas project documented for Maxwell.)

## How the encoder is learned

`tools/sm61/corpus.py` pairs each instruction's text with its word, keyed by byte address, and groups them by **form**:
the opcode with its modifiers and the shape of each operand (register, predicate, constant bank, memory reference,
immediate, branch target), for example `FFMA.FTZ R, R, R, R` or `LDG.E.CI.128 R, [R+#]`. `tools/sm61/learn.py` then
models each form as: every bit of the word is either constant or a copy of one bit of one operand value. Each value is
offered in several readings: an integer as two's complement and as the FP32 and FP64 bits of the same number (nvdisasm
prints whole-number float immediates as integers); a branch target as an offset from the next slot, from the
instruction, or absolute. For each word bit that varies, the learner picks the value bit with the identical pattern
across the form's samples, preferring the reading that makes the longest contiguous field with its neighbours.

**Encoding refuses what the samples cannot support:** a value bit that never changed must keep its value; value bits
whose patterns were identical in every sample (a sign extension, guard bits that only ever moved together) must stay
equal, unless they sit at the same shift in one field; a form seen fewer than 16 distinct times only reproduces what it
has seen. (The last two refinements came with the importer: [sm61_import.md](sm61_import.md).)

Field positions read out of the learned model (`tools/sm61/fields.py`; `op0` is the first operand; `a-b→c-d` puts value
bits a–b at word bits c–d):

| Form | Samples | Constant bits | Fields |
|---|---:|---|---|
| `FFMA.FTZ R, R, R, R` | 3000 | 0x59a0000000000000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[v] 0-7→20-27; op3[v] 0-7→39-46 |
| `IDP.4A.S8.S8 R, R, R, R` | 3000 | 0x53fa800000070000 | op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[v] 0-6→20-26; op3[v] 0-7→39-46 |
| `XMAD R, R, C, R` | 3000 | 0x4e00000000000000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 0-7→0-7; op1[v] 0-7→8-15; op3[v] 2-9→20-27; op4[v] 0-7→39-46 |
| `XMAD R, R, I, R` | 3000 | 0x3600000000070000 | op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[v] 0-13→20-33; op3[v] 0-7→39-46 |
| `IADD32I R, R, I` | 3000 | 0x1c00000000000000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[v] 0-31→20-51 |
| `SHR.U32 R, R, I` | 3000 | 0x3828000000070000 | op0[v] 0-7→0-7; op1[v] 0-6→8-14; op2[v] 0-4→20-24 |
| `LDG.E.CI.128 R, [R+#]` | 3000 | 0xeed6a00000000000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 2-7→2-7; op1[v] 1-7→9-15; op2[v] 4-23→24-43 |
| `LDS.U.32 R, [R+#]` | 3000 | 0xef4c100000070000 | op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[v] 2-8→22-28, 12→32, 13→30, 13→33 |
| `STG.E.128 [R+#], R` | 190 | 0xeede200000000000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 1-5→9-13; op1[v] 4-6→24-26, 8-11→28-31, 14-15→34-35; op2[v] 0-7→0-7 |
| `ISETP.GE.AND P, P, R, R, P` | 3000 | 0x5b6d000000000007 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 0-2→3-5; op2[v] 0-7→8-15; op3[v] 0-7→20-27; op4[v] 0-2→39-41 |
| `FMUL.FTZ R, R, I` | 1864 | 0x3868100000000000 | guard[v] 0-2→16-18; op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[f32] 17-30→25-38; op2[v] 63→56 |
| `FADD32I.FTZ R, R, I` | 1157 | 0x088cb40000070000 | op0[v] 0-7→0-7; op1[v] 0-7→8-15; op2[f32] 7→27; op2[v] 6→25 |
| `BRA L` | 3000 | 0xe24000000000000f | guard[v] 0-2→16-18; guard![v] 0→19; op0[relb] 3-23→23-43 |
| `SSY L` | 3000 | 0xe290000000000000 | op0[relb] 3-14→23-34 |
| `SHFL.BFLY P, R, R, I, I` | 3000 | 0xef17007cf0070000 | op1[v] 0-5→0-5; op2[v] 0-7→8-15; op3[v] 0-4→20-24 |
| `MOV32I R, I` | 3000 | 0x010000000000f000 | guard[v] 0-2→16-18; guard![v] 0→19; op0[v] 0-7→0-7; op1[v] 0-31→20-51 |

The common layout: destination register at bits 0–7, first source 8–15, second source 20–27, third source 39–46, guard
predicate 16–18 with its negation at 19; 32-bit immediates at 20–51; 20-bit immediates at 20–38 with the sign at 56; a
constant bank's byte offset (bits 2 up) at 20 up; a branch offset at 20–43. Fields shorter than their operand (a memory
offset learned only up to the bits the samples used) are where encoding refuses larger values.

**Branch targets:** a branch to the first instruction of a bundle is encoded as a branch to the bundle's start (its
control word), 8 bytes earlier; the offset counts from the next 8-byte slot. Found from the corpus (`BRA`, `SSY`,
`PRET`, `CAL`, `PBK`); without it no branch form could be learned.

## Results

| Measure | Result |
|---|---|
| Forms | 3,301, all learned |
| Instructions in learned forms | 9,939,852 of 9,939,852 (100 %) |
| Distinct samples re-encoded (3,000 per form plus every sample that shows a new operand bit state) | 527,837 exact, 0 refused, 0 wrong |
| Held out (~20 % of each form's samples, learned from the rest) | 105,535: 104,683 exact, 304 refused, 0 wrong |
| Control words decoded and re-encoded | 3,313,284 exact |

Raw outputs: `tables/sm61_corpus_stats.txt`, `tables/sm61_learn_report.txt`.

## What did not work at first

1. **nvdisasm's annotations made forms per label.** `SYNC` lines carry `(*"BRANCH_TARGETS .L_x_…"*)`, so each label
   became its own form with one or two samples; stripped, 24,511 forms became 3,301.
2. **Unused operands were not checked.** An operand with no placed bits (a guard predicate that never changed in a small
   form) was silently dropped: 4,607 held-out encodings were wrong. Now every operand's unplaced bits are checked.
3. **Branch and float forms were unlearnable** until the bundle-start rule for branch targets and the float reading of
   integer-printed immediates were added.
4. **Coincidental placements.** With few samples two value bits can share a pattern (an immediate's bit 2 and its sign
   when the only negative sample was −4; three guard bits when only `PT` and `P0` occurred). Choosing by field
   contiguity and refusing values that separate bits the samples never separated brought the held-out wrong count from
   5, then 1, to 0. A register pattern without `_` (`R17.H0_H0`) also made a register part of a form's name.

## How to rerun

```sh
# in the p106 build image, with the release's llama-server at $BIN
mkdir cubins && (cd cubins && cuobjdump -xelf all "$BIN")
python3 -I p106/tools/sm61/corpus.py cubins corpus 12     # ~45 s on 12 cores
python3 -I p106/tools/sm61/learn.py corpus learn 24       # ~5 s
python3 -I p106/tools/sm61/fields.py learn/model.json.gz  # the field table above
```
