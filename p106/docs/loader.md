# Putting Flash-Next's tensors on the nine cards

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_load.asm` places a GGUF model's tensors on the cards as
Miner Llama does and streams their bytes from the memory-mapped shards to VRAM. On nine fake cards
(`p106/tests/load/check_load.sh`) a three-shard model with Flash-Next's tensor names, 48 layers and 149 tensors
(91.9 MB) loads with every tensor on the card llama.cpp's rule gives and every byte read back from VRAM identical to
the file; refilling a staging buffer too early, or the output tensors on the wrong card, each make it fail. With
[gguf_reader.md](gguf_reader.md) and [layer_split.md](layer_split.md) this is LA31 without the real files; LA31r runs
it on the rig with them.

## Placement

From llama.cpp's tensor classes (`src/llama-arch.cpp`, `LLM_TENSOR_INFOS`), checked for Flash-Next's names:

| Tensors | Class | Where |
|---|---|---|
| `blk.<n>.*` | repeating, layer n | the card layer n goes to (`-ts 6,6,6,6,5,6,5,6,3`: 6, 6, 6, 6, 5, 6, 5, 6, 3 layers) |
| `output*` (`output`, `output_hc_norm`, `output_hc_up`, `output_hc_down`, `output_screen`) | output layer | the output layer's card (card 8) |
| `token_embd`, `per_layer_token_embd` (the n-gram table) | input layer | the host, read from the mapped file (llama.cpp keeps the input layer there) |

Each card gets one VRAM allocation laid out as Miner Llama's (LA50, since 2026-12-03 10:20; before, file order at
256-byte steps): the tensors in the order the model code creates them (`load_arch_tensors` in
`src/models/qwen4exp.cpp`: the output layer's four tensors first on its card, then per layer the hyper-connection
mixers, the token mixer, the per-layer embedding block, the router, the experts and the shared expert), each at a
128-byte step, and after a quantized tensor whose rows are not a multiple of 512 values ggml-cuda's padding (512 −
ne0 % 512 values of one row), zeroed by a copy from a block of zeros in the staging area, as ggml-cuda's `init_tensor`
zeroes it. That is the layout the census found on every card ([census.md](census.md)), so the port can replay Miner
Llama's launch parameters with one base address per card. A tensor name the order lacks goes after its layer's known
ones (another output-layer tensor after the four), in file order.

## Upload

Per card, a host staging buffer in two halves (256 KiB each in the test): the CPU copies a chunk of the tensor from
the mapping into one half while the card's copy engine copies the other half to VRAM; a half is refilled only after
the copy that read it released its semaphore, and the push buffer for each half is reused under the same rule. So
host memory holds two halves per card, whatever the model's size, which is what a 4 GB host needs; Miner Llama uses
4 × 64 MiB of pinned staging per card for the same job (the rig logs' `load_all_data` lines).

## Tests (`p106/tests/load/check_load.sh`, in the build image)

**Since LA50 (2026-12-03 10:23):** the test model writes each layer's tensors in another order than the model code
creates them and includes 48 padded tensors (Q2_0 with 640-value rows); `load_test.py` takes every tensor's expected
offset from the census tool's reference (`census_tensors.layout`, the one that matched the real census) and checks
each padding was written by a copy of exactly its size to the byte after its tensor. 197 tensors, every offset equal,
48 paddings zeroed, every byte read back; six negative controls refused: a staging half refilled too early, the
tensors not sorted (file order), no padding, the padding left unwritten, 256-byte steps, the output tensors on card 0.
The kit's load step prints each tensor's offset and the upload's time (`upload <ms> ms`, before the read-back; `-n`
skips the read-back).

**On the rig (2026-12-03 10:24–10:32, rig 2, kit `356eb16c`):** the preset's file (the maker's Swift GSQ-RCO Q2_0)
with the new layout: all 1,222 tensors on the cards at exactly the card and offset of the census's layout
(`tables/flash_next_v5_layout.tsv`, compared line by line), every byte read back equal, in 7:39.88 (460 s), 408.90 s of
user time, peak resident 3,134,704 kB. So the port's weights sit where Miner Llama's do, offset for offset.

| Check | Result |
|---|---|
| a three-shard model written by Miner Llama's gguf-py: 48 layers of Flash-Next-named tensors (F32, Q2_0 of 0.7 to 2.2 MB, so read in chunks, BF16), the two input-layer tensors, three output-layer tensors | loaded on nine fake cards; 149 tensors, 91,916,160 bytes |
| each tensor's card against llama.cpp's rule | all equal (18 tensors on each 6-layer card, 15 on each 5-layer card, 9 on card 8, 2 on the host) |
| each placed tensor read back from VRAM with the copy engine against the file | all bytes equal |
| fake driver violations | 0 |
| negative control: a staging half refilled before its copy is done | refused: 136 tensors differ |
| negative control: the output tensors on card 0 | refused: 3 tensors on the wrong card |
| host ISA | 263 instructions, none outside the Kaby Lake Celeron's |

## Open (LA31r, on the rig)

The Swift files themselves (61.97 GiB in three shards, plus the MTP draft file), the load time against Miner Llama's,
peak host memory within 4 GB, and the n-gram table read from the SSD at run time ([ngram_rows.md](ngram_rows.md)).

## Each card's PCIe bandwidth (2026-12-03, ready for the rig)

The rig's P106s sit on PCIe 1.0 x1 risers (about 250 MB/s each way at best), which bounds how fast the Swift files
reach VRAM and every hop through host memory. `p106/bench/pcie_bw.asm` (in the first-light kit) copies 8 MiB from host
memory to each card's VRAM and back in 1 MiB copy-engine copies, compares the bytes that come back, and prints each
card's MB/s each way; then it submits every card's host-to-VRAM copies together and prints the total, which shows
what the board's links share. A card much slower than the others points at its riser. Checked on the fake driver
with 9 and 3 cards (`bench/check_pcie_bw.sh`: every card's data back right, 24 copies a card, no violation; a shifted
comparison is caught); its times there are the tracer's.

