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

Each card gets one VRAM allocation holding its tensors at 256-byte steps, in file order. Miner Llama's own buffers
hold the same tensors in the model code's creation order at 128-byte steps with quantized rows padded to 512 values
(found in the census's parameter blocks, [census.md](census.md)); laying them out that way (LA50) lets the port replay
Miner Llama's launches with one base address per card.

## Upload

Per card, a host staging buffer in two halves (256 KiB each in the test): the CPU copies a chunk of the tensor from
the mapping into one half while the card's copy engine copies the other half to VRAM; a half is refilled only after
the copy that read it released its semaphore, and the push buffer for each half is reused under the same rule. So
host memory holds two halves per card, whatever the model's size, which is what a 4 GB host needs; Miner Llama uses
4 × 64 MiB of pinned staging per card for the same job (the rig logs' `load_all_data` lines).

## Tests (`p106/tests/load/check_load.sh`, in the build image)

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

