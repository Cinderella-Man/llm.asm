# llm.asm on NVIDIA P106 mining rigs (Pascal, sm_61)

A port of llm.asm's GPU engine (`00-engine`) to the Manli M-P106L9-N6G mining rig: nine NVIDIA P106-090 6 GB cards
(Pascal, compute capability 6.1) on PCIe 1.0 x1 links, an Intel Celeron 3865U with no AVX, and 4 GB of RAM. The model
is Qwen3.8-Flash-Next (UkisAI's Swift-1.5 GSQ-RCO Q2_0 GGUF with its MTP draft) across all nine cards, the model these
rigs already run with [Miner Llama](https://github.com/Cinderella-Man/llms-on-crypto-mining-rigs), a llama.cpp fork
tuned for them.

This folder holds the port's tools, notes and logs. Engine code goes where upstream's
[`00-engine/PORTING_GPU.md`](../00-engine/PORTING_GPU.md) puts a new GPU family (a target file, driver functions,
`kernels/sm61/`), so upstream's changes merge cleanly.

## Status

| Step | State | Log |
|---|---|---|
| Build and check image (`docker/`), ISA probe, upstream checks | done 2026-12-02 | [docs/log.md](docs/log.md) |
| Driver ABI, 580.178.04 against 610.43.02 (`tools/abi_oracle.py`, `nvrm/nvrm_consts_r580.inc`) | done 2026-12-02 | [docs/driver_abi_580.md](docs/driver_abi_580.md) |
| Pascal machine code: corpus of Miner Llama's sm_61 kernels and a learned encoder (`tools/sm61/`) | done 2026-12-02 | [docs/sm61_encoding.md](docs/sm61_encoding.md) |
| Compiled kernels imported as NASM source, rebuilt byte for byte (`tools/sm61/import_cubin.py`, `00-engine/kernels/sm61/sass_sm61_forms.inc`) | done 2026-12-02 | [docs/sm61_import.md](docs/sm61_import.md) |
| The engine's host code on the rig's Celeron (no AVX): `qwen35` host, server, CLI, maths, GGUF loader (`tests/check_host_kbl.sh`) | done 2026-12-02 | [docs/host_kbl.md](docs/host_kbl.md) |
| Pascal launch layer: QMD 2.1, compute setup, launch, semaphores, GPFIFO, constant bank 0, smoke kernel (`tests/check_launch.sh`) | done 2026-12-02; on rig 2 2026-12-03 | [docs/launch_gp10x.md](docs/launch_gp10x.md) |
| Flash-Next's graph specification (dimensions, blocks, operations, CUDA sources) | done 2026-12-02 | [docs/flash_next_graph.md](docs/flash_next_graph.md) |
| Hazard checker for hand-scheduled sm_61 code, rules learned from the compiler's, dual issue included (`tools/sm61/sched.py`, `tools/sm61/dual.py`) | done 2026-12-03 | [docs/sm61_hazards.md](docs/sm61_hazards.md) |
| Every compiled kernel's launch needs (registers, barriers, memory, constant banks, parameters, globals), read from the cubins, and its parameters by type (`tools/sm61/kernel_meta.py`, `kernel_params.py`) | done 2026-12-03 | [docs/kernel_meta.md](docs/kernel_meta.md) |
| Module loader: compiled kernels as module images, loaded per card with global data and relocated banks; launches with banks 0, 2, 3, 4 (`tools/sm61/gen_module.py`, `00-engine/kernels/sm61/gp10x_module.asm`) | done 2026-12-03 on a fake driver | [docs/module_loader.md](docs/module_loader.md) |
| Putting the tensors on the cards: placement by layer, Miner Llama's exact buffer layout, streamed upload through double-buffered staging (`00-engine/kernels/sm61/gp10x_load.asm`) | done 2026-12-03 on rig 2: the v5 preset's file, every tensor at Miner Llama's offset and read back equal | [docs/loader.md](docs/loader.md) |
| Reading the Swift GGUF: shards, metadata, tensor table, the fork's types (`00-engine/kernels/sm61/gguf_p106.asm`) | done 2026-12-03 on gguf-py's files | [docs/gguf_reader.md](docs/gguf_reader.md) |
| How a call's tokens are split into micro-batches (the v5 taper), as Miner Llama splits them (`00-engine/kernels/sm61/gp10x_taper.asm`) | done 2026-12-03 | [docs/ubatch_taper.md](docs/ubatch_taper.md) |
| The sampler's random draws, bit for bit with Miner Llama's (`00-engine/kernels/sm61/gp10x_rng.asm`) | done 2026-12-03 | [docs/sampler_draws.md](docs/sampler_draws.md) |
| glibc's `expf` as the rig computes it, for the host samplers' softmax (`00-engine/kernels/sm61/gp10x_expf.asm`) | done 2026-12-03 on every float | [docs/host_expf.md](docs/host_expf.md) |
| The speculative step's host part: the draft's sampler, the verifier's accept and reject draws, their seeds (`00-engine/kernels/sm61/gp10x_spec.asm`) | done 2026-12-03 | [docs/spec_draws.md](docs/spec_draws.md) |
| The tokenizer: the text split for Flash-Next's `qwen35` pre-tokenizer identical to Miner Llama's (character classes from its own Unicode tables: `00-engine/kernels/sm61/qwen35_unicode/unicode.inc`), the BPE merges against llama.cpp's own test | done 2026-12-03 (Flash-Next's own vocabulary on the rig) | [docs/pretokenizer.md](docs/pretokenizer.md) |
| Instruction timings on the card: fixed latencies by correctness, variable-latency instructions and loads by the clock, each pipe's throughput with many warps (LA23; `tools/sm61/gen_timing.py`, `bench/sm61_timing.asm`, `sm61_vtiming.asm`, `sm61_throughput.asm`) | measured on rig 2 2026-12-03 ([first_light.md](docs/first_light.md)) | [docs/instruction_timing.md](docs/instruction_timing.md) |
| The host's own costs on the Celeron, ready to run on the rig (LA14; `bench/host_costs.asm`) | built 2026-12-03 (rig numbers to come) | [docs/host_costs.md](docs/host_costs.md) |
| What reading the n-gram table's rows from the SSD costs, ready to run on the rig (`bench/table_reads.asm`) | built 2026-12-03 (rig numbers to come) | [docs/table_reads.md](docs/table_reads.md) |
| What one kernel launch costs when a push buffer replays a list of them (`bench/launch_cost.asm`) | measured on rig 2 2026-12-03: 5.5 µs a launch back to back | [docs/launch_graph.md](docs/launch_graph.md) |
| Each card's PCIe bandwidth through its copy engine (`bench/pcie_bw.asm`) | measured on rig 2 2026-12-03: 188 MB/s to a card, 212 back | [docs/loader.md](docs/loader.md) |
| The n-gram table rows each token reads (the host's share of layer 1) (`00-engine/kernels/sm61/gp10x_ple.asm`) | done 2026-12-03 | [docs/ngram_rows.md](docs/ngram_rows.md) |
| Which card each layer goes to: llama.cpp's `-ts` split, bit for bit (`00-engine/kernels/sm61/gp10x_split.asm`) | done 2026-12-03 | [docs/layer_split.md](docs/layer_split.md) |
| The hop between cards: CPU-relayed and CPU-free (a shared host buffer and a semaphore, `gpu_share`, `gp10x_push_copy`) | done 2026-12-03; on rig 2 the hop alone takes 110 µs at one token and 323 µs at four (Miner Llama v5: 126.7 and 336.9) | [docs/hops.md](docs/hops.md) |
| A card's launch graph: descriptors built once, parameters patched per run, one push buffer (`00-engine/kernels/sm61/gp10x_graph.asm`) | done 2026-12-03 on a fake driver | [docs/launch_graph.md](docs/launch_graph.md) |
| Pascal driver layer: objects, memory, channels, USERD, submission, up to 12 cards in one process (`00-engine/kernels/sm61/nvrm_gp10x.asm`, `tests/fakerm/`) | done 2026-12-03; on rigs 1 and 2 with nine cards | [docs/driver_gp10x.md](docs/driver_gp10x.md) |
| Miner Llama v5's launch census: every launch, its parameter block and every allocation, each pointer named by tensor or buffer, a pass as a replay table (`tools/launch_census/`) | done 2026-12-03 on rig 1 | [docs/census.md](docs/census.md) |
| Miner Llama's own kernels launched by the port from the census's parameter blocks, against the CPU (`tests/fakerm/gp10x_replay_test.asm`, `gp10x_replay_mmv_test.asm`) | 34 kernel instances, 2,011 of a verify pass's 2,690 launches (the MoE's Q2_0 expert products and the router's top-k among them), on rig 2, 2026-12-03 | [docs/first_light.md](docs/first_light.md) |
| All of card 0's part of a verify pass (layers 0 to 5, 341 launches) run by the port from a snapshot of Miner Llama's own buffers, every byte compared (`tests/load/gp10x_layer_test.asm`, [docs/layer_replay.md](docs/layer_replay.md)) | all 11 buffers (633.6 MiB) byte for byte Miner Llama's (layer 0 at 13:53, all six layers at 14:08), and cards 1, 2 and 3 likewise, on rig 1, 2026-12-03; the router computed without cuBLAS picks the same experts |
| A whole verify pass on the nine cards (2,605 launches, the hops carried by the port) from Miner Llama's state (`tests/load/gp10x_pass_test.asm`, [docs/layer_replay.md](docs/layer_replay.md)) | every hop and every buffer as Miner Llama's but the order of one sampler list; the same token drawn ("The"), on rig 1, 2026-12-03 |
| A whole reply on the nine cards: the 64-token prompt in 16 passes from Miner Llama's state before it ([docs/prompt_replay.md](docs/prompt_replay.md)), then 23 1-token passes, each fed the token drawn, every input made by the port's own code and the router the port's own (`tests/load/gp10x_reply_test.asm`, [docs/reply.md](docs/reply.md)) | all 24 tokens Miner Llama's ("The user wants a short Python function that adds two numbers. This is simple. I'll provide a concise function and a"), on rig 1, 2026-12-03; the buffers differ in the last bits (the router), no draw near enough a boundary to flip |
| The router in cuBLAS's own summation orders, measured from outside (the profilers refuse mining cards), at every token count up to 512 (four orders), so no byte comes from cuBLAS (`kernels_src/router_sgemm.cu`, `tools/cublas_probe/`, [docs/router_order.md](docs/router_order.md)) | bit for bit cuBLAS's at every count from 1 to 512 on random inputs (134,479,872 outputs) and on Miner Llama's own inputs of passes of 27, 64 and 430 tokens (18 of 18 routers); the whole reply's state and card 8's logits and probabilities bit for bit Miner Llama's, on rig 1, 2026-12-03 |
| The hold and the resume: the reply test saves its state at its setup's end and holds the cards; another process of the same binary makes that state again from a file and the cards alone (BAR1 and the cards' page tables, no driver call) and goes on, its copies on the cards' copy engines through a copy area in card memory since LA81 (`00-engine/kernels/sm61/gp10x_resume.asm`, [docs/resume.md](docs/resume.md)); the step before the reply after a kexec into a system without the driver | under the driver, the resumed process wrote all 24 tokens Miner Llama's, card 8's results bit for bit the run under the driver, on rig 2, 2026-12-04; not yet after the switch; the chat resumed with its copies on the copy engines and its keep-alive: 58.8 and 60.8 ms a token against 58.4 and 62.0 not resumed, rig 1, 2026-12-04 (LA81) |
| The port's own start state: each card's buffers before the prompt made without Miner Llama's memory dump (every buffer zeroed, the pool tables as the server's warm-up leaves them; `00-engine/kernels/sm61/gp10x_fresh.asm`, `tools/launch_census/start_state.py`, the reply test with `FRESH=1`) | done at the desk 2026-12-04: every byte against census r15's dumps on a fake driver, every non-zero byte named and none read by the prompt's first pass before it writes it; the rig run to come | [docs/start_state.md](docs/start_state.md) |
| Our own program after the switch: a flat image the kexec enters instead of a Linux kernel, its own CPU set-up and exception screen, text on the firmware framebuffer, each card set up by itself and its prepared launch run through the doorbell, PASS or FAIL on the screen; its loader and a QEMU bench (`own/`, [docs/own_program.md](docs/own_program.md)) | built 2026-12-04; QEMU shows its screen and exception path; on rig 2 under the driver its card code launched the prepared kernel on 9 of 9 cards, every output as under the driver; **the switch on rig 2: PASS with no Linux** (2026-12-04 12:19). Step 2, the reply test itself run by own.bin from its holder's state through a small system-call layer (`own_layer.asm`), its files handed over in memory: QEMU shows the layer and the end screen; on rig 2 under the driver, hosted, 24 of 24 tokens Miner Llama's; the switch waits for the owner at the console |
| The n-gram table read from the encrypted SSD by our own program: the table's sector map made under Linux with read-only steps (`tools/table_map.py`), a read-only AHCI driver (`own/own_ahci.asm`: IDENTIFY and reads only), AES-XTS as dm-crypt (`own/own_xts.asm`), the layer's preads of the table from a page cache with a token's 16 rows asked for together and the next token's ahead (`own/own_disk.asm`), the key handed over in RAM only ([docs/own_disk.md](docs/own_disk.md)) | built 2026-12-04; AES-XTS byte for byte as Linux's dm-crypt on two test disks; in QEMU on a disk built as the rig's (LUKS2, LVM, ext4) every row read right through NCQ and READ DMA EXT, the drive's own trace showing only reads, controls (a changed row, another disk) failing as they should; the map made on rig 1 read-only (246 extents, all inside the LUKS payload; the n-gram layout the reply build's); the rig tests wait for the owner's OK for the key |
| The keyboard after the switch: an xHCI driver (the controller taken over from the state a kexec leaves, its rings and polled event ring, the USB 2 ports and hubs; anything but a boot keyboard left unconfigured, the USB 3 ports never touched), the HID boot keyboard (US layout, repeat), and a line editor on the framebuffer console whose lines the layer's program reads from its stdin (`own/own_xhci.asm`, `own/own_kbd.asm`) | built 2026-12-04; QEMU: four typed lines echoed by a test program through the layer, with the keyboard on a root port, behind a hub, beside two USB sticks (neither sent a mass-storage request), and with the controller's registers above 4 GiB as on rig 2; rig 2's controller and keyboard read under Linux are within what it handles; the switch waits for the owner at the console | [docs/own_keyboard.md](docs/own_keyboard.md) |
| A super simple network after the switch: an RTL8111/8168 driver (`own/own_r8168.asm`: the chip and its PHY taken over from the state Linux leaves, polled rings) under upstream's NIC seam with upstream's stack unchanged (ARP, IPv4, ICMP, DHCP client, TCP), an address by DHCP or, on a cable with no DHCP server, served to the one laptop that asks, ping, and a console on TCP port 8080 that is the layer's program's stdin and stdout (`own/own_net.asm`) | built 2026-12-04; QEMU (an e1000): a lease from QEMU's network and from a router on a tap (never serving there), serving a laptop on a tap with no server (OFFER without router or DNS after its wait, NAK, ACK, a renewal, stopping when another server appears), ping, the console, and the echo program through the layer, all PASS; on rig 2 hosted under Linux (the chip through VFIO): the real RTL8168E-VL took a lease from the home router, pinged its gateway, answered ping and every console check from another computer: PASS; the switch with the owner's laptop is next | [docs/own_network.md](docs/own_network.md) |
| The chat with no Linux: our own program resumes the chat program itself (`gp10x_chat --resume ... --chat`) from its holder's state through its system-call layer, its stdin and stdout the network console, the n-gram table read from the SSD by our own driver, the first shard's header and all its token rows in RAM; the chat's terminal calls served (`own/own_chat.asm`: `ppoll`, Ctrl-C as the console's dropped connection or a `^C` line, `getrandom`, `dup`); hosted, its console on a local TCP port (`own/own_chat_load.c`) | built 2026-12-04; at the desk and in QEMU the chat's text code through the layer and the network console, its output byte for byte as under Linux; **on rig 2 under the driver, hosted: a three-turn chat token for token Miner Llama's (59, 53, 67 ids), a fourth turn stopped by Ctrl-C**; the switch with the owner at the console is next | [docs/own_program.md](docs/own_program.md) |
| Each card's launch list for any pass shape and position up to 2,047, from 72 templates and 5,968 rules of the pool rows, the cache view, the pass number and the input copy (`00-engine/kernels/sm61/gp10x_lists.asm`, `tools/launch_census/list_rules.py`, [docs/list_rules.md](docs/list_rules.md)) | every pass of censuses r15, r18a, r18b, r18c and r19 within reach (11,547 card-passes) made as recorded, at the desk, 2026-12-04 |
| The MTP draft: Miner Llama's draft recorded with every step's drafts and acceptances (censuses r22a-c, prompts read in calls of 8, `tools/launch_census/census_draft.py`), its passes named; the draft model's file on card 8 at Miner Llama's offsets (`gp10x_load.asm`'s `LD_DRAFT`) | the draft model on rig 1's card 8, 34 of 34 tensors at the census's offsets, read back equal, 2026-12-04; the draft's lists and the step on the cards next ([docs/draft.md](docs/draft.md)) |
| A token's time on the port: a timeline of every pass card by card (TSC stamps, `tools/speed/timeline.py`), then the host side made cheap (launch slots built in host memory and written where they changed, the push buffer after every launch, 2-D copies on the copy engine, the token rows read ahead, the slots written before the first pass) and the cards' boost clock held by a keep-alive block (`kernels_src/keepalive.ptx`), [docs/speed.md](docs/speed.md) | 313 → 52.7 ms a token on rig 2 (r15's message, every token Miner Llama's), against Miner Llama v5's 62.11 in a first request (52.01 later), 2026-12-04 |

**On a card:** the first-light kit ([docs/first_light.md](docs/first_light.md)) passed on rig 2 on 2026-12-03. Next:
replay each launch kind of a verify pass from the census, then one layer, then a whole pass submitted at once.

## How the port works

1. **The CPU only feeds the cards.** The engine's host code is built for SSE2–SSE4.2, because the rig's Celeron has no
   AVX, and checked under `qemu-x86_64 -cpu` with the rig's features ([host_kbl.md](docs/host_kbl.md)). The host's
   own per-token work is Miner Llama's, reproduced exactly: the n-gram table rows each token reads
   ([ngram_rows.md](docs/ngram_rows.md)), the sampler's random draws ([sampler_draws.md](docs/sampler_draws.md)), the
   speculative step's draft sampling and rejection verify ([spec_draws.md](docs/spec_draws.md), with glibc's `expf`
   bit for bit, [host_expf.md](docs/host_expf.md)), how a prompt is cut into micro-batches
   ([ubatch_taper.md](docs/ubatch_taper.md)), and the tokenizer: the text split with Miner Llama's own Unicode
   classes, the merges, special tokens and decoding ([pretokenizer.md](docs/pretokenizer.md)). The prompt itself will
   be checked against the fork's own chat layer ([prompt_oracle.md](docs/prompt_oracle.md)).
2. **The driver layer speaks Pascal to NVIDIA's 580 driver:** channel `0xC06F`, compute `0xC1C0`, copy `0xC1B5`; the
   driver's own USERD mapped per channel and `GPPut` as the kick (there is no doorbell before Volta); one client and
   one UVM address space for up to 12 cards ([driver_gp10x.md](docs/driver_gp10x.md)). Launch descriptors are QMD 2.1
   with every constant bank a compiled kernel reads ([launch_gp10x.md](docs/launch_gp10x.md)).
3. **The kernels are Miner Llama's own sm_61 machine code**, turned into NASM source by a learned sm_61 codec and
   rebuilt byte for byte ([sm61_encoding.md](docs/sm61_encoding.md), [sm61_import.md](docs/sm61_import.md)); a cubin
   becomes a module that is loaded per card with its global tables and relocated constant banks
   ([module_loader.md](docs/module_loader.md)). Kernels changed by hand are checked by a hazard checker whose rules
   are learned from the compiler's schedules, dual issue included ([sm61_hazards.md](docs/sm61_hazards.md)); the
   card's own latencies and throughputs are measured by kernels written with the port's macros
   ([instruction_timing.md](docs/instruction_timing.md)).
4. **The model is placed as Miner Llama places it:** the three Swift shards read without libraries
   ([gguf_reader.md](docs/gguf_reader.md)), each layer on the card llama.cpp's `-ts` split gives
   ([layer_split.md](docs/layer_split.md)), the bytes streamed to VRAM through a small double-buffered staging area
   ([loader.md](docs/loader.md)).
5. **Nine cards by layer split**, the hidden state handed from card to card through a host buffer both cards map,
   ordered by semaphores, with no CPU step ([hops.md](docs/hops.md)).
6. **Tested without a card** on a fake NVIDIA driver and GPU front end built on NVIDIA's own headers, which checks
   every driver call, every method and every launch descriptor, and refuses the mistakes a card would refuse
   (`tests/fakerm/`). The first run on a card is a kit that reports what fails in plain terms and measures what only
   the rig can (instruction timings, the host's costs, the n-gram table's reads from the SSD)
   ([first_light.md](docs/first_light.md)).

## Checking the port without a card

```sh
# in the build image; OGKM: open-gpu-kernel-modules 580.178.04, GGUFPY: Miner Llama's gguf-py, CUBINS: the carved
# sm_61 cubins (docs/sm61_import.md), LISTINGS: their nvdisasm listings
OGKM=... GGUFPY=... CUBINS=... LISTINGS=... LLAMA_SRC=... LLAMA_TREE=... p106/tests/check_all.sh
```

Twenty-six checks, about fifteen minutes on the build host (2026-12-03: all pass): host ISA, the host code on the Celeron,
the importer, the launch layer, the layer split, the n-gram rows, the sampler draws, `expf`, the speculative step, the tokenizer's text split and merges, the micro-batch taper, the host-cost benchmark, the table-read benchmark, the timing kernels, the launch-cost and PCIe benchmarks, the GGUF reader, every kernel's launch needs and parameters, the
fake-driver suite (one, three and nine cards, the hop, compiled kernels, 18 negative controls), the loader, the kit's kernel tests, the
first-light kit, and the hazard checker's baselines (latencies and dual issue).

## Build image

```sh
docker build -t llmasm-p106-build p106/docker
docker run --rm -v "$PWD:/src" llmasm-p106-build make -C 00-engine
```

`RIG_CPU` in the image is the rig's CPU for `qemu-x86_64 -cpu "$RIG_CPU" <binary>`.
