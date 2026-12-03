# A card's launch graph: set up once, patched per token

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_graph.asm` gives each card what a CUDA graph gives Miner Llama
(`GGML_CUDA_GRAPHS_FORCE=1`): the kernels of a pass are set up once (each launch descriptor and its constant bank 0 in
VRAM), and per run the host only writes the parameters that change and one `GPPut`. On the fake driver a graph of
all 11 kernels of a real Miner Llama cubin ran three times; every launch carried that run's patched parameter, the
descriptors were the same in every run, each launch was followed by a wait for idle, and every launch asked the card
to reload its constant bank. A graph without the waits, or with the patches skipped, is refused. Which kernels make
up Flash-Next's passes is the census (QUEUES LA03); this is the machinery LA32 fills in.

## How it works

- **Build** (`gp10x_graph_build`): per node (module, kernel, grid, block, dynamic shared memory, parameter template,
  patches), a 2 KiB slot in CPU-mapped VRAM holds the QMD (`gp10x_module_qmd`: registers, barriers, memory, banks
  2–4) and bank 0 (`gp10x_fill_cbuf0`'s driver area, then the template). The QMD sets `CONSTANT_BUFFER_INVALIDATE_0`,
  because patches change bank 0 between runs and the card must not serve it from its constant cache. One push buffer
  holds, per node, the launch (`SEND_PCAS_A`, `SEND_SIGNALING_PCAS_B`) and `WAIT_FOR_IDLE`, so a kernel starts after
  the one before it ends, as on a CUDA stream; at the end, a host semaphore release.
- **Run** (`gp10x_graph_run`): each patch copies 4 or 8 bytes from a host variable (a position, a token count, a
  pointer) into its node's parameters, the release gets the next value, and the push buffer is submitted as it is.
  One run is in flight at a time: the caller waits for the release before the next run.

Waiting for idle after every kernel is the simplest correct order; whether Pascal's dependent QMDs or fewer waits
save time is for the rig (phase 5).

## Tests (`p106/tests/fakerm/check_fakerm.sh`, the graph part)

| Check | Result |
|---|---|
| a graph of the 11 kernels of `llama-server.135` (flash-attention helpers), three runs with the first parameter word patched to 1000, 1001, 1002 | 33 launches, 0 violations |
| each run's launches carry that run's value, in node order | yes |
| the same 11 descriptors in every run | yes |
| each launch followed by `WAIT_FOR_IDLE` before the next | yes |
| every launch asks for bank 0 to be reloaded | yes |
| negative control: no wait between launches | refused |
| negative control: the patches not applied | refused |
| host ISA | 182 instructions, none outside the Kaby Lake Celeron's |

## What a launch costs (2026-12-03, ready for the rig)

`p106/bench/launch_cost.asm` (in the first-light kit) launches a kernel that only exits, one block of 32 threads, N
times from one push buffer (N = 1, 16, 256, 1,024), back to back and with WAIT_FOR_IDLE after each as the graph
orders a stream, then releases one semaphore; it times submission to semaphore, the least of 5 tries, and prints per N
the time and the time a launch, and the slope from 16 to 1,024: what one more launch costs without the submission and
the wait. Miner Llama's decode is about 2,500 launch groups a token, so this number, against what CUDA graphs cost the
fork, says how much a push buffer can save before any kernel changes. Checked on the fake driver
(`bench/check_launch_cost.sh`: 12,970 launches, no violation; its times there are the tracer's).

