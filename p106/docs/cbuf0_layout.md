# What compiled sm_61 kernels expect at the start of constant bank 0

Kernels compiled by NVIDIA's tools read their launch geometry and memory windows from the first 0x140 bytes of
constant bank 0, which CUDA's driver fills before every launch; the kernel's own parameters follow at 0x140. NVIDIA
does not document this area. An engine that runs compiled kernels without CUDA must fill it the same way.

**How the layout was found:** small PTX kernels (`p106/kernels_src/cbuf0_probe.ptx`), each storing one special value
(`%ntid`, `%nctaid`, `%dynamic_smem_size`, `%gridid`, `%envreg0`/`1`, a generic pointer to shared or local memory),
compiled by `ptxas -arch=sm_61` (CUDA 12.9); `nvdisasm` shows which `c[0x0][offset]` each one loads.
`p106/tests/cbuf0_test.py` repeats this at test time, so the layout is re-derived from the compiler on every run.

| Offset | Value | Found from |
|---|---|---|
| `0x000` | shared-memory window base, low 32 bits | `cvta.shared` adds it; `isspacep.shared` compares with it |
| `0x004` | local-memory window base, low 32 bits | `cvta.local`: stack pointer + this |
| `0x008`, `0x00c`, `0x010` | block size x, y, z (`%ntid`) | `mov %ntid.*` |
| `0x014`, `0x018`, `0x01c` | grid size x, y, z (`%nctaid`) | `mov %nctaid.*` |
| `0x020` | initial stack pointer (loaded into R1 by every kernel's first instruction) | every kernel |
| `0x028`, `0x02c` | grid id (64-bit `%gridid`) | `mov %gridid` |
| `0x030`, `0x034`, … | environment registers `%envreg0`, `%envreg1`, … | `mov %envreg*` |
| `0x0fc` | dynamic shared memory size | `mov %dynamic_smem_size` |
| `0x100` | shared-memory window base, high 32 bits | `cvta.shared` |
| `0x104` | local-memory window base, high 32 bits | `cvta.local` (carry) |
| `0x140` onward | the kernel's parameters | every kernel |

`%nsmid`, `%nwarpid` and `%total_smem_size` come from special registers, not from this area.

**What Miner Llama's kernels read:** across all 9,939,852 instructions of its sm_61 build, offsets 0x0, 0x4, 0x8, 0xc,
0x10, 0x14, 0x18, 0x1c, 0x20, 0x34, 0x38, 0x104 and 0x10c (distinct instruction texts: 0x14 747, 0x0 396, 0xc 97,
0x18 86, 0x8 62, 0x4 18, 0x1c 9, 0x10c 9, 0x10 3, 0x34 3, 0x38 1, 0x104 1, 0x20 1). All but `0x10c` are in the
table; `0x10c` (compared against a loop counter in 9 places) is not identified yet and is checked when its kernels
are imported for Flash-Next.

`gp10x_fill_cbuf0` (in `gp10x_launch.asm`) writes the table's values for one launch: the windows that
`gp10x_push_compute_init` sets (shared `0xfe000000`, local `0xff000000`, high halves zero), the block and grid sizes,
and the stack pointer.
