# What the Celeron itself costs the engine (QUEUES LA14)

**What (2026-12-03):** `p106/bench/host_costs.asm` measures, with the engine's own kind of code (raw system calls, a
clone/futex worker thread, SSE2), what the rig's CPU spends on the steps the engine takes per token: a system call, a
futex wake, a futex round trip between two threads, and copy and read bandwidth at one and two threads.
`p106/bench/run_host_costs.sh` runs it on the rig at the CPU's energy-performance preference as found and at
`performance`, then puts the preference back. Both are in the first-light kit. The numbers that matter come from the
rig; below are the build host's, to show what the program reports.

## Measures

| Measure | What it stands for in the engine |
|---|---|
| `syscall_getpid` | the floor of any system call (an ioctl, a futex) |
| `futex_wake_nobody_waiting` | a wake the engine issues when the other side is still spinning |
| `futex_pingpong_round_trip` | a sleeping thread woken and answering: two wakes and two switches |
| `copy_rep_movsb_1_thread`, `_2_threads` | staging copies (the loader's, a hop through host memory) |
| `copy_sse2_nontemporal_1_thread` | the same with streaming stores, which skip the cache |
| `read_sse2_1_thread`, `_2_threads` | reading the memory-mapped n-gram rows and weights |
| `tsc_rate` | the time-stamp counter's rate, for later timings in cycles |

A spin on memory a card writes and a write to a card's mapped control page need a card; the first-light kit's runs
take them.

## On the build host (not the rig)

`p106/bench/check_host_costs.sh` builds it, checks it uses only the Celeron's instructions (423 instructions, none
outside), and runs it natively and under `qemu-x86_64 -cpu` with the rig's CPU model; every measure ran both ways
(qemu's bandwidths are its emulation's). Native, on the build host's i7-14700:

| Measure | Value |
|---|---|
| tsc_rate | 2.11 GHz |
| syscall_getpid | 67.88 ns |
| futex_wake_nobody_waiting | 79.77 ns |
| futex_pingpong_round_trip | 2,596.33 ns |
| copy_rep_movsb_1_thread | 6.52 GB/s |
| copy_sse2_nontemporal_1_thread | 10.21 GB/s |
| read_sse2_1_thread | 23.12 GB/s |
| copy_rep_movsb_2_threads | 7.14 GB/s |
| read_sse2_2_threads | 27.48 GB/s |

Found on the way: qemu-user starts a thread only when the clone flags include `CLONE_SYSVSEM`; upstream's thread pool
(`shared/threads.asm`) leaves it out, so under qemu its workers never start (a real kernel does not mind). The
benchmark sets it, and runs on one thread if a clone fails.
