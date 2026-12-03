# What reading the n-gram table costs (for LA31r and LA32r)

**What (2026-12-03):** `p106/bench/table_reads.asm`, in the first-light kit's model step: times, on the rig, how long
one token's reads of Flash-Next's n-gram table take, the ways the port could do them. Checked here on a test model;
the numbers come from the rig.

## Why

Flash-Next's layer 1 reads 16 rows of a 28.8 GB table per token ([ngram_rows.md](ngram_rows.md)): rows of 160 IQ4_NL
values (90 bytes) at hashed, scattered places in `per_layer_token_embd.weight`. The rig has 4 GB of RAM, so the table
stays on the SSD and almost every row is a fresh 4 KiB page read. Miner Llama maps the table with random-access advice
(`POSIX_MADV_RANDOM`, so no read-ahead around a row) and asks the kernel for a drafted token's pages
(`madvise(MADV_WILLNEED)`, from a helper thread, `LLAMA_DRAFT_PREFETCH=1`) while the cards run, so the reads overlap
the decode. The port has to do the same or better; the bench says what each part costs on the Celeron and its SSD.

## The bench

`table_reads <first shard> [tokens] [verify]` opens the model with the port's GGUF reader, takes the hash constants
from the `qwen4exp.ple.*` keys, computes each token's rows with `gp10x_ple.asm` over a pseudo-random token stream (each
token's context: the two before it), and times per token with `clock_gettime`:

| Method | What it does | Tokens |
|---|---|---|
| rows only | the 16 row numbers (16 64-bit divisions), no memory touched | 0 .. n |
| cold faults | the rows read straight from the mapping: a page fault and an SSD read per new page, synchronous | n .. 2n (never read before) |
| madvise ahead | the rows of the token 4 ahead asked for (one `madvise(MADV_WILLNEED)` a row), then this token's rows read | 2n .. 3n |
| warm | the cold-fault tokens again: their pages in memory | n .. 2n |
| madvise chunks | Miner Llama's own way (`llama_prefetch`, `src/llama-mmap.cpp`): a chunk of 32 tokens' rows as page ranges, sorted by address, touching ones merged, one `madvise(MADV_WILLNEED)` per merged range, a chunk ahead of the tokens being read | 3n .. 4n |

Each line gives the mean, 50th, 90th and 99th percentiles and the maximum in nanoseconds a token. On the rig, "cold
faults" against "madvise ahead" says how much asking ahead hides; "madvise ahead" alone also carries the advice's own
cost (16 system calls a token: about 3.2 µs a token on the build host, where everything is cached; the Celeron's
system calls are slower, [host_costs.md](host_costs.md)). "madvise chunks" does what Miner Llama does, but inline: its
chunk's sorting and advice land on the token at each chunk's start (the 99th percentile), where Miner Llama runs them
on a helper thread, so its mean shows the work and its median what the reading thread sees. "verify" checks every row read against a test table whose rows begin with their own number.

## Checks here (`p106/bench/check_table_reads.sh`)

| Check | Result |
|---|---|
| a test model by Miner Llama's gguf-py: Flash-Next's ple keys (n-gram 3, 8 heads an n-gram, its EOS, 64-bit multipliers) and a 34,479-row IQ4_NL table, each row starting with its number; 2,000 tokens a method | every row read the right one (128,000 of 128,000) |
| the same under qemu with the rig's CPU model (300 tokens) | 19,200 of 19,200 |
| control: the table shifted by one row | caught (0 of 12,800, exit 2) |
| host ISA | 607 instructions, none outside the Kaby Lake Celeron's |

On the rig: `MODEL=<first Swift shard> ./first_light.sh` runs it after the model load (or `./table_reads <shard> 2000`
alone). It touches no card and only reads the file.
