# The sampler's random draws, bit for bit

**Result (2026-12-03):** `00-engine/kernels/sm61/gp10x_rng.asm` makes, on the host, the same random numbers Miner
Llama's sampler hands its cards: for 20,000 seeds and positions its 650,622 values (raw generator outputs, sequential
draws across several regenerations of the state, position seeds, position-keyed draws) are identical to libstdc++'s
`std::mt19937` and `std::uniform_real_distribution<double>` and to Miner Llama's own functions, compiled as they are.

## Why it matters

With `-bs` (the v5 preset) Miner Llama samples on the cards: top-k, softmax, cumulative sum, then the first token
whose cumulative probability passes one uniform random number that the host draws per token
(`llama_sampler_dist_backend_set_input`, `src/llama-sampler.cpp`). The port runs Miner Llama's own compiled kernels;
if it also feeds them the same random numbers, it can pick the same tokens even when sampling at temperature 1.0, so
the agent check's replies can be compared token for token with Miner Llama's, not only greedy decodes.

## The draw (Miner Llama and libstdc++)

- `rnd = float(std::uniform_real_distribution<double>(0, 1)(rng))`, `rng` a `std::mt19937`;
- libstdc++'s `generate_canonical<double, 53>`: two generator outputs, `g1 + g2·2^32` added in double (rounded),
  divided by 2^64, and if that reaches 1, `nextafter(1, 0)`;
- with position keying (`llama_sampler_set_pos`): `rng` is seeded per position with
  `llama_sampler_pos_seed(seed, pos)`, a splitmix64 of `(seed << 32) ^ pos`, and the draw is that generator's first
  (`llama_sampler_pos_uniform`), so a draw depends on the position only, not on how many draws came before.

## Tests (`p106/tests/rng/check_rng.sh`, in the build image)

| Test | Result |
|---|---|
| 20,000 records against `rng_oracle.cpp` (libstdc++ and Miner Llama's two functions): seeds 0, 1, 5489, 0xFFFFFFFE and random; positions 0, 1, -1, 131,071 and random; per record 8 raw outputs, 1 to 2,000 sequential draws, the position seed and the position-keyed draw | 650,622 values identical |
| negative control: the low generator output dropped | refused (first difference at value 159) |
| host ISA | 110 instructions, none outside the Kaby Lake Celeron's |

Still to match for token-for-token sampling: which draws the speculative path takes (`--spec-draft-sampling
probabilistic`: the transactional draws for rejected tokens), and the seed the server uses.
