// rng_oracle.cpp - the reference for 00-engine/kernels/sm61/gp10x_rng.asm: libstdc++'s std::mt19937 and
// std::uniform_real_distribution<double>, and Miner Llama's llama_sampler_pos_seed / llama_sampler_pos_uniform
// (src/llama-sampler.cpp, pascal-p106-v5; the two functions' bodies as they are). Reads (u32 seed, u32 count, i32 pos)
// records; writes per record: 8 raw mt19937 outputs, `count` uniform floats from one generator seeded with `seed`
// (llama_sampler_dist's sequential draws), the position seed and the position-keyed uniform.
#include <cstdint>
#include <cstdio>
#include <random>

static uint32_t llama_sampler_pos_seed(uint32_t seed, int32_t pos) {
    uint64_t x = ((uint64_t) seed << 32) ^ (uint64_t) (uint32_t) pos;
    x += 0x9e3779b97f4a7c15ULL;
    x  = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x  = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^=  x >> 31;
    return (uint32_t) (x ^ (x >> 32));
}

static float llama_sampler_pos_uniform(uint32_t seed_cur, int32_t pos) {
    std::mt19937 rng(llama_sampler_pos_seed(seed_cur, pos));
    std::uniform_real_distribution<double> dist(0.0f, 1.0f);
    return (float) dist(rng);
}

int main() {
    uint32_t r[3];
    while (fread(r, 4, 3, stdin) == 3) {
        std::mt19937 raw(r[0]);
        for (int i = 0; i < 8; i++) { uint32_t v = raw(); fwrite(&v, 4, 1, stdout); }
        std::mt19937 rng(r[0]);
        std::uniform_real_distribution<double> dist(0.0f, 1.0f);
        for (uint32_t i = 0; i < r[1]; i++) { float f = (float) dist(rng); fwrite(&f, 4, 1, stdout); }
        uint32_t ps = llama_sampler_pos_seed(r[0], (int32_t) r[2]);
        float pu = llama_sampler_pos_uniform(r[0], (int32_t) r[2]);
        fwrite(&ps, 4, 1, stdout);
        fwrite(&pu, 4, 1, stdout);
    }
    return 0;
}
