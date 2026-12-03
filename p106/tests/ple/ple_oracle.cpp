// ple_oracle.cpp - Miner Llama's n-gram rows for one token (llama_ngram_prefetch::token_rows, src/llama-ngram-prefetch.cpp,
// pascal-p106-v5), the reference for 00-engine/kernels/sm61/gp10x_ple.asm. The function body is Miner Llama's (MIT);
// only the hparams type is a minimal stand-in with the same field types. Reads records from stdin (the PLE_* record of
// gp10x_ple.asm, then the token and n_gram - 1 predecessors as int32) and writes (n_gram - 1) * heads int32 rows each.
#include <cstdint>
#include <cstdio>

#define LLAMA_MAX_PLE_NGRAM 8
#define LLAMA_MAX_PLE_HEADS 64
#define LLAMA_TOKEN_NULL -1
typedef int32_t llama_token;
struct llama_hparams {
    uint32_t ple_ngram_size, ple_heads_per_ngram, ple_eos_token_id, pad;
    uint64_t ple_layer_multipliers[LLAMA_MAX_PLE_NGRAM];
    uint32_t ple_head_offsets[LLAMA_MAX_PLE_HEADS];
    uint32_t ple_head_vocab_sizes[LLAMA_MAX_PLE_HEADS];
};

static void token_rows(const llama_hparams & hparams, llama_token tok, const llama_token * prev, int32_t * out) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    int64_t ctx[LLAMA_MAX_PLE_NGRAM];
    ctx[0] = tok;
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[n_prev - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }

    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            out[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

int main() {
    static_assert(sizeof(llama_hparams) == 592, "the PLE_* record");
    llama_hparams hp;
    while (fread(&hp, sizeof hp, 1, stdin) == 1) {
        int32_t tok, prev[LLAMA_MAX_PLE_NGRAM], out[LLAMA_MAX_PLE_HEADS];
        if (fread(&tok, 4, 1, stdin) != 1 || fread(prev, 4, hp.ple_ngram_size - 1, stdin) != hp.ple_ngram_size - 1) return 2;
        token_rows(hp, tok, prev, out);
        fwrite(out, 4, (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram, stdout);
    }
    return 0;
}
