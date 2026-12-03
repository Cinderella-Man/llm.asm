// tok_oracle.cpp - Miner Llama's tokenizer (libllama of the v5 build, vocabulary only) on records from stdin: u32 length
// and the text; out per record: u32 count and the token ids. Special tokens are parsed (as the server tokenizes a
// rendered prompt) and none is added. The reference for the port's tokenizer with Flash-Next's own vocabulary (LA44).
//   tok_oracle <vocabulary-only gguf> < records > ids
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static void quiet(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: tok_oracle <vocab.gguf> < records\n");
        return 2;
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    uint32_t n;
    std::vector<char> text;
    std::vector<llama_token> ids;
    while (fread(&n, 4, 1, stdin) == 1) {
        text.resize(n);
        if (n && fread(text.data(), 1, n, stdin) != n) {
            return 1;
        }
        ids.resize(n + 16);
        int k = llama_tokenize(vocab, text.data(), (int32_t) n, ids.data(), (int32_t) ids.size(), false, true);
        if (k < 0) {
            ids.resize(-k);
            k = llama_tokenize(vocab, text.data(), (int32_t) n, ids.data(), (int32_t) ids.size(), false, true);
        }
        const uint32_t c = (uint32_t) k;
        fwrite(&c, 4, 1, stdout);
        fwrite(ids.data(), 4, c, stdout);
    }
    llama_model_free(model);
    return 0;
}
