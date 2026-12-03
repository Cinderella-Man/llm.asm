// mask_oracle.cpp - Miner Llama's grammar sampler (libllama of the v5 build: llama_sampler_init_grammar, then
// llama_sampler_apply and llama_sampler_accept, as common_sampler drives it) with a model's vocabulary. The reference
// for the port's full-row mask (LA27).
//   mask_oracle <vocab.gguf> --dump <pieces.bin>
//       every token's piece as the grammar sees it (llama_token_to_piece, special = true) and whether it ends a
//       generation: u32 n, then per token u8 end-of-generation, u32 length, the bytes
//   mask_oracle <vocab.gguf> <case>...
//       a case: a GBNF grammar, a line "%%%%", then token ids, one a line. Per step: the mask over the whole
//       vocabulary, "m <step> <refused> <fnv1a of the refused ids in order>"; then the step's token is accepted, or,
//       if the mask refused it, "stop <step>" and the case ends; after an end-of-generation token the case ends.
//       "error" if the grammar does not start.
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: mask_oracle <vocab.gguf> --dump <out> | <case>...\n");
        return 2;
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n = llama_vocab_n_tokens(vocab);
    if (std::string(argv[2]) == "--dump") {
        FILE * f = fopen(argv[3], "wb");
        fwrite(&n, 4, 1, f);
        std::vector<char> buf(4096);
        for (int32_t id = 0; id < n; id++) {
            int k = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, true);
            if (k < 0) {
                buf.resize(-k);
                k = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, true);
            }
            const uint8_t eog = llama_vocab_is_eog(vocab, id) ? 1 : 0;
            const uint32_t len = (uint32_t) k;
            fwrite(&eog, 1, 1, f);
            fwrite(&len, 4, 1, f);
            fwrite(buf.data(), 1, len, f);
        }
        fclose(f);
        return 0;
    }
    std::vector<llama_token_data> data(n);
    for (int a = 2; a < argc; a++) {
        std::ifstream in(argv[a], std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string src = ss.str();
        const size_t cut = src.find("\n%%%%\n");
        const std::string gbnf = src.substr(0, cut);
        std::vector<llama_token> toks;
        if (cut != std::string::npos) {
            std::istringstream lines(src.substr(cut + 6));
            std::string line;
            while (std::getline(lines, line)) {
                if (!line.empty()) {
                    toks.push_back((llama_token) std::stol(line));
                }
            }
        }
        llama_sampler * g = llama_sampler_init_grammar(vocab, gbnf.c_str(), "root");
        if (!g) {
            printf("error\n");
            continue;
        }
        printf("ok\n");
        for (size_t step = 0; step <= toks.size(); step++) {
            for (int32_t id = 0; id < n; id++) {
                data[id] = { id, 0.0f, 0.0f };
            }
            llama_token_data_array cur = { data.data(), (size_t) n, -1, false };
            llama_sampler_apply(g, &cur);
            uint32_t refused = 0, h = 2166136261u;
            for (int32_t id = 0; id < n; id++) {
                if (std::isinf(data[id].logit) && data[id].logit < 0) {
                    refused++;
                    for (int s = 0; s < 4; s++) {
                        h = (h ^ ((uint32_t) id >> (8 * s) & 0xff)) * 16777619u;
                    }
                }
            }
            printf("m %zu %u %u\n", step, refused, h);
            if (step == toks.size()) {
                break;
            }
            const llama_token t = toks[step];
            if (std::isinf(data[t].logit)) {
                printf("stop %zu\n", step);
                break;
            }
            llama_sampler_accept(g, t);
            if (llama_vocab_is_eog(vocab, t)) {
                break;
            }
        }
        llama_sampler_free(g);
    }
    llama_model_free(model);
    return 0;
}
