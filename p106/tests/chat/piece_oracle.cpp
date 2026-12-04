// piece_oracle.cpp - every token of a vocabulary as Miner Llama's server streams it (LA87): libllama of the v5 build,
// llama_token_to_piece(special = false, lstrip 0), as common_token_to_piece calls it for a token the server sends, and
// llama_vocab_is_eog. The reference for gp10x_chat's decoding (gp10x_chat_text.asm, chat_piece and chat_is_eog).
// With --special (LA97): special = true, as the server's text reuse reads the ids (chat_piece_sp).
//   piece_oracle <vocab.gguf> [--special] > pieces.bin
// Out: u32 n, then per token: u8 end-of-generation, u32 length, the bytes (gp10x_chat --pieces writes the same).
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static void quiet(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: piece_oracle <vocab.gguf> [--special] > pieces.bin\n");
        return 2;
    }
    const bool special = argc > 2 && std::string(argv[2]) == "--special";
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
    const uint32_t n = (uint32_t) llama_vocab_n_tokens(vocab);
    fwrite(&n, 4, 1, stdout);
    std::vector<char> buf(256);
    for (uint32_t id = 0; id < n; ++id) {
        int k = llama_token_to_piece(vocab, (llama_token) id, buf.data(), (int32_t) buf.size(), 0, special);
        if (k < 0) {
            buf.resize(-k);
            k = llama_token_to_piece(vocab, (llama_token) id, buf.data(), (int32_t) buf.size(), 0, special);
        }
        const uint8_t eog = llama_vocab_is_eog(vocab, (llama_token) id) ? 1 : 0;
        const uint32_t len = (uint32_t) k;
        fwrite(&eog, 1, 1, stdout);
        fwrite(&len, 4, 1, stdout);
        fwrite(buf.data(), 1, len, stdout);
    }
    llama_model_free(model);
    return 0;
}
