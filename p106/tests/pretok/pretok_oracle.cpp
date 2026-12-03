// pretok_oracle.cpp - the reference for the Qwen3.5 tokenizer's pre-split (00-engine/kernels/sm86/qwen35-moe/
// host_tokenizer.asm, encode_text): Miner Llama's own unicode_regex_split (src/unicode.cpp of the fork, compiled with
// it) with the expression llama-vocab.cpp gives LLAMA_VOCAB_PRE_TYPE_QWEN35, which Flash-Next's GGUF declares.
// Records on stdin: u32 length, the UTF-8 bytes. Out per record: u32 pieces, then each piece's length in bytes.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "unicode.h"

int main() {
    const std::vector<std::string> qwen35 = {
        // llama-vocab.cpp, case LLAMA_VOCAB_PRE_TYPE_QWEN35 (verbatim)
        "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    };
    // the control: PRETOK_QWEN2=1 splits with Qwen2's expression instead (letter runs without combining marks)
    const std::vector<std::string> qwen2 = {
        "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    };
    const char * ctl = getenv("PRETOK_QWEN2");
    const auto & expr = ctl && *ctl == '1' ? qwen2 : qwen35;
    uint32_t n;
    std::vector<uint32_t> out;
    while (fread(&n, 4, 1, stdin) == 1) {
        std::string text(n, '\0');
        if (n && fread(&text[0], 1, n, stdin) != n) return 2;
        const auto words = unicode_regex_split(text, expr, false);
        out.clear();
        out.push_back((uint32_t) words.size());
        for (const auto & w : words) out.push_back((uint32_t) w.size());
        fwrite(out.data(), 4, out.size(), stdout);
    }
    return 0;
}
