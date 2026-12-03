// gbnf_oracle.cpp - Miner Llama's grammar parser (src/llama-grammar.cpp at the v5 build's commit, compiled as it is)
// on GBNF texts: per text, "ok <n rules> root <id>" and each rule's elements ("<id>: t:v t:v ..."), or "error". The
// reference for the port's parser (00-engine/kernels/sm61/gp10x_gbnf.asm, LA27).
//   gbnf_oracle <file>...        (no vocabulary: token references only by id, <[...]>)
#include "llama-grammar.h"

#include <cstdio>
#include <fstream>
#include <sstream>

int main(int argc, char ** argv) {
    for (int a = 1; a < argc; a++) {
        std::ifstream f(argv[a], std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        llama_grammar_parser p(nullptr);
        FILE * err = stderr;
        stderr = fopen("/dev/null", "w");            // the parser prints its errors and the whole text there
        const bool ok = p.parse(src.c_str());
        fclose(stderr);
        stderr = err;
        if (!ok || p.rules.empty()) {
            printf("error\n");
            continue;
        }
        const auto it = p.symbol_ids.find("root");
        printf("ok %zu root %ld\n", p.rules.size(), it == p.symbol_ids.end() ? -1L : (long) it->second);
        for (size_t i = 0; i < p.rules.size(); i++) {
            printf("%zu:", i);
            for (const auto & e : p.rules[i]) {
                printf(" %d:%u", (int) e.type, e.value);
            }
            printf("\n");
        }
    }
    return 0;
}
