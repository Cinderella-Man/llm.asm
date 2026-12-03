// gbnf_oracle.cpp - Miner Llama's grammar parser (src/llama-grammar.cpp at the v5 build's commit, compiled as it is)
// on GBNF texts: per text, "ok <n rules> root <id>" and each rule's elements ("<id>: t:v t:v ..."), or "error". The
// reference for the port's parser (00-engine/kernels/sm61/gp10x_gbnf.asm, LA27).
//   gbnf_oracle [--init | --stacks] <file>...  (no vocabulary: token references only by id, <[...]>)
// --init: the rules after the fork's start-up up to its first stacks (llama_grammar_init_impl's own steps: the root
// symbol required, the rules copied, llama_grammar_left_factor, llama_grammar_detect_left_recursion), or "error" when
// it refuses the grammar. The fork's source is included whole so that its static functions are called as they are.
// --stacks: also the first stacks, as llama_grammar_init_impl builds them (llama_grammar_advance_stack from each of
// root's alternates), one line each: "s rule:offset ..." from the bottom.
#include "llama-grammar.cpp"

#include <cstdio>
#include <fstream>
#include <sstream>

void llama_log_internal(ggml_log_level, const char *, ...) {}   // the library's logger is not linked in

int main(int argc, char ** argv) {
    int a = 1;
    const bool stacks_too = argc > 1 && std::string(argv[1]) == "--stacks";
    const bool init = stacks_too || (argc > 1 && std::string(argv[1]) == "--init");
    if (init) {
        a++;
    }
    for (; a < argc; a++) {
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
        const llama_grammar_rules * rules = &p.rules;
        llama_grammar_rules vec_rules;
        if (init) {                                     // llama_grammar_init_impl, to just before its first stacks
            if (it == p.symbol_ids.end()) {
                printf("error\n");
                continue;
            }
            vec_rules.resize(p.rules.size());
            for (size_t i = 0; i < p.rules.size(); i++) {
                for (const llama_grammar_element * pos = p.rules[i].data(); pos->type != LLAMA_GRETYPE_END; pos++) {
                    vec_rules[i].push_back(*pos);
                }
                vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
            }
            llama_grammar_left_factor(vec_rules);
            const size_t n = vec_rules.size();
            std::vector<bool> visited(n), in_progress(n), may_be_empty(n);
            bool refused = false;
            try {
                for (size_t i = 0; i < n && !refused; i++) {
                    if (!visited[i] && llama_grammar_detect_left_recursion(vec_rules, i, &visited, &in_progress, &may_be_empty)) {
                        refused = true;
                    }
                }
            } catch (const std::exception &) {
                refused = true;
            }
            if (refused) {
                printf("error\n");
                continue;
            }
            rules = &vec_rules;
        }
        printf("ok %zu root %ld\n", rules->size(), it == p.symbol_ids.end() ? -1L : (long) it->second);
        for (size_t i = 0; i < rules->size(); i++) {
            printf("%zu:", i);
            for (const auto & e : (*rules)[i]) {
                printf(" %d:%u", (int) e.type, e.value);
            }
            printf("\n");
        }
        if (stacks_too) {
            llama_grammar_stacks stacks;
            const llama_grammar_element * pos = (*rules)[it->second].data();
            do {
                llama_grammar_stack stack;
                if (!llama_grammar_is_end_of_sequence(pos)) {
                    stack.push_back(pos);
                }
                llama_grammar_advance_stack(*rules, stack, stacks);
                while (!llama_grammar_is_end_of_sequence(pos)) {
                    pos++;
                }
                if (pos->type == LLAMA_GRETYPE_ALT) {
                    pos++;
                } else {
                    break;
                }
            } while (true);
            for (const auto & st : stacks) {
                printf("s");
                for (const auto * e : st) {
                    for (size_t r = 0; r < rules->size(); r++) {
                        const auto & rr = (*rules)[r];
                        if (e >= rr.data() && e < rr.data() + rr.size()) {
                            printf(" %zu:%zu", r, (size_t) (e - rr.data()));
                            break;
                        }
                    }
                }
                printf("\n");
            }
        }
    }
    return 0;
}
