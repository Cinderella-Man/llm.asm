// gbnf_oracle.cpp - Miner Llama's grammar parser (src/llama-grammar.cpp at the v5 build's commit, compiled as it is)
// on GBNF texts: per text, "ok <n rules> root <id>" and each rule's elements ("<id>: t:v t:v ..."), or "error". The
// reference for the port's parser (00-engine/kernels/sm61/gp10x_gbnf.asm, LA27).
//   gbnf_oracle [--init | --stacks | --accept | --tokens | --partial] <file>...  (no vocabulary: token references only by id, <[...]>)
// --init: the rules after the fork's start-up up to its first stacks (llama_grammar_init_impl's own steps: the root
// symbol required, the rules copied, llama_grammar_left_factor, llama_grammar_detect_left_recursion), or "error" when
// it refuses the grammar. The fork's source is included whole so that its static functions are called as they are.
// --stacks: also the first stacks, as llama_grammar_init_impl builds them (llama_grammar_advance_stack from each of
// root's alternates), one line each: "s rule:offset ..." from the bottom.
// --accept: the file is a grammar, a line "%%%%" and a text in pieces cut at byte 1, each taken by the fork's
// llama_grammar_accept_str in turn (--tokens: lines "<id> <hex text>", each taken by llama_grammar_accept_token,
// the grammar's opaque tokens from llama_grammar_opaque_tokens):
// "ok <stacks> partial <value> <n_remain>" and the stacks, or "reject" when it throws (no stack left).
#include "llama-grammar.cpp"

#include <cstdio>
#include <fstream>
#include <sstream>

void llama_log_internal(ggml_log_level, const char *, ...) {}   // the library's logger is not linked in

int main(int argc, char ** argv) {
    int a = 1;
    const bool tokens = argc > 1 && std::string(argv[1]) == "--tokens";
    const bool partial = argc > 1 && std::string(argv[1]) == "--partial";
    const bool accept = tokens || (argc > 1 && std::string(argv[1]) == "--accept");
    const bool stacks_too = accept || (argc > 1 && std::string(argv[1]) == "--stacks");
    const bool init = stacks_too || partial || (argc > 1 && std::string(argv[1]) == "--init");
    if (init) {
        a++;
    }
    for (; a < argc; a++) {
        std::ifstream f(argv[a], std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string src = ss.str(), input;
        if (accept) {
            const size_t cut = src.find("\n%%%%\n");
            if (cut != std::string::npos) {
                input = src.substr(cut + 6);
                src = src.substr(0, cut);
            }
        }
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
        std::shared_ptr<const llama_grammar_rules> shared;
        if (stacks_too) {                               // moved, as init_impl moves them: the stacks point into them
            shared = std::make_shared<const llama_grammar_rules>(std::move(vec_rules));
            rules = shared.get();
        }
        if (partial) {                                  // llama_grammar_match_partial_char on every class start
            static const llama_partial_utf8 states[] = { {0, -1}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {0x1f, 1}, {0x138, 1},
                {0x7d8, 1}, {0, 2}, {1, 2}, {4, 2}, {0xd, 2}, {0xf, 2}, {0x1f, 2}, {0, 3}, {1, 3}, {4, 3}, {7, 3},
                {0x1e, 2}, {0x3c, 1} };
            printf("ok\n");
            for (size_t r = 0; r < rules->size(); r++) {
                for (size_t e = 0; e < (*rules)[r].size(); e++) {
                    const auto t = (*rules)[r][e].type;
                    if (t != LLAMA_GRETYPE_CHAR && t != LLAMA_GRETYPE_CHAR_NOT && t != LLAMA_GRETYPE_CHAR_ANY) {
                        continue;
                    }
                    printf("p %zu:%zu ", r, e);
                    for (const auto & st : states) {
                        printf("%d", llama_grammar_match_partial_char(&(*rules)[r][e], st) ? 1 : 0);
                    }
                    printf("\n");
                }
            }
            continue;
        }
        llama_grammar_stacks stacks;
        if (stacks_too) {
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
        }
        if (accept) {
            llama_grammar g { nullptr, shared, stacks, {}, false, false, "", {}, {}, {}, llama_grammar_opaque_tokens(*shared) };
            try {                                       // pieces cut at \x01, taken one after another
                std::istringstream lines(input);
                std::string line;
                while (tokens && std::getline(lines, line)) {
                    const size_t sp = line.find(' ');
                    const llama_token id = (llama_token) std::stoul(line.substr(0, sp));
                    std::string piece;
                    for (size_t h = sp + 1; sp != std::string::npos && h + 2 <= line.size(); h += 2) {
                        piece += (char) std::stoi(line.substr(h, 2), nullptr, 16);
                    }
                    llama_grammar_accept_token(g, id, piece);
                }
                size_t at = tokens ? std::string::npos : 0;
                while (at != std::string::npos) {
                    const size_t cut = input.find('\x01', at);
                    llama_grammar_accept_str(g, input.substr(at, cut == std::string::npos ? std::string::npos : cut - at));
                    if (cut == std::string::npos) {
                        break;
                    }
                    at = cut + 1;
                }
            } catch (const std::exception &) {
                printf("reject\n");
                continue;
            }
            stacks = g.stacks;
            printf("ok %zu partial %u %d\n", stacks.size(), g.partial_utf8.value, g.partial_utf8.n_remain);
        } else {
            printf("ok %zu root %ld\n", rules->size(), it == p.symbol_ids.end() ? -1L : (long) it->second);
        }
        for (size_t i = 0; i < rules->size() && !accept; i++) {
            printf("%zu:", i);
            for (const auto & e : (*rules)[i]) {
                printf(" %d:%u", (int) e.type, e.value);
            }
            printf("\n");
        }
        if (stacks_too) {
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
