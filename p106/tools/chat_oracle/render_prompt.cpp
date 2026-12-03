// render_prompt.cpp - Miner Llama's prompt for an OpenAI chat-completions request: rendered by the fork's own chat
// layer (common/chat.cpp, common/jinja/, compiled as they are) with the inputs its server builds for the v5 preset
// (--jinja --reasoning-format deepseek, no chat_template_kwargs on the command line), transcribed from
// tools/server/server-common.cpp (oaicompat_chat_params_parse). The reference for the port's prompt renderer (LA42).
//
//   render_prompt <template file> <request.json>...     -> per request: u32 length, then the prompt's bytes
//   render_prompt --parse <template file> <request.json> <reply.txt>
//       -> the reply text (what the model generated after the prompt) split as the server splits it, with that
//          request's parser: the OpenAI message (content, reasoning_content, tool_calls) as JSON on one line
//   render_prompt --grammar [--specials <tsv>] <template file> <request.json>...
//       -> per request, one JSON line: what the chat layer hands the sampler (the server's chat session takes these
//          as they are): format, grammar (GBNF), grammar_lazy, grammar_triggers (type, value), preserved_tokens,
//          additional_stops, generation_prompt, thinking tags (LA27). --specials gives the vocabulary's control and
//          user-defined tokens (lines: id, 3 = control or 4 = user-defined, text), which the server's chat layer
//          reads from the model (common_peg_tokens) and builds token-aware grammars from (<[id]> for a token);
//          without it the grammar spells those tokens as text, as with no vocabulary
//
// No model is loaded: the template comes from the file (for Flash-Next: its GGUF's tokenizer.chat_template), and
// nothing is tokenized (the session takes no vocabulary).
#include "chat.h"
#include "peg-parser.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

static std::string slurp(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static common_chat_templates_inputs inputs_of(const common_json & body, const common_json & caps) {
    common_chat_templates_inputs inputs;
    inputs.messages              = common_chat_msgs_parse_oaicompat(body.at("messages"));
    inputs.tools                 = common_chat_tools_parse_oaicompat(body.contains("tools") ? body.at("tools") : common_json::array());
    inputs.tool_choice           = common_chat_tool_choice_parse_oaicompat(body.value("tool_choice", "auto"));
    inputs.use_jinja             = true;
    inputs.parallel_tool_calls   = body.value("parallel_tool_calls", caps.at("supports_parallel_tool_calls").get<bool>());
    inputs.add_generation_prompt = body.value("add_generation_prompt", true);
    inputs.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    if (body.contains("chat_template_kwargs")) {
        for (const auto & [key, val] : body.at("chat_template_kwargs").items()) {
            inputs.chat_template_kwargs[key] = val.dump();
        }
    }
    return inputs;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: render_prompt <template file> <request.json>...\n");
        return 2;
    }
    if (std::string(argv[1]) == "--parse") {
        if (argc < 5) {
            fprintf(stderr, "usage: render_prompt --parse <template file> <request.json> <reply.txt>\n");
            return 2;
        }
        const auto tmpls   = common_chat_templates_init(nullptr, slurp(argv[2]));
        const auto caps    = common_chat_templates_get_caps(tmpls.get());
        auto       applied = common_chat_templates_apply(tmpls.get(), inputs_of(common_json::parse(slurp(argv[3])), caps));
        common_chat_parser_params params(applied);
        params.parser = std::move(applied.parser);
        const common_chat_msg msg = common_chat_parse(common_chat_input(slurp(argv[4])), false, params);
        printf("%s\n", msg.to_json_oaicompat().dump().c_str());
        return 0;
    }
    if (std::string(argv[1]) == "--grammar") {
        int a = 2;
        common_peg_tokens specials;
        if (a + 1 < argc && std::string(argv[a]) == "--specials") {
            std::istringstream lines(slurp(argv[a + 1]));
            std::string line;
            while (std::getline(lines, line)) {
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
                const llama_token id   = (llama_token) std::stol(line.substr(0, t1));
                const int         type = std::stoi(line.substr(t1 + 1, t2 - t1 - 1));
                const std::string text = line.substr(t2 + 1);
                specials.ids.emplace(text, id);
                specials.tokens.emplace(id, common_peg_token{ text, type == 3 ? LLAMA_TOKEN_ATTR_CONTROL : LLAMA_TOKEN_ATTR_USER_DEFINED });
            }
            a += 2;
        }
        const auto tmpls = common_chat_templates_init(nullptr, slurp(argv[a]));
        if (!specials.ids.empty()) {
            common_chat_templates_set_specials(tmpls.get(), specials);
        }
        const auto caps  = common_chat_templates_get_caps(tmpls.get());
        for (a = a + 1; a < argc; a++) {
            const auto applied = common_chat_templates_apply(tmpls.get(), inputs_of(common_json::parse(slurp(argv[a])), caps));
            common_json trig = common_json::array();
            for (const auto & t : applied.grammar_triggers) {
                trig.push_back({ { "type", (int) t.type }, { "value", t.value } });
            }
            const common_json out = {
                { "request", argv[a] },
                { "format", (int) applied.format },
                { "grammar", applied.grammar },
                { "grammar_lazy", applied.grammar_lazy },
                { "grammar_triggers", trig },
                { "preserved_tokens", applied.preserved_tokens },
                { "additional_stops", applied.additional_stops },
                { "generation_prompt", applied.generation_prompt },
                { "supports_thinking", applied.supports_thinking },
                { "thinking_start_tag", applied.thinking_start_tag },
                { "thinking_end_tags", applied.thinking_end_tags },
            };
            printf("%s\n", out.dump().c_str());
        }
        return 0;
    }
    const auto tmpls = common_chat_templates_init(nullptr, slurp(argv[1]));
    const auto caps  = common_chat_templates_get_caps(tmpls.get());
    for (int a = 2; a < argc; a++) {
        const common_json body = common_json::parse(slurp(argv[a]));
        const auto applied = common_chat_templates_apply(tmpls.get(), inputs_of(body, caps));
        const std::string prompt = applied.prompt.str();
        const uint32_t n = (uint32_t) prompt.size();
        fwrite(&n, 4, 1, stdout);
        fwrite(prompt.data(), 1, n, stdout);
    }
    return 0;
}
