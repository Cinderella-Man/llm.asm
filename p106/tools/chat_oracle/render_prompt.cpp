// render_prompt.cpp - Miner Llama's prompt for an OpenAI chat-completions request: rendered by the fork's own chat
// layer (common/chat.cpp, common/jinja/, compiled as they are) with the inputs its server builds for the v5 preset
// (--jinja --reasoning-format deepseek, no chat_template_kwargs on the command line), transcribed from
// tools/server/server-common.cpp (oaicompat_chat_params_parse). The reference for the port's prompt renderer (LA42).
//
//   render_prompt <template file> <request.json>...     -> per request: u32 length, then the prompt's bytes
//
// No model is loaded: the template comes from the file (for Flash-Next: its GGUF's tokenizer.chat_template), and
// nothing is tokenized (the session takes no vocabulary).
#include "chat.h"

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

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: render_prompt <template file> <request.json>...\n");
        return 2;
    }
    const auto tmpls = common_chat_templates_init(nullptr, slurp(argv[1]));
    const auto caps  = common_chat_templates_get_caps(tmpls.get());
    for (int a = 2; a < argc; a++) {
        const common_json body = common_json::parse(slurp(argv[a]));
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
        const auto applied = common_chat_templates_apply(tmpls.get(), inputs);
        const std::string prompt = applied.prompt.str();
        const uint32_t n = (uint32_t) prompt.size();
        fwrite(&n, 4, 1, stdout);
        fwrite(prompt.data(), 1, n, stdout);
    }
    return 0;
}
