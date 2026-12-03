The eight sample grammars here are llama.cpp's own (`grammars/*.gbnf`, MIT licence, at the v5 build's commit);
`flash_next_agent_tools_text.gbnf` is the agent check's tool-call grammar as the chat layer spells it without a
vocabulary (`render_prompt --grammar` with no special tokens). The token-aware one the server builds is
`../../grammar/flash_next_agent_tools.gbnf`.
