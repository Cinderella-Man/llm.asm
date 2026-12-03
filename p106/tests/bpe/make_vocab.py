#!/usr/bin/env python3
"""A vocabulary-only GGUF for upstream's tokenizer from one of llama.cpp's test vocabularies: the tokens, merges and
token types, plus <think> and </think> at the end if missing (upstream's tokenizer_init looks them up; ids past the
vocabulary's own never take part in a merge).

  GGUFPY=<gguf-py> make_vocab.py <ggml-vocab-*.gguf> <out.gguf> [--qwen35-added [--keep-pad-types]]

--qwen35-added appends the added tokens of Qwen3.5's tokenizer that the test vocabulary lacks (control tokens for the
vision and box markers, user-defined ones for tool calls, tool responses, fill-in-the-middle and thinking), so that
the special-token split can be tested; it also types the vocabulary's "[PAD<n>]" filler entries UNUSED (5), as the
fork's converter does today (conversion/base.py), where this older test file has them user-defined.
"""
import os
import struct
import sys
import types

sys.modules.setdefault("yaml", types.ModuleType("yaml"))   # gguf-py imports it for model cards only
sys.path.insert(0, os.environ["GGUFPY"])
import gguf  # noqa: E402


# Qwen3.5's added tokens past the Qwen2 test vocabulary: 3 = control, 4 = user-defined (as gguf-py converts them)
QWEN35_ADDED = [(t.encode(), 3) for t in (
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")] + \
    [(t.encode(), 4) for t in (
    "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>")]


def field(r, name):
    f = r.fields[name]
    return [f.parts[i] for i in f.data]


def main():
    r = gguf.GGUFReader(sys.argv[1])
    toks = [bytes(x) for x in field(r, "tokenizer.ggml.tokens")]
    merges = [bytes(x) for x in field(r, "tokenizer.ggml.merges")]
    types = [int(x[0]) for x in field(r, "tokenizer.ggml.token_type")]
    extras = [(b"<think>", 3), (b"</think>", 3)]
    if "--qwen35-added" in sys.argv:
        extras = QWEN35_ADDED
        if "--keep-pad-types" not in sys.argv:
            types = [5 if t.startswith(b"[PAD") and k == 4 else k for t, k in zip(toks, types)]
    for extra, kind in extras:
        if extra not in toks:
            toks.append(extra)
            types.append(kind)
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 3))

    def key(k):
        out.extend(struct.pack("<Q", len(k)) + k)

    def strings(k, xs):
        key(k)
        out.extend(struct.pack("<IIQ", 9, 8, len(xs)))
        for x in xs:
            out.extend(struct.pack("<Q", len(x)) + x)

    strings(b"tokenizer.ggml.tokens", toks)
    strings(b"tokenizer.ggml.merges", merges)
    key(b"tokenizer.ggml.token_type")
    out.extend(struct.pack("<IIQ", 9, 5, len(types)) + struct.pack(f"<{len(types)}i", *types))
    open(sys.argv[2], "wb").write(out)
    print(f"{len(toks)} tokens, {len(merges)} merges")


if __name__ == "__main__":
    main()
