#!/usr/bin/env python3
"""A census reply's generated text as tok_oracle records (LA84): u32 length and the bytes, one record a candidate for
what the server stripped. The prompt ends in "<think>\\n", so the reply is the reasoning, then, if the model closed it,
a joint holding "</think>" and the answer; a reply that stopped ends with the end-of-turn token. reply_tokens.py keeps
the first candidate whose ids pass.

  reply_records.py <run folder (reply.json of run_census.sh)> <records out>
"""
import json
import struct
import sys

JOINTS = ["\n</think>\n\n", "</think>\n\n", "\n</think>\n", "</think>\n", "\n</think>", "</think>"]


def main():
    run, out = sys.argv[1], sys.argv[2]
    m = json.load(open(run + "/reply.json"))["choices"][0]
    reasoning, content = m["message"]["reasoning_content"], m["message"].get("content") or ""
    end = "<|im_end|>" if m["finish_reason"] == "stop" else ""
    if content or end:
        cands = [reasoning + j + content + end for j in JOINTS]
    else:
        cands = [reasoning, reasoning + "\n", reasoning + "\n\n"]
    with open(out, "wb") as fo:
        for c in cands:
            b = c.encode()
            fo.write(struct.pack("<I", len(b)) + b)
    print(run, m["finish_reason"], len(cands), "candidates")


if __name__ == "__main__":
    main()
