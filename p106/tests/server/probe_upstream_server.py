#!/usr/bin/env python3
"""What upstream's HTTP server (00-engine/runtime/http-server, run with its mock engine) accepts of the requests the
agent check sends: one synthetic request per field or shape, and growing message sizes. A record of the gaps the
port's server has to close (QUEUES LA42), not a pass/fail check: every line says accepted (HTTP 200) or refused.

  probe_upstream_server.py <asm-llm-server binary> [port]
"""
import http.client
import json
import subprocess
import sys
import time

binary = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18081
p = subprocess.Popen([binary, "--mock", "--model", "m", "--template", "qwen3", "--host", "127.0.0.1", "--port", str(port)],
                     stderr=subprocess.PIPE, stdout=subprocess.PIPE)
time.sleep(1.0)


def post(b):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("POST", "/v1/chat/completions", body=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        return r.status
    except Exception as e:
        return f"connection error ({type(e).__name__})"


base = {"model": "m", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64, "stream": False}
call = {"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}
tool = {"type": "function", "function": {"name": "bash", "description": "Run a command",
                                         "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
tests = [
    ("a minimal chat request", base),
    ("temperature 1, top_p 0.95, top_k 20, min_p 0 (the preset's sampling)", dict(base, temperature=1, top_p=0.95, top_k=20, min_p=0)),
    ("stream with include_usage", dict(base, stream=True, stream_options={"include_usage": True})),
    ("max_tokens 2048", dict(base, max_tokens=2048)),
    ("max_tokens 32768 (the agent check's)", dict(base, max_tokens=32768)),
    ("a system message", dict(base, messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])),
    ("an assistant turn with reasoning_content", dict(base, messages=[{"role": "user", "content": "U"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"}, {"role": "user", "content": "U2"}])),
    ("an empty tools list", dict(base, tools=[])),
    ("a tools list with one function", dict(base, tools=[tool])),
    ("an assistant turn with tool_calls", dict(base, messages=[{"role": "user", "content": "U"},
        {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "user", "content": "U2"}])),
    ("a tool result (role tool, tool_call_id)", dict(base, messages=[{"role": "user", "content": "U"},
        {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "1", "content": "r"}])),
]
for name, b in tests:
    st = post(b)
    print(f"{'accepted' if st == 200 else 'refused '} {name}" + ("" if st == 200 else f" (HTTP {st})"))
# what reaches the prompt: the mock engine echoes the rendered prompt as the reply
def echo(b):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/v1/chat/completions", body=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(c.getresponse().read())["choices"][0]["message"]["content"]


marked = dict(base, max_tokens=2048, tools=[dict(tool, function=dict(tool["function"], name="tool_def_x1"))],
              messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                        {"role": "assistant", "content": "", "reasoning_content": "reason_x2",
                         "tool_calls": [dict(call, function=dict(call["function"], name="tool_call_x3"))]},
                        {"role": "user", "content": "U2"}])
prompt = echo(marked)
for what, mark in (("the tool definitions", "tool_def_x1"), ("a past turn's tool call", "tool_call_x3"),
                   ("a past turn's reasoning", "reason_x2")):
    print(f"{'in' if mark in prompt else 'NOT in'} the prompt: {what}")
print("the prompt ends with: " + repr(prompt[-40:]))
for n in (16384, 32768, 49152, 65536, 131072):
    st = post(dict(base, messages=[{"role": "user", "content": "x" * n}]))
    print(f"{'accepted' if st == 200 else 'refused '} a message of {n} bytes" + ("" if st == 200 else f" ({st})"))
p.terminate()
try:
    p.wait(timeout=3)
except Exception:
    p.kill()
