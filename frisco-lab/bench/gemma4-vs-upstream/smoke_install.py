"""Smoke after the upstream install: gemma (short, tool call, ~15k prompt, timings summary) and qwen-abliterated."""
import json, pathlib, time, urllib.request
import keyring
KEY = keyring.get_password("basalt", "api-key")
BASE = "http://127.0.0.1:8080"
def call(path, body=None, headers=None, timeout=900):
    h = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 method="POST" if body is not None else "GET", headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)
docs = "".join(p.read_text(encoding="utf-8", errors="ignore")
               for p in sorted(pathlib.Path(r"C:\PROJECTS\basalt\.work\basalt-g4-decode\docs").glob("**/*.md")))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
cases = [("gemma", "short", {"messages": [{"role": "user", "content": "Scrivi una breve storia su un faro, circa 300 parole."}],
                             "max_tokens": 400, "temperature": 0, "reasoning_effort": "none"}, None),
         ("gemma", "tools", {"messages": [{"role": "user", "content": "Che tempo fa a Milano?"}], "tools": tools,
                             "max_tokens": 200, "temperature": 0, "reasoning_effort": "none"}, None),
         ("gemma", "long", {"messages": [{"role": "user", "content": docs[:52000] + "\n\nRiassumi in italiano il documento qui sopra."}],
                            "max_tokens": 256, "temperature": 0, "reasoning_effort": "none"}, {"X-Basalt-Timings": "summary"}),
         ("gemma", "thinking", {"messages": [{"role": "user", "content": "Quanto fa 17*23? Rispondi col numero."}],
                                "max_tokens": 600, "temperature": 0}, None),
         ("qwen-abliterated", "short", {"messages": [{"role": "user", "content": "Ciao, in una frase: cos'è un faro?"}],
                                        "max_tokens": 120, "temperature": 0}, None)]
for model, name, body, hdr in cases:
    t0 = time.time()
    try:
        r = call("/v1/chat/completions", dict(body, model=model), hdr)
    except Exception as e:
        print(f"{model}/{name}: ERROR {e}"); continue
    t = r.get("timings", {}); m = r["choices"][0]["message"]
    print(f"{model}/{name}: prompt {r['usage']['prompt_tokens']} tok, gen {r['usage']['completion_tokens']}, "
          f"decode {t.get('predicted_per_second')} tok/s, prefill {t.get('prompt_per_second')}, finish {r['choices'][0]['finish_reason']}, wall {time.time()-t0:.1f}s")
    if hdr: print("    timings keys:", sorted(t)[:12])
    if m.get("tool_calls"): print("    tool_calls:", json.dumps(m["tool_calls"], ensure_ascii=False)[:200])
    if m.get("reasoning_content"): print("    reasoning:", m["reasoning_content"][:100].replace("\n", " "))
    print("   ", (m.get("content") or "")[:150].replace("\n", " "))
