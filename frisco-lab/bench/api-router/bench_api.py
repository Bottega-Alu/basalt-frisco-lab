"""Bench via the router API (same prompts for every model): decode tok/s on a short prompt, prefill on a ~8k prompt.
Client-side streaming timings; the engine's own lines are copied from its engine.log afterwards.
Usage: bench_api.py OUT.json alias [alias ...]   (key from keyring, router at http://127.0.0.1:8080)
Also writes each alias's engine-side medians to basalt_norms.json: the server's fallback reference (serve/norms.py)."""
import json
import pathlib
import statistics
import sys
import time
import urllib.request

import keyring

URL = "http://127.0.0.1:8080"
KEY = keyring.get_password("basalt", "api-key")
CACHE = pathlib.Path.home() / ".cache" / "basalt"
NORMS = pathlib.Path(__file__).resolve().parents[2] / "basalt_norms.json"
PARA = ("La storia delle reti di calcolo distribuite attraversa decenni di ricerca: dai primi sistemi a condivisione "
        "di tempo ai cluster moderni, ogni generazione ha spostato il collo di bottiglia dalla CPU alla memoria e poi "
        "alla rete. Paragrafo {i}: un ingegnere annota latenze, larghezze di banda e costi, e confronta i risultati. ")
SHORT = "Scrivi un racconto di circa 400 parole su un faro abbandonato in Sardegna, in italiano."
LONG_Q = "\n\nRiassumi in 5 punti il testo sopra."


def post(path, body, stream=False, timeout=900):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def run(alias, content, max_tokens):
    body = {"model": alias, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = last = None
    pieces = 0
    usage, timings = {}, {}
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]                 # the engine's own clock
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    pieces += 1
    n = usage.get("completion_tokens") or pieces
    dec = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
    return {"ttft_s": round(first - t0, 3) if first else None, "completion_tokens": n,
            "prompt_tokens": usage.get("prompt_tokens"), "decode_tok_s": round(dec, 1) if dec else None,
            "total_s": round(time.perf_counter() - t0, 2), "timings": timings}


def engine_tail(since):
    logs = [p for p in CACHE.glob("*/engine.log") if p.stat().st_mtime >= since]
    out = []
    for p in logs:
        out += [l for l in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if "basalt serve: prompt" in l or "hit rate" in l or "experts:" in l or "expert cache" in l]
    return out[-30:]


def write_norm(alias, short, long):
    """The engine-side medians of this run, as the server's reference for `alias` until its own history fills."""
    dec = [x["timings"].get("predicted_per_second") for x in short if x.get("timings")]
    pre = [x["timings"].get("prompt_per_second") for x in long if x.get("timings")]
    dec, pre = [v for v in dec if v], [v for v in pre if v]
    if not dec and not pre:
        return
    norms = json.loads(NORMS.read_text(encoding="utf-8")) if NORMS.exists() else {}
    norms[alias] = {"decode_tok_s": statistics.median(dec) if dec else None,
                    "prefill_tok_s": statistics.median(pre) if pre else None,
                    "prefill_prompt_tokens": long[0]["timings"].get("prompt_n") if long[0].get("timings") else None,
                    "measured": time.strftime("%Y-%m-%d %H:%M")}
    NORMS.write_text(json.dumps(norms, indent=1), encoding="utf-8")


def main():
    out_path, aliases = pathlib.Path(sys.argv[1]), sys.argv[2:]
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for alias in aliases:
        since = time.time()
        t = time.perf_counter()
        warm = run(alias, "Ciao, rispondi con una parola.", 8)          # loads the model (router swap)
        load_s = round(time.perf_counter() - t, 1)
        short = [run(alias, f"[{k}] " + SHORT, 400) for k in range(3)]
        long_text = "".join(PARA.format(i=i) for i in range(160))           # ~8k tokens
        long = [run(alias, f"[{k}] " + long_text + LONG_Q, 64) for k in range(2)]
        for x in long:
            x["prefill_tok_s"] = round(x["prompt_tokens"] / x["ttft_s"], 1) if x["prompt_tokens"] and x["ttft_s"] else None
        results[alias] = {"load_s": load_s, "warm": warm, "short": short, "long": long, "engine": engine_tail(since)}
        dec = [x["decode_tok_s"] for x in short if x["decode_tok_s"]]
        pre = [x["prefill_tok_s"] for x in long if x["prefill_tok_s"]]
        print(f"{alias}: load {load_s}s | decode {dec} tok/s | prefill {pre} tok/s "
              f"(prompt {long[0]['prompt_tokens']} tok, ttft {[x['ttft_s'] for x in long]})", flush=True)
        out_path.write_text(json.dumps(results, indent=1))
        write_norm(alias, short, long)
        try:
            post("/unload", {"model": alias}, timeout=60).read()
        except Exception as e:
            print(f"{alias}: unload: {e}", flush=True)


if __name__ == "__main__":
    main()
