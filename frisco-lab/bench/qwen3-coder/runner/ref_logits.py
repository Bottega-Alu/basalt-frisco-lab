"""Riferimento BF16 su CPU di Qwen3-Coder-30B-A3B-Instruct (transformers) -> fixture di logits per la parità di un motore.

Uso (refvenv di .work/gemma4, sempre con -I):
  python -I ref_logits.py --model DIR --out OUT_DIR [--mode smoke|full] [--tokens N] [--top K] [--threads T]
  DIR si può dare anche con l'env QWEN3_CODER_DIR. Nessun path di default.

Modi:
  smoke  3 fixture brevi (chat, tools, coding), 4 token: verifica che tutto il percorso funzioni, fail-fast.
  full   6 fixture (anche tool result multi-turn, bugfix, chat lunga), 64 token.

Preflight (fail-fast, prima di caricare i pesi; exit 2):
  config.json con architettura Qwen3MoeForCausalLM (o --allow-arch), tokenizer e chat template presenti,
  tutti gli shard .safetensors dell'index presenti, RAM disponibile >= pesi * --ram-factor (o --skip-ram-check).

Per ogni fixture, OUT_DIR/<name>.npz (stesso schema di .work/gemma4/ref, letto da engine_gate.py):
  prompt_ids, gen_ids (greedy), top_ids / top_logits [steps, K] (logit finali fp32), lse [steps] (logsumexp, per i
  logprob), prompt_top_ids / prompt_top_logits [prompt_len, K] (teacher forcing sul prompt, per la parità del prefill)
OUT_DIR/summary.json: versioni, sha256 di config/tokenizer/template, revisione, testo generato, tempi, controlli.
Controlli dopo ogni fixture (exit 3): logit finiti, gen non vuoto, il primo token generato è il top-1 del forward
  sull'ultima posizione del prompt (a meno di un pareggio bf16, tolleranza 0,05); lo scarto max fra i due va nel summary.
Verifica degli output: check_fixtures.py MODEL_DIR OUT_DIR [OUT_DIR_2] (schema, argmax con pareggi, identità fra run).
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_files", "description": "Search the repository for a regex and return matching lines.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
]

FIXTURES = {
    "chat": {"messages": [{"role": "user", "content": "Ciao! In tre frasi: cos'è una cache LRU e quando conviene usarla?"}]},
    "tools": {"tools": TOOLS, "messages": [
        {"role": "system", "content": "You are a helpful assistant. Use the tools when they help."},
        {"role": "user", "content": "What's the weather in Milan right now, in celsius?"}]},
    "coding": {"messages": [{"role": "user", "content":
        "Write a Python function `merge_intervals(xs: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges "
        "overlapping closed intervals. Only code."}]},
    # full only
    "tools_result": {"full": True, "tools": TOOLS, "messages": [
        {"role": "user", "content": "Find where `parse_duration` is defined in src/."},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "search_files", "arguments": {"pattern": "def parse_duration", "path": "src/"}}}]},
        {"role": "tool", "content": "src/util/time.py:42:def parse_duration(s: str) -> float:"},
    ]},
    "bugfix": {"full": True, "messages": [{"role": "user", "content":
        "This function should return the n-th Fibonacci number but is wrong for n=0. Fix it and explain in one line.\n\n"
        "```python\ndef fib(n):\n    a, b = 1, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return a\n```"}]},
    "chat_long": {"full": True, "messages": [
        {"role": "system", "content": "You are a senior C++ reviewer. Be concise."},
        {"role": "user", "content": "What does std::move actually do?"},
        {"role": "assistant", "content": "It is a cast to an rvalue reference; it moves nothing by itself."},
        {"role": "user", "content": "So when does the move really happen, and what state is the source left in?"}]},
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fail(code, msg):
    print(f"FAIL: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def preflight(a, model_dir):
    """Everything that can be checked without the weights. Returns (weight_bytes, info)."""
    cfg_p = model_dir / "config.json"
    if not cfg_p.is_file():
        fail(2, f"config.json missing in {model_dir}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    arch = (cfg.get("architectures") or ["?"])[0]
    if arch != "Qwen3MoeForCausalLM" and not a.allow_arch:
        fail(2, f"architecture {arch}, expected Qwen3MoeForCausalLM (--allow-arch to override)")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        if not (model_dir / f).is_file():
            fail(2, f"{f} missing in {model_dir}")
    tmpl = model_dir / "chat_template.jinja"
    if not tmpl.is_file() and "chat_template" not in json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8")):
        fail(2, "no chat template (chat_template.jinja or tokenizer_config.json)")
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        shards = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    missing = [s for s in shards if not (model_dir / s).is_file()]
    if missing:
        fail(2, f"{len(missing)}/{len(shards)} weight shards missing, first: {missing[0]}")
    wbytes = sum((model_dir / s).stat().st_size for s in shards)
    import psutil
    avail = psutil.virtual_memory().available
    need = int(wbytes * a.ram_factor)
    print(f"preflight: {arch}, {len(shards)} shards, weights {wbytes / 2**30:.2f} GiB, RAM available "
          f"{avail / 2**30:.1f} GiB, needed {need / 2**30:.1f} GiB (x{a.ram_factor})", flush=True)
    if avail < need and not a.skip_ram_check:
        fail(2, f"not enough RAM: {avail / 2**30:.1f} GiB available < {need / 2**30:.1f} GiB (free RAM or --skip-ram-check)")
    info = {"architecture": arch, "shards": len(shards), "weight_bytes": wbytes, "ram_available": avail,
            "config_sha256": sha256(cfg_p), "tokenizer_sha256": sha256(model_dir / "tokenizer.json"),
            "chat_template_sha256": sha256(tmpl) if tmpl.is_file() else None,
            "num_hidden_layers": cfg.get("num_hidden_layers"), "num_experts": cfg.get("num_experts"),
            "vocab_size": cfg.get("vocab_size")}
    return info


def main():
    for s in (sys.stdout, sys.stderr):      # -I ignores PYTHONIOENCODING; the Windows console is cp1252
        s.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.environ.get("QWEN3_CODER_DIR"), help="model dir (or env QWEN3_CODER_DIR)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--tokens", type=int, help="new tokens per fixture (smoke 4, full 64)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch default)")
    ap.add_argument("--only", help="comma-separated fixture names")
    ap.add_argument("--revision", help="model revision to record (default: the dir name)")
    ap.add_argument("--ram-factor", type=float, default=1.10)
    ap.add_argument("--skip-ram-check", action="store_true")
    ap.add_argument("--allow-arch", action="store_true")
    a = ap.parse_args()
    if not a.model:
        fail(2, "no model dir: pass --model or set QWEN3_CODER_DIR")
    model_dir = pathlib.Path(a.model).resolve()
    if not model_dir.is_dir():
        fail(2, f"model dir not found: {model_dir}")
    tokens = a.tokens or (4 if a.mode == "smoke" else 64)
    names = [n for n, f in FIXTURES.items() if a.mode == "full" or not f.get("full")]
    if a.only:
        want = a.only.split(",")
        bad = [n for n in want if n not in FIXTURES]
        if bad:
            fail(2, f"unknown fixtures {bad}; known {list(FIXTURES)}")
        names = want
    info = preflight(a, model_dir)

    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.threads:
        torch.set_num_threads(a.threads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    if next(model.parameters()).dtype != torch.bfloat16:
        fail(3, f"weights loaded as {next(model.parameters()).dtype}, not bf16")
    load_s = time.time() - t0
    print(f"loaded {type(model).__name__} in {load_s:.1f}s, threads {torch.get_num_threads()}", flush=True)
    summary = {"mode": a.mode, "tokens": tokens, "top": a.top, "model_dir": str(model_dir),
               "revision": a.revision or model_dir.name, "torch": torch.__version__,
               "transformers": transformers.__version__, "python": platform.python_version(),
               "threads": torch.get_num_threads(), "model_class": type(model).__name__, "load_s": round(load_s, 1),
               "preflight": info, "fixtures": {}}
    for name in names:
        fx = FIXTURES[name]
        ids = tok.apply_chat_template(fx["messages"], tools=fx.get("tools"), add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"]
        prompt_text = tok.decode(ids[0], skip_special_tokens=False)
        t = time.time()
        with torch.no_grad():
            fw = model(input_ids=ids, use_cache=False).logits[0].float()          # [prompt_len, vocab]
            # The published generation config penalizes repeated tokens. Fixtures compare raw logits.
            g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=tokens, do_sample=False,
                               repetition_penalty=1.0,
                               temperature=None, top_p=None, top_k=None, output_logits=True,
                               return_dict_in_generate=True)
        gen = g.sequences[0, ids.shape[1]:].numpy()
        logits = torch.stack(g.logits)[:, 0].float()                              # [steps, vocab]
        if not (torch.isfinite(fw).all() and torch.isfinite(logits).all()):
            fail(3, f"{name}: non-finite logits")
        if len(gen) == 0:
            fail(3, f"{name}: nothing generated")
        # the no-cache forward and generate's first step must agree: same top-1 up to an exact bf16 tie
        step0_d = float((fw[-1] - logits[0]).abs().max())
        if float(fw[-1, int(gen[0])]) < float(fw[-1].max()) - 0.05:
            fail(3, f"{name}: first generated {int(gen[0])} is not the forward's top-1 {int(fw[-1].argmax())}")
        top = torch.topk(logits, a.top, dim=-1)
        ptop = torch.topk(fw, a.top, dim=-1)
        np.savez_compressed(out / f"{name}.npz", prompt_ids=ids[0].numpy(), gen_ids=gen,
                            top_ids=top.indices.numpy(), top_logits=top.values.numpy(),
                            lse=torch.logsumexp(logits, -1).numpy(),
                            prompt_top_ids=ptop.indices.numpy(), prompt_top_logits=ptop.values.numpy())
        dt = time.time() - t
        txt = tok.decode(gen, skip_special_tokens=False)
        summary["fixtures"][name] = {"prompt_tokens": int(ids.shape[1]), "gen_tokens": int(len(gen)),
                                     "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
                                     "forward_vs_step0_max_abs": round(step0_d, 5),
                                     "seconds": round(dt, 1), "text": txt}
        print(f"{name}: {ids.shape[1]} prompt tok, {len(gen)} gen tok, {dt:.1f}s  {txt[:120]!r}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK {len(names)} fixtures -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
