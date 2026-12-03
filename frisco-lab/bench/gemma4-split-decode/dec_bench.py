"""Decode speed against context length: real-text prompts (the repo's docs/), greedy, 256 new tokens, 2 reps each.
The A/B is GEMMA4_SPLIT in the environment (0 = one block per head, else the split decode attention), same binary.

Uso:  python dec_bench.py EXE PACK GGUF OUT.json [lens]     (from bench/gemma4 of the worktree)
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from engine_gate import Engine, OUT, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import tokenizer as T  # noqa: E402

exe, pack, gguf, out = sys.argv[1:5]
lens = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [48, 2048, 4096, 8192, 13150, 16000]
NEW, REPS = 256, 2
tok = T.Tokenizer.from_gguf(gguf)
text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted(ROOT.glob("docs/**/*.md")))
ids = tok.encode(text)
split = os.environ.get("GEMMA4_SPLIT", "1")
eng = Engine(exe, ["--model", pack, "--max-context", str(max(lens) + NEW + 64)], OUT / f"dec-bench-split{split}.err")
res = []
try:
    for rep in range(REPS):
        off = 0
        for n in lens:
            p = [2] + ids[off + rep * 7: off + rep * 7 + n - 1]   # a distinct prefix per rep: no reuse
            off += n
            got, _, done = eng.gen(p, NEW)
            f = done.split()
            gen, prompt, pms, dms = int(f[1]), int(f[2]), float(f[3]), float(f[4])
            r = {"split": split, "rep": rep, "ctx": prompt, "gen": gen, "prompt_ms": pms, "decode_ms": dms,
                 "decode_tok_s": round(gen / dms * 1000, 1), "first": got[:16]}
            res.append(r)
            print(f"split={split} rep{rep} ctx {prompt:6d}: decode {r['decode_tok_s']:6.1f} tok/s ({gen} tok)", flush=True)
finally:
    eng.close()
json.dump(res, open(out, "w"), indent=1)
