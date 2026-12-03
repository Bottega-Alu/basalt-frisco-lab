"""Long-context teacher forcing on real text: for each position t, GEN 1 logprobs=20 on ids[:t]; the true next token
ids[t]: top-1 hit, in top-5, its logprob (-20 when outside the top 20). Aggregated per context band.

Uso:  python tf_long.py run EXE PACK GGUF OUT.json      (from the worktree's bench/gemma4)
      python tf_long.py cmp A.json B.json
"""
import json
import os
import sys
import time

BANDS = [(1500, 2000), (7600, 8100), (15500, 16000)]
DOCS = [0, 40000, 80000]
STEP = 50

if sys.argv[1] == "cmp":
    a = json.load(open(sys.argv[2], encoding="utf-8"))
    b = json.load(open(sys.argv[3], encoding="utf-8"))
    for lo, hi in BANDS:
        for name, r in (("A", a), ("B", b)):
            xs = [x for x in r if lo <= x["t"] < hi]
            n = len(xs)
            print(f"band {lo}-{hi} {name} ({sys.argv[2] if name == 'A' else sys.argv[3]}): n={n} top1 {sum(x['top1'] for x in xs) / n:.3f} "
                  f"top5 {sum(x['top5'] for x in xs) / n:.3f} mean logprob(true) {sum(x['lp'] for x in xs) / n:.4f}")
        same = sum(x["pick"] == y["pick"] for x, y in zip(a, b) if lo <= x["t"] < hi)
        n = sum(1 for x in a if lo <= x["t"] < hi)
        d = [abs(x["lp"] - y["lp"]) for x, y in zip(a, b) if lo <= x["t"] < hi]
        print(f"band {lo}-{hi}: A/B same argmax {same}/{n}; mean |dlogprob(true)| {sum(d) / len(d):.4f}, max {max(d):.4f}")
    sys.exit(0)

sys.path.insert(0, os.getcwd())
from engine_gate import Engine, OUT, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import tokenizer as T  # noqa: E402

exe, pack, gguf, out = sys.argv[2:6]
tok = T.Tokenizer.from_gguf(gguf)
text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted(ROOT.glob("docs/**/*.md")))
ids = tok.encode(text)
eng = Engine(exe, ["--model", pack, "--max-context", "16200"], OUT / "tf-long.err")
res = []
t0 = time.time()
try:
    for off in DOCS:
        doc = [2] + ids[off: off + 16001]
        for lo, hi in BANDS:
            for t in range(lo, hi, STEP):
                _, lps, _ = eng.gen(doc[:t], 1, logprobs=20)
                pick, _, alts = lps[0]
                lp = dict(alts).get(doc[t], -20.0)
                top = [a for a, _ in alts]
                res.append({"off": off, "t": t, "pick": pick, "top1": int(pick == doc[t]), "top5": int(doc[t] in top[:5]), "lp": lp})
        print(f"doc {off}: {time.time() - t0:.0f} s", flush=True)
finally:
    eng.close()
json.dump(res, open(out, "w", encoding="utf-8"))
