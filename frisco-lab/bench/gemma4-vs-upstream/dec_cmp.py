"""Gemma 4 26B-A4B: our engine+pack against upstream's, same harness. Decode and prefill against context length on real
text (docs/ of our worktree, the same ids for every run), greedy, 256 new tokens, 2 reps, no prefix reuse.

Uso:  python dec_cmp.py TAG EXE PACK OUT.json [lens] [-- ENGINE ARGS]
"""
import json
import sys
from pathlib import Path

W = Path(r"C:\PROJECTS\basalt\.work\basalt-gemma4")
sys.path.insert(0, str(W / "bench" / "gemma4"))
from engine_gate import Engine  # noqa: E402

sys.path.insert(0, str(W / "tools"))
import tokenizer as T  # noqa: E402

argv = sys.argv[1:]
extra = []
if "--" in argv:
    k = argv.index("--")
    argv, extra = argv[:k], argv[k + 1:]
tag, exe, pack, out = argv[:4]
lens = [int(x) for x in argv[4].split(",")] if len(argv) > 4 else [48, 2048, 8192, 16000]
NEW, REPS = 256, 2
tok = T.Tokenizer.from_gguf(r"C:\PROJECTS\basalt\models\src\gemma-4-26B-A4B-it-BF16.gguf")
text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted((W / "docs").glob("**/*.md")))
ids = tok.encode(text)
eng = Engine(exe, ["--model", pack, "--max-context", str(max(lens) + NEW + 64), *extra],
             Path(out).with_suffix(".err"))
res = {"tag": tag, "exe": exe, "pack": pack, "extra": extra, "info": eng.info, "ready": eng.ready, "runs": []}
try:
    for rep in range(REPS):
        off = 0
        for n in lens:
            p = [2] + ids[off + rep * 7: off + rep * 7 + n - 1]
            off += n
            got, _, done = eng.gen(p, NEW)
            f = done.split()
            gen, prompt, pms, dms = int(f[1]), int(f[2]), float(f[3]), float(f[4])
            r = {"rep": rep, "ctx": prompt, "gen": gen, "prompt_ms": pms, "decode_ms": dms,
                 "prefill_tok_s": round(prompt / pms * 1000, 1), "decode_tok_s": round(gen / dms * 1000, 1),
                 "done": done, "first": got[:16]}
            res["runs"].append(r)
            print(f"{tag} rep{rep} ctx {prompt:6d}: prefill {r['prefill_tok_s']:8.1f} tok/s, decode {r['decode_tok_s']:6.1f} "
                  f"tok/s ({gen} tok)", flush=True)
finally:
    eng.close()
json.dump(res, open(out, "w"), indent=1)
