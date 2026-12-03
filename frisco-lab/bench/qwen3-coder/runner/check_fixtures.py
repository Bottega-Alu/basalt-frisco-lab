"""Check fixture dirs written by ref_logits.py: schema and shapes, optional bit-identity against a second run, and the
rendered prompts of the tool fixtures. Usage: check_fixtures.py MODEL_DIR DIR [DIR2]"""
import json, pathlib, sys
import numpy as np
from transformers import AutoTokenizer
mdir, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
d2 = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(mdir)
keys = ["prompt_ids", "gen_ids", "top_ids", "top_logits", "lse", "prompt_top_ids", "prompt_top_logits"]
ok = True


def argmax_ok(z):
    """the generated token is the top-1, or ties it exactly (bf16 logits: topk and generate may order a tie differently)"""
    gen, ti, tl = z["gen_ids"], z["top_ids"], z["top_logits"]
    pos = [(ti[i] == g).nonzero()[0] for i, g in enumerate(gen)]
    ties = sum(1 for i, g in enumerate(gen) if ti[i, 0] != g)
    good = all(len(p) and tl[i, p[0]] == tl[i, 0] for i, p in enumerate(pos))
    print(f"   ties resolved differently: {ties}")
    return good


for name, fx in s["fixtures"].items():
    z = np.load(d / f"{name}.npz")
    sh = {k: z[k].shape for k in keys}
    P, G, K = len(z["prompt_ids"]), len(z["gen_ids"]), s["top"]
    good = (set(z.files) == set(keys) and sh["top_ids"] == (G, K) and sh["lse"] == (G,) and
            sh["prompt_top_ids"] == (P, K) and P == fx["prompt_tokens"] and G == fx["gen_tokens"] and
            argmax_ok(z) and (z["lse"] >= z["top_logits"][:, 0]).all())
    same = None
    if d2:
        z2 = np.load(d2 / f"{name}.npz")
        same = all(np.array_equal(z[k], z2[k]) for k in keys)
        good = good and same
    ok = ok and good
    print(f"{name}: P={P} G={G} K={K} schema+argmax {'ok' if good else 'FAIL'}" + ("" if same is None else f", identical to run 2: {same}"))
    if name in ("tools", "tools_result"):
        txt = tok.decode(z["prompt_ids"])
        print("   markers:", {m: m in txt for m in ("<tools>", "<function>", "<name>get_weather</name>", "<tool_call>",
                                                 "<function=search_files>", "<tool_response>", "<|im_start|>assistant")})
print("CHECK", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
