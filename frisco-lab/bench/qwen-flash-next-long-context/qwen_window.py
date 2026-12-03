"""Qwen Flash-Next window benchmark. By default, only assemble and validate fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / ".work/gemma4")]
from serve.engine.modelfile import ModelFile, tokenizer_files
from serve.frontend import ChatTemplate
from tokenizer import Tokenizer
from engine_gate import Engine

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--windows", nargs="+", type=int, default=[65536, 98304, 131072])
ap.add_argument("--kv", nargs="+", choices=["int8","k8v4","q4_0"], default=["int8","k8v4"])
ap.add_argument("--run", action="store_true")
ap.add_argument("--sustained", action="store_true", help="use Basalt documentation and measure two long responses")
ap.add_argument("--restore", help="temporarily unload this idle server alias and restore after the benchmark")
ap.add_argument("--output", type=Path, required=True)
a = ap.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
pack = ROOT / "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt"
exe = ROOT / "bin/basalt.exe"
files = tokenizer_files(ModelFile(str(pack)))
vocab = json.loads(files["vocab.json"])
cfg = json.loads(files["tokenizer.json"])
tok = Tokenizer(sorted(vocab, key=vocab.get), files["merges.txt"].decode().split("\n"),
                json.loads(files["token_type.json"]), pre=cfg["pre"], model=cfg.get("model", "gpt2"))
template = ChatTemplate(files["chat_template.jinja"].decode())
keys = {"ALFA": "J8Q7", "BETA": "R9V4", "GAMMA": "L3W6"}
request = "Copy the reference codes for ALFA, BETA and GAMMA in that order. Answer only with the three codes."
text = template.render([{"role":"user","content":"Records follow.\nBODY_MARKER\n" + request}], enable_thinking=False)
pre, post = [tok.encode(s, parse_special=True) for s in text.split("BODY_MARKER")]
filler = list(map(int,(ROOT / "data/bench/prefill.ids").read_text().splitlines()[1].split(",")))
if not filler:
    raise ValueError("empty filler")
markers = [tok.encode(f"\nReference code for {k}: {v}.\n") for k,v in keys.items()]

if a.sustained:
    request += (" Then write a detailed technical review of the documentation, in at least 650 words. "
                "Discuss configuration, prefill, decode, and memory tradeoffs with concrete examples.")
    text = template.render([{"role": "user", "content": "Records follow.\nBODY_MARKER\n" + request}],
                           enable_thinking=False)
    pre, post = [tok.encode(part, parse_special=True) for part in text.split("BODY_MARKER")]
    documents = "\n\n".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / "docs").rglob("*.md")))
    filler = tok.encode(documents)

def prompt(window):
    headroom = 1600 if a.sustained else 256
    length = window - headroom - len(pre) - len(post) - sum(map(len, markers))
    body = (filler * (1 + length // len(filler)))[:length]
    for pos, marker in reversed(list(zip((0.05,0.5,0.95), markers))):
        index = int(length * pos)
        body[index:index] = marker
    result = pre + body + post
    assert len(result) == window - headroom
    assert all(tok.decode(result).count(v) == 1 for v in keys.values())
    return result

def control(action):
    from gemma64k_live import control as service_control
    return service_control(action, None if action == "status" else a.restore)

def save(name, obj):
    (a.output / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")

def measure(engine, ids, max_new, expected):
    start = time.perf_counter()
    output, _, done = engine.gen(ids, max_new)
    wall = time.perf_counter() - start
    fields = done.split()
    gen, n, pms, dms = map(float, fields[1:5])
    reused = int(fields[8])
    if n != len(ids):
        raise ValueError("unexpected actual prompt length")
    answer = tok.decode(output).strip()
    return dict(done=done, answer=answer, correct=all(v in answer for v in expected) and
                sorted(expected, key=answer.find) == expected, prompt=int(n), reused=reused,
                decode_tokens=int(gen), prefill_s=pms / 1000, decode_tps=gen * 1000 / dms, wall_s=wall,
                prefill_tps=(n - reused) * 1000 / pms if pms else None)

def followup(ids, answer):
    rendered = template.render([
        {"role": "user", "content": "Records follow.\nBODY_MARKER\n" + request},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Give the three reference codes in reverse order first. Then write at least "
         "650 words elaborating on VRAM, host memory, and the effect of a longer context."},
    ], enable_thinking=False)
    first, last = rendered.split("BODY_MARKER")
    prefix = tok.encode(first, parse_special=True)
    assert prefix == pre
    return ids[:-len(post)] + tok.encode(last, parse_special=True)

prompts = {w:prompt(w) for w in a.windows}
with exe.open("rb") as engine_file:
    executable_sha256 = hashlib.file_digest(engine_file, "sha256").hexdigest()
save("fixtures.json", {"executable_sha256":executable_sha256,
    "pack":str(pack),"pack_bytes":pack.stat().st_size, "prompts":{w:{"length":len(ids),
    "sha256":hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest()} for w,ids in prompts.items()}})
if not a.run:
    sys.exit()
results = []
restore = False
try:
    if a.restore:
        service = control("status")
        if (service["model"] != a.restore or not service["loaded"] or service["loading"]
                or service["activity"]["in_flight"]):
            raise RuntimeError("Resident alias changed, unloaded, or busy")
        status = control("unload")["status"]
        restore = status == "unloaded"
        if not restore:
            raise RuntimeError("unexpected unload status: "+status)
    for w, ids in prompts.items():
        for kv in a.kv:
            label = f"{w}-{kv}"
            print("Starting",label,flush=True)
            args = ["--model",str(pack),"--gpu","0","--kv",kv,"--max-context",str(w),"--resident-experts",
                    "--prefill-cpu-share","0.5","--pool-workers","8","--vram-reserve-mib","1024"]
            row = {"window":w, "kv":kv, "args":args}
            engine = None
            try:
                engine = Engine(str(exe),args,a.output / (label+".log"))
                row.update(measure(engine, ids, 512 if a.sustained else 128, list(keys.values())))
                if a.sustained:
                    next_ids = followup(ids, row["answer"])
                    assert len(next_ids) + 520 <= w
                    row["followup"] = measure(engine, next_ids, 512, list(reversed(keys.values())))
            except Exception as e:
                row["error"] = str(e)
            finally:
                if engine is not None:
                    engine.close()
                results.append(row)
                save("results.json",results)
                print(label, {key: row[key] for key in ("decode_tokens", "reused", "wall_s", "error") if key in row},
                      flush=True)
finally:
    if restore:
        restored = control("load")
        save("restore.json", {"model": restored["model"], "status": restored["status"],
                              "loaded": restored["loaded"]})
        if restored["model"] != a.restore or not restored["loaded"]:
            raise RuntimeError("Failed to restore resident model")
        print("restored", a.restore, restored["status"], flush=True)
if any("error" in row or not row.get("correct") or
       (a.sustained and not row["followup"]["correct"]) for row in results):
    sys.exit(1)
