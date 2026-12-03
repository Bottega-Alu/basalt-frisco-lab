"""Copy the reusable Gemma 4 bench/gate scripts into the repo (bench/gemma4), with local paths turned into args/env."""
import pathlib
import shutil

SRC = pathlib.Path(r"C:/PROJECTS/basalt/.work/gemma4")
DST = pathlib.Path(r"C:/PROJECTS/basalt/.work/basalt-gemma4/bench/gemma4")
DST.mkdir(parents=True, exist_ok=True)


def sub(text, pairs, name):
    for a, b in pairs:
        assert text.count(a) == 1, (name, a[:80], text.count(a))
        text = text.replace(a, b)
    return text


for f in ("ref_forward.py", "tok_parity.py", "template_parity.py"):
    shutil.copyfile(SRC / f, DST / f)

g = (SRC / "engine_gate.py").read_text(encoding="utf-8")
g = sub(g, [
    ('Uso:  refvenv\\\\Scripts\\\\python.exe engine_gate.py BASALT_EXE PACK [--ref DIR] [--every N] [--tokens N] [-- ENGINE ARGS]',
     'Uso:  python engine_gate.py BASALT_EXE PACK --gguf GEMMA4_BF16_GGUF [--ref DIR] [--every N] [--tokens N] [-- ENGINE ARGS]\n'
     '      (il GGUF serve solo al tokenizer; BASALT_CUDA_BIN = cartella delle DLL CUDA se non sono nel PATH)'),
    ('HERE = Path(__file__).resolve().parent\n',
     'HERE = Path(__file__).resolve().parent\nROOT = HERE.parents[1]   # the repo\nOUT = HERE / "out"\n'),
    ('CU = HERE.parent / "toolchain" / "venv" / "Lib" / "site-packages" / "nvidia" / "cu13" / "bin"',
     'CU = Path(os.environ.get("BASALT_CUDA_BIN", ROOT / "toolchain" / "venv" / "Lib" / "site-packages" / "nvidia" / "cu13" / "bin"))'),
    ('        self.err = open(log, "w", encoding="utf-8")',
     '        log.parent.mkdir(parents=True, exist_ok=True)\n        self.err = open(log, "w", encoding="utf-8")'),
    ('    ap.add_argument("--ref", default=str(HERE / "ref"))',
     '    ap.add_argument("--gguf", required=True)\n    ap.add_argument("--ref", default=str(HERE / "ref"))'),
    ('    sys.path.insert(0, str(HERE.parent / "basalt-gemma4" / "tools"))',
     '    sys.path.insert(0, str(ROOT / "tools"))'),
    ('T.Tokenizer.from_gguf(str(HERE.parent.parent / "models" / "src" / "gemma-4-26B-A4B-it-BF16.gguf"))',
     'T.Tokenizer.from_gguf(a.gguf)'),
    ('HERE / "engine-gate.err"', 'OUT / "engine-gate.err"'),
], "engine_gate.py")
(DST / "engine_gate.py").write_text(g, encoding="utf-8", newline="\n")

(DST / "pp_bench.py").write_text('''"""Prefill speed: GEN 1 on real text prompts of N tokens (distinct prefixes, no reuse). Corpus: the repo's docs/.

Uso:  python pp_bench.py BASALT_EXE PACK GEMMA4_BF16_GGUF [512,2048,8192,16000]
"""
import sys
import time

from engine_gate import Engine, OUT, ROOT

sys.path.insert(0, str(ROOT / "tools"))
import tokenizer as T

exe, pack, gguf = sys.argv[1:4]
tok = T.Tokenizer.from_gguf(gguf)
text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted(ROOT.glob("docs/**/*.md")))
ids = tok.encode(text)
print("corpus tokens", len(ids))
lens = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [512, 2048, 8192, 16000]
eng = Engine(exe, ["--model", pack, "--max-context", str(max(lens) + 64)], OUT / "pp-bench.err")
try:
    off = 0
    for n in lens:
        p = [2] + ids[off: off + n - 1]
        off += n
        t0 = time.time()
        _, _, done = eng.gen(p, 1)
        dt = time.time() - t0
        print(f"pp{n}: wall {dt:.2f} s -> {n / dt:.0f} tok/s | {done}")
finally:
    eng.close()
''', encoding="utf-8", newline="\n")

s = (SRC / "smoke_api.py").read_text(encoding="utf-8")
s = sub(s, [
    ('API key dal keyring (servizio basalt, utente api-key), mai stampata."""',
     'API key da BASALT_API_KEY, altrimenti dal keyring (servizio basalt, utente api-key); mai stampata.\n'
     'URL da BASALT_URL (default http://127.0.0.1:8080/v1).\n\nUso:  python smoke_api.py [MODEL ...]"""'),
    ('import json\n', 'import json\nimport os\n'),
    ('import keyring\n\nKEY = keyring.get_password("basalt", "api-key")\nBASE = "http://127.0.0.1:8080/v1"',
     'KEY = os.environ.get("BASALT_API_KEY")\nif not KEY:\n    import keyring\n    KEY = keyring.get_password("basalt", "api-key")\n'
     'BASE = os.environ.get("BASALT_URL", "http://127.0.0.1:8080/v1")'),
], "smoke_api.py")
(DST / "smoke_api.py").write_text(s, encoding="utf-8", newline="\n")
(DST / ".gitignore").write_text("out/\nref/\n__pycache__/\n", encoding="utf-8", newline="\n")
print("ok", sorted(p.name for p in DST.iterdir()))
