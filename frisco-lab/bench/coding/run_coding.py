"""Coding bench via the Basalt router: each model writes each problem's code from the spec; hidden tests run in an
isolated python (-I, temp dir, 20 s timeout). Usage: run_coding.py OUTDIR alias [alias ...]"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import keyring

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from problems import PROBLEMS  # noqa: E402

URL = "http://127.0.0.1:8080"
KEY = keyring.get_password("basalt", "api-key")
PY = sys.executable
SYSTEM = ("You are an expert Python programmer. Answer with one complete Python 3.12 module in a single ```python code "
          "block: only the standard library, no input(), no prints at import time, no example usage or tests.")


def ask(alias, spec):
    body = {"model": alias, "max_tokens": 12000, "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": spec}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as r:
        resp = json.load(r)
    msg = resp["choices"][0]["message"]
    return msg.get("content") or "", resp.get("usage", {}), round(time.perf_counter() - t0, 1), resp["choices"][0].get("finish_reason")


def extract(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def run_tests(code, tests):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "solution.py").write_text(code, encoding="utf-8")
        (p / "t.py").write_text("import sys\nsys.path.insert(0, %r)\nfrom solution import *\n%s\nprint('PASS')\n" % (d, tests),
                                encoding="utf-8")
        try:
            r = subprocess.run([PY, "-I", str(p / "t.py")], cwd=d, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        ok = r.returncode == 0 and "PASS" in r.stdout
        return ok, "" if ok else (r.stderr.strip().splitlines() or ["?"])[-1][:200]


def main():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    for alias in sys.argv[2:]:
        rows = []
        for pb in PROBLEMS:
            try:
                text, usage, secs, finish = ask(alias, pb["spec"])
            except Exception as e:
                text, usage, secs, finish = "", {}, None, f"error: {e}"
            code = extract(text)
            (out / f"{alias}__{pb['id']}.py").write_text(code, encoding="utf-8")
            ok, err = run_tests(code, pb["tests"]) if code.strip() else (False, "no code")
            rows.append({"id": pb["id"], "pass": ok, "err": err, "secs": secs, "finish": finish,
                         "completion_tokens": usage.get("completion_tokens")})
            print(f"{alias:17s} {pb['id']:10s} {'PASS' if ok else 'FAIL'} {secs}s {usage.get('completion_tokens')} tok "
                  f"{finish} {err}", flush=True)
        summary[alias] = {"passed": sum(r["pass"] for r in rows), "total": len(rows),
                          "secs": round(sum(r["secs"] or 0 for r in rows), 1), "rows": rows}
        print(f"== {alias}: {summary[alias]['passed']}/{len(rows)} in {summary[alias]['secs']}s", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
