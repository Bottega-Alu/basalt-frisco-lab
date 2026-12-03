"""probe del pack UD-IQ3_XXS (reserve 1024, flag del config) su Qwen con basalt-probe, sotto il lock GPU condiviso."""
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path(r"C:/PROJECTS/basalt")
LOCK = ROOT / ".work" / "gpu.lock"
env = dict(os.environ)
env["PATH"] = str(ROOT / ".venv/Lib/site-packages/nvidia/cu13/bin/x86_64") + os.pathsep + env["PATH"]

while True:
    try:
        LOCK.mkdir()
        (LOCK / "owner").write_text("main: qwen IQ3_XXS probe")
        break
    except FileExistsError:
        time.sleep(15)
try:
    for reserve in (1024, 1024):
        out = ROOT / "ops" / "probe" / f"probe-2026-11-22-iq3xxs-{int(time.time())}.txt"
        cmd = [str(ROOT / "bin/basalt-probe.exe"), "--model", "models/Qwen3.8-FN-UD-IQ3_XXS.basalt", "--logs", "ops/probe", "--",
               "--resident-experts", "--vram-reserve-mib", str(reserve), "--max-context", "65536", "--kv", "int8"]
        with open(out, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(reserve, "exit", r.returncode, out.name, flush=True)
finally:
    subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(LOCK)])
