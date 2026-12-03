"""Run the official BF16 reference while temporarily releasing an idle Basalt model."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / ".work/qwen3-coder/runner"
PYTHON = ROOT / ".work/gemma4/refvenv/Scripts/python.exe"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
sys.path.insert(0, str(ROOT / "ops/bench"))
from gemma64k_live import control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resident", default="qwen-abliterated")
    args = parser.parse_args()
    index = json.loads((args.model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if any(not (args.model / shard).is_file() for shard in shards):
        raise RuntimeError("The official checkpoint is incomplete")
    status = control("status")
    if (status["model"] != args.resident or not status["loaded"] or status["loading"]
            or status["activity"]["in_flight"]):
        raise RuntimeError("The Basalt resident is busy or has changed")
    args.output.mkdir(parents=True, exist_ok=False)
    if control("unload", args.resident)["status"] != "unloaded":
        raise RuntimeError("Basalt declined to release the resident")
    try:
        for mode in ("smoke", "full"):
            with (args.output / f"{mode}.log").open("w", encoding="utf-8") as log:
                subprocess.run([str(PYTHON), "-I", str(RUNNER / "ref_logits.py"), "--model", str(args.model),
                                "--revision", REVISION, "--out", str(args.output / mode), "--mode", mode],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run([str(PYTHON), "-I", str(RUNNER / "check_fixtures.py"), str(args.model),
                                str(args.output / mode)], stdout=log, stderr=subprocess.STDOUT, check=True)
    finally:
        restored = control("load", args.resident)
        receipt = {key: restored[key] for key in ("model", "status", "loaded")}
        (args.output / "restore.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if not restored["loaded"] or restored["model"] != args.resident:
            raise RuntimeError("Failed to restore the Basalt resident")


if __name__ == "__main__":
    main()
