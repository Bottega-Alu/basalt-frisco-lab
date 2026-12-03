"""Short-context comparison between the Basalt CUDA pack and the official BF16 fixtures."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / part) for part in (".work/gemma4", "ops/bench", ".work/basalt-qwen3-moe/tools")]
from engine_gate import CU, Engine
from gemma64k_live import control
from model_file import ModelFile
from tokenizer import Tokenizer


def gate(args):
    meta = json.loads(ModelFile(str(args.pack)).read("meta"))
    decoder = Tokenizer.from_metadata(meta["gguf_kv"])
    engine = Engine(str(args.engine.resolve()), ["--model", str(args.pack.resolve()), "--max-context", "2048",
                                               "--gpu", "0", "--vram-reserve-mib", "1024",
                                               "--prompt-cache", str(args.prompt_cache)],
                    args.output / "engine.log")
    results = []
    try:
        for path in sorted(args.fixtures.glob("*.npz")):
            with np.load(path) as reference:
                prompt = reference["prompt_ids"].tolist()
                expected = reference["gen_ids"].tolist()
            generated, _, finished = engine.gen(prompt, min(64, len(expected)))
            if not generated:
                raise RuntimeError(f"{path.stem}: empty generation")
            row = {"fixture": path.stem, "samples": 0, "top1": 0, "top5": 0,
                   "done": finished, "generation": decoder.decode(generated)}
            results.append(row)
            for step in range(0, len(expected), args.every):
                _, logprobs, _ = engine.gen(prompt + expected[:step], 1, logprobs=20)
                picked, _, alternatives = logprobs[0]
                target = expected[step]
                row["top1"] += picked == target
                row["top5"] += target in [token for token, _ in alternatives[:5]]
                row["samples"] += 1
            print(f"{path.stem}: top1 {row['top1']}/{row['samples']}, top5 {row['top5']}/{row['samples']} | {finished}",
                  flush=True)
            print(repr(row["generation"]), flush=True)
    finally:
        engine.close()
        (args.output / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if not results:
        raise RuntimeError("no reference fixtures")
    return results


def api_smoke(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1/"
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(CU / "x86_64"), str(CU), env.get("PATH", "")])

    def request(route, payload=None, timeout=120):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        query = Request(url + route, data=data, headers={"Content-Type": "application/json"})
        with urlopen(query, timeout=timeout) as reply:
            return json.load(reply)

    with (args.output / "api.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine-bin", str(args.engine.resolve()),
                                   "--model", str(args.pack.resolve()), "--alias", "qwen3-coder", "--host", "127.0.0.1",
                                   "--port", str(port), "--gpu", "0", "--max-context", "2048",
                                   "--vram-reserve-mib", "1024"],
                                  cwd=args.engine.resolve().parents[1], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(80):
                if server.poll() is not None:
                    raise RuntimeError("isolated API exited before startup")
                try:
                    request("models", timeout=1)
                    break
                except URLError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("isolated API startup timed out")
            endpoint = "chat/completions"
            common = {"model": "qwen3-coder", "temperature": 0, "max_tokens": 64}
            chat = request(endpoint, {**common, "messages": [{"role": "user", "content": "Spiega una cache LRU."}]})
            tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city", "unit"]}}}]
            tool = request(endpoint, {**common, "tools": tools, "messages": [
                {"role": "user", "content": "Use get_weather for Milan in celsius."}]})
            (args.output / "api.json").write_text(json.dumps({"chat": chat, "tool": tool}, indent=2,
                                                             ensure_ascii=False), encoding="utf-8")
            call = tool["choices"][0]["message"]["tool_calls"][0]["function"]
            if (not chat["choices"][0]["message"]["content"] or call["name"] != "get_weather"
                    or json.loads(call["arguments"]) != {"city": "Milan", "unit": "celsius"}):
                raise RuntimeError("unexpected chat or tool result")
        finally:
            try:
                request("unload", {"model": "qwen3-coder"}, timeout=20)
            except (OSError, URLError):
                pass
            server.terminate()
            server.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, default=ROOT / ".work/basalt-qwen3-moe/bin/basalt.exe")
    parser.add_argument("--fixtures", type=Path, default=ROOT / ".work/qwen3-coder/fixtures-official-greedy/full")
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--resident")
    parser.add_argument("--attention-test", type=Path)
    parser.add_argument("--prompt-cache", type=int, default=0)
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    if not args.pack.is_file() or not args.engine.is_file() or args.every <= 0:
        parser.error("a complete pack, a built engine and a positive sample step are required")
    args.output.mkdir(parents=True, exist_ok=False)
    restore = False
    try:
        if args.resident:
            current = control("status")
            if (current["model"] != args.resident or not current["loaded"] or current["loading"]
                    or current["activity"]["in_flight"]):
                raise RuntimeError("Basalt resident is busy or changed")
            restore = control("unload", args.resident)["status"] == "unloaded"
            if not restore:
                raise RuntimeError("Basalt declined the unload")
        if args.attention_test:
            env = dict(os.environ)
            env["PATH"] = os.pathsep.join([str(CU / "x86_64"), str(CU), env.get("PATH", "")])
            with (args.output / "attention.log").open("w", encoding="utf-8") as log:
                subprocess.run([str(args.attention_test.resolve())], stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=True)
        gate(args)
        if args.api:
            api_smoke(args)
    finally:
        if restore:
            info = control("load", args.resident)
            receipt = {key: info[key] for key in ("model", "status", "loaded")}
            (args.output / "restore.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            if not info["loaded"] or info["model"] != args.resident:
                raise RuntimeError("could not restore Basalt resident")


if __name__ == "__main__":
    main()
