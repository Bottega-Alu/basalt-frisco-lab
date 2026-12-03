"""Isolated native Gemma test. --prepare checks the 65,272-token fixture on CPU."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / ".work/basalt-g4-decode"
sys.path.insert(0, str(SRC / "bench/gemma4"))
os.environ.setdefault("BASALT_CUDA_BIN", str(ROOT / ".work/toolchain/venv/Lib/site-packages/nvidia/cu13/bin"))
from engine_gate import Engine
from tokenizers import Tokenizer

CONTEXT = 65_536
OUTPUT = 256
ENGINE_SLACK = 8
MODEL_DIR = ROOT / "models/src/gemma-4-26B-A4B-it"
RESULT = ROOT / "ops/bench/gemma64k-result.json"


def fixture(tok):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    prefix = ids("<bos><|turn>user\nRead the reference material below.\n")
    suffix = ids("\nReturn the values of amber, cedar, and violet in that order. Then write at least 350 words summarizing the technical material.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    markers = [ids(f"\nRegistry entry: {name} = {value}.\n") for name, value in
               [("amber", "62173"), ("cedar", "83419"), ("violet", "35728")]]
    corpus = ids("\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((SRC / "docs").rglob("*.md"))))
    count = CONTEXT - OUTPUT - ENGINE_SLACK - len(prefix) - len(suffix) - sum(map(len, markers))
    assert len(corpus) >= count
    first, middle, last = count // 20, count // 2, count * 19 // 20
    prompt = prefix + corpus[:first] + markers[0] + corpus[first:middle] + markers[1] + corpus[middle:last] + markers[2] + corpus[last:count] + suffix
    assert len(prompt) == CONTEXT - OUTPUT - ENGINE_SLACK
    return prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt = fixture(tokenizer)
    exe = ROOT / "bin/basalt.exe"
    record = {"context": CONTEXT, "prompt_tokens": len(prompt), "reserved_output": OUTPUT,
              "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
              "prompt_sha256": hashlib.sha256(",".join(map(str, prompt)).encode()).hexdigest()}
    if args.prepare:
        print(json.dumps(record))
        return
    pack = ROOT / "models/Gemma-4-26B-A4B-it-NVFP4.basalt"
    log = RESULT.with_suffix(".log")
    started = time.perf_counter()
    engine = Engine(str(exe), ["--model", str(pack), "--max-context", str(CONTEXT),
                              "--vram-reserve-mib", "1024"], log)
    try:
        ready = time.perf_counter()
        got, _, done = engine.gen(prompt, OUTPUT)
        finished = time.perf_counter()
        status = done.split()
        if int(status[2]) != len(prompt) or int(status[1]) != len(got):
            raise RuntimeError(f"Unexpected engine counters: {done}")
        answer = tokenizer.decode(got, skip_special_tokens=False)
        expected = ("62173", "83419", "35728")
        positions = [answer.find(v) for v in expected]
        record.update(answer=answer, done=done, load_s=ready-started, request_s=finished-ready,
                      prefill_tok_s=1000 * len(prompt) / float(status[3]),
                      decode_tok_s=1000 * len(got) / float(status[4]),
                      retrieved=[p >= 0 for p in positions],
                      correct_order=min(positions) >= 0 and sorted(positions) == positions)
        RESULT.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(record, ensure_ascii=True))
    finally:
        engine.close()


if __name__ == "__main__":
    main()



