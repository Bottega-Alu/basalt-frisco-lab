"""CPU-only port feasibility probe. Run with the workspace gemma4/refvenv Python."""
import json
from pathlib import Path
import sys
import unicodedata
from urllib.request import urlretrieve

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate, parse_tool_call
from tools.tokenizer import Tokenizer, PRE_PATTERNS

REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
SOURCE = f"https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/resolve/{REVISION}/"
cache = ROOT / ".work/qwen3-coder" / REVISION
cache.mkdir(parents=True, exist_ok=True)
for filename in ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
    path = cache / filename
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(SOURCE + filename, temp)
        temp.replace(path)

hf = AutoTokenizer.from_pretrained(cache, local_files_only=True, trust_remote_code=False)
data = json.loads((cache / "tokenizer.json").read_text(encoding="utf8"))
vocab = dict(data["model"]["vocab"])
for entry in data["added_tokens"]:
    vocab[entry["content"]] = entry["id"]
tokens = sorted(vocab, key=vocab.get)
assert [vocab[t] for t in tokens] == list(range(len(tokens)))
types = [1] * len(tokens)
for entry in data["added_tokens"]:
    types[entry["id"]] = 3 if entry["special"] else 4
merges = data["model"]["merges"]
default = Tokenizer(tokens, merges, types)
PRE_PATTERNS["qwen3coder_probe"] = [data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]]
candidate = Tokenizer(tokens, merges, types, pre="qwen3coder_probe")
assert data["normalizer"] == {"type": "NFC"}
chat = ChatTemplate.from_file(cache / "chat_template.jinja")
schema = {"type": "function", "function": {"name": "lookup", "description": "Look up one file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}}}}
args = {"path": "caffè.py", "line": 18}
messages = [{"role": "user", "content": "Trova la funzione."},
            {"role": "assistant", "tool_calls": [{"function": {"name": "lookup", "arguments": args}}]},
            {"role": "tool", "content": "def ricerca():"}]
rendered = chat.render(messages, tools=[schema])
assert rendered == hf.apply_chat_template(messages, tools=[schema], tokenize=False, add_generation_prompt=True)
body = rendered.rsplit("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
call = parse_tool_call(body, schema)
assert call.name == "lookup" and call.arguments == args
fixtures = {"chat_tool": rendered, "unicode": "cafe\u0301, già. 東京", "combining": "a\u0338! b\u0338",
            "source": "def f(x=1234):\n    return '🙂'\n", "special": "<|im_start|>assistant\n"}
results = {}
for name, sample in fixtures.items():
    ref = hf.encode(sample, add_special_tokens=False)
    results[name] = {"existing_qwen35": default.encode(sample, parse_special=True) == ref,
                     "candidate_regex_nfc": candidate.encode(unicodedata.normalize("NFC", sample),
                                                             parse_special=True) == ref}
assert all(v["candidate_regex_nfc"] for v in results.values())
cfg = json.loads((cache / "config.json").read_text())
kv_elements = 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"]
print(json.dumps({"revision": REVISION, "template_parity": True, "typed_tool_roundtrip": True,
                  "tokenizer_fixtures": results, "kv_elements_per_token": kv_elements}, indent=2))
