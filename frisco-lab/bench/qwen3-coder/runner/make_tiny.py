"""Tiny random Qwen3-MoE model from the real config (2 layers, 8 experts, hidden 64) + the real tokenizer and chat
template: validates ref_logits.py end to end without the 61 GB weights. Usage: make_tiny.py SRC_DIR OUT_DIR"""
import json, pathlib, shutil, sys
import torch
from transformers import AutoModelForCausalLM, Qwen3MoeConfig
src, dst = map(pathlib.Path, sys.argv[1:3])
cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
cfg.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_experts=8,
           num_experts_per_tok=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_window_layers=2)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(Qwen3MoeConfig(**{k: v for k, v in cfg.items() if k != "architectures"}),
                                     dtype=torch.bfloat16)
m.save_pretrained(dst, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(src / f, dst / f)
print("tiny model:", sum(p.numel() for p in m.parameters()), "params ->", dst)
