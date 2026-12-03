# Decision diary (2026-11-20 → 2026-11-30)

One entry per decision, with the evidence it rested on. Sources: the operator's notes, the coordination log between
the two agents that worked on the box (one doing install/publishing, one doing benchmarks and ports), the logs under
[../bench/](../bench/README.md). Times are local (CET).

## 2026-11-20 — first install

- Upstream Basalt binary release on Windows 11, RTX 5080 16 GB, initially **63 GB RAM**.
- CUDA 13 runtime is not installed system-wide: `cudart64_13.dll` / `cublas64_13.dll` come from the pip wheels
  `nvidia-cuda-runtime` / `nvidia-cublas` in the install's `.venv`. Without that folder on `PATH` the engine exits
  with code 53 and prints nothing → the start script prepends it.
- **Qwen3.8-27B dense does not fit**: 16.00 GiB of weights on the GPU (13.98 GiB with `--spec 0`) plus the session on a
  15.9 GiB card ("1 session(s) of 4096 cells need 2489 MiB, 0 MiB are free"). Deleted. Decision: run the MoE
  **Qwen3.8-Flash-Next NVFP4/DQ6_K** pack (122.6 GiB) with experts in RAM.
- First smoke cold: 9.6 tok/s with 19.6 % of expert reads from SSD (36 GiB of experts did not fit in 63 GB RAM).
- RAM upgraded the same day to 4x32 GB: experts fully in RAM (64.1 GB), load 68.4 GiB in 29 s, **~45 tok/s**.
- Server bound to `0.0.0.0:8080` with an API key from Windows Credential Manager; firewall opens 8080 only to the NAS
  running Open WebUI.

## 2026-11-21 — abliterated pack; Hy4-flash rejected

- **Abliterated Qwen pack** built locally by patching 96 tensors of the NVFP4 pack (`attn_output`, `ssm_out` Q6_K,
  `ffn_down_shexp` Q8_0) with a published rank-1 refusal direction applied to the original BF16 weights (1.6 GB
  fetched by HTTP range). Experts, MTP and vision bit-identical. A/B: refusals 2/5 → 0/5, same speed (~45-50 tok/s).
  Router gets two aliases, `qwen` and `qwen-abliterated` (swap ~22 s).
- **Hy4-flash NVFP4 (158.7 GB) rejected and deleted**: basalt-bench decode 19 / 23 / 19 tok/s vs Qwen3.8-FN
  62 / 87 / 66; 16k prefill and even a 53-token prompt stall ("reading the prompt", host idle, 0 MiB VRAM free)
  until the watchdog returns 503. 78 GiB of pinned experts leave ~7 GB RAM; its 59 GiB Engram stays on SSD.
  Rule: do not retry without more RAM / a second GPU / a documented stall fix.

## 2026-11-22 — RAM bandwidth, probe tuning, IQ3, Gemma 4 port

- RAM runs at **3600 MT/s** (4 dual-rank DIMMs, 2 per channel; rated 6400 EXPO per 2-DIMM kit). basalt-probe: RAM
  42 GB/s, Qwen expert cache hit ~50 % → half the experts run on the CPU, **RAM bandwidth is the limit**.
- Probe (7800X3D): adapt default `1/96/0.85` best (55-57 tok/s), `--adapt-swaps 12` worst (44); suggested
  `--prefill-cpu-share 0.45` (+19 % prefill) → applied.
- `--vram-reserve-mib 300` tested: no gain (63.9 vs 65.1 tok/s) and VRAM warnings → stays 1024.
- Added **`qwen-iq3`** = Qwen3.8-FN UD-IQ3_XXS (81.6 GiB): probe +18 % warm decode (76.6 vs 65.1), cold +25-35 %,
  lower quality per upstream docs (KLD 0.15 vs 0.06 for NVFP4).
- Claims pasted from the web (e.g. "138 tok/s on Windows") could not be verified; upstream docs publish no Windows
  numbers. Not used.
- **Gemma 4 26B-A4B port started inside Basalt** (llama.cpp / LM Studio explicitly rejected as the runtime). Phases
  0-6 done in one day: Windows toolchain without admin (MSVC 14.44 + nvcc 13.5 from wheels), v0.5.0 build
  greedy-identical to the release binaries, BF16 reference on CPU, converter from the BF16 GGUF (pack 14.45 GiB),
  SentencePiece-style tokenizer (0 diffs over 143,525 tokens vs HF), dialect, engine `src/models/gemma4/`
  (~6-10k lines estimated), gate by teacher forcing (top-1 96-98 %). Phase 5: decode ~88 tok/s, prefill 1.6-3k
  tok/s. Installed as alias `gemma` (backup `2026-11-22_pre-gemma4`).
- Evening: public fork **Bottega-Alu/basalt-frisco-lab**, branch `gemma4` with tiled tensor-core prompt attention
  + CUDA graphs for decode: pp16000 1650 → 3929 tok/s, decode ~112 tok/s short. Install rule: always a
  `MODELS=all` build, never the 77 MB gemma4-only one.

## 2026-11-23 — CPU swap, Inkling, upstream merge, publishing

- BIOS 4.60 flashed; with the 7800X3D no RAM setting above 3600 trains (EXPO 5200, 4200 1:1, manual voltages).
- **Ryzen 9 9950X3D** fitted (RAM still 3600). Probe: Qwen adapt 67-68 tok/s (+20 %), cold prose 37 → 60;
  suggested `--pool-workers 8` and `--prefill-cpu-share 0.50` → applied to the three Qwen aliases. Through the API
  the difference was not measurable (qwen 57-61 decode, ~4000 prefill; iq3 72-82).
- Upstream main merged into `gemma4` (conflict in `tools/tokenizer.py`), gate unchanged; install updated
  (backup `2026-11-23_pre-upstream`).
- Added **`inkling`** = Inkling-2-Mini NVFP4-MX8. On Windows the VRAM planner errs ("about 0 positions fit") →
  explicit `expert-cache` needed: 1700 worked first, after a reboot only **1500** loads (desktop takes ~1.9 GiB
  VRAM). basalt-probe has no probe for inkling2.
- Coding bench (12 problems, executed): all Qwen variants 12/12, gemma and inkling 10/12.
- Published: Hugging Face org **Bottega-Alu** and the public pack repo `Bottega-Alu/Gemma-4-26B-A4B-it-Basalt`
  (pack sha256 verified after upload); comment on upstream issue #520 offering the port; community benchmark PR
  #613 (Inkling row) opened upstream.

## 2026-11-24 — PCIe x8, BIOS 4.43, norms, USB appliance

- The GPU links at **PCIe 5.0 x8** (GPU-Z "x16 5.0 @ x8") although the slot is x16/Gen5 in BIOS. Reseat and a BIOS
  downgrade to 4.43 did not help → treated as a physical fault; no more software checks.
- API bench on 4.43: inkling 43-50, gemma 115-119, qwen 63, abliterated 62-69, iq3 85-91 tok/s decode.
- **`serve/norms.py`** (local patch): each OpenAI response carries context use and speed vs the model's norm; with
  header `X-Basalt-Timings: summary` four short Italian lines that Open WebUI shows under the answer. Set on the
  Open WebUI connection (Admin → Connections → Advanced → Headers). Backup `2026-11-24_pre-norms`.
- Experiment: a bootable USB "appliance" (Ubuntu 24.04, Basalt for Linux, Firefox kiosk on Open WebUI, models
  read-only from the Windows NTFS partition). Image built; the first write-to-stick run failed on an Int32
  overflow in the PowerShell writer. Whether it was ever booted is not recorded → status unknown, not part of the
  install.

## 2026-11-25 → 2026-11-28

- No decisions recorded. The server ran (`qwen-abliterated` mostly; 21 requests on 28/11 in the log).
- 28/11: Open WebUI model entries renamed to carry parameters and speed (e.g. "Qwen3.8 Flash-Next · 177B-A7B ·
  ~57 tok/s"); a derived persona model on top of `qwen-abliterated` added through Open WebUI's Python API
  (see [../nas/](../nas/README.md)).

## 2026-11-29 — split decode attention, long-context benches, Qwen3-Coder reference

- **Split decode attention (flash-decoding)** for the port's global layers: 32 splits/head from 64 positions,
  sizing on device (graph-safe), opt-out `GEMMA4_SPLIT=0`. Same-binary A/B: decode at 16k **22 → 106 tok/s**, at 2k
  57 → 128, short 118 → 132; gate OK; kernel parity ≤ 3.6e-6. Installed (~02:32, backup
  `2026-11-29_pre-split-decode`); API smoke: short 125 tok/s, 15k prompt 100 tok/s.
- Fork: PR #1 `gemma4` → `main` merged (b5d3c7b7); branch `gemma4` = a30eda44. The fork's main now diverges from
  upstream main. HF card updated; a separate issue comment answered a third-party question.
- Coordination rule set up between the two agents: the benchmark agent books and releases the GPU in a shared
  markdown channel; the other does not load/unload or run GPU work until released.
- **Qwen Flash-Next long context** (benchmark agent): 64k / 96k / 128k windows, int8 and k8v4 KV, 6/6 needle runs
  correct; 128k sustained 2x512 tokens at ~45 tok/s with 129,983 tokens reused on the second turn.
- **Gemma (port) at 64k native**: 65,272-token prompt, prefill 33.8 s, decode 58.5 tok/s, 3/3 needles.
- Qwen3-Coder: target chosen = **Qwen3-Coder-30B-A3B-Instruct** (qwen3_moe, 61.1 GB BF16). Coder-Next 80B (159 GB
  BF16) and 480B out of reach on this RAM/disk. CPU BF16 reference runner written and validated on a tiny random
  model, then run on the official weights (16/16 shards sha-verified): smoke 3/3, full 6/6 CHECK OK. Note:
  `generation_config` sets `repetition_penalty=1.05`; the raw-logit reference must use 1.0.

## 2026-11-30 — Qwen3-Coder port, Gemma vs upstream, switch to upstream

- **Qwen3-Coder-30B-A3B port** (benchmark agent; branch `qwen3-moe` cf817a7c on top of `gemma4`, adapter reuses the
  Gemma model code): pack 18.0 GB NVFP4, gate vs BF16 ok except `chat_long` 9/11 top-1; API short 119 tok/s.
  Decode falls with the window (58.9 / 60.5 / 34.7 / 19.0 tok/s at 8k/16k/32k/64k) because fp16 KV (48 global
  layers, ~96 KB/token) pushes experts off the GPU (79 → 34 of 128 per layer).
  **Decision (operator): "long contexts first"** — not installed, not pushed; request to try `--kv int8`.
  Partial result: int8 at 64k 23.6 vs 19.7 tok/s decode, ~8 % slower prefill; at 32k 43.9 vs 34.7. No int8 gate yet.
- Upstream main now has **official Gemma 4** (`src/models/gemma4` by the upstream author since 25/11, pack
  `jesdga/Gemma-4-Basalt` NVFP4-F8 with drafter, 18.4 GB). **Decision (operator): compare before anything else.**
  Same window, same harness: upstream prefill ~4.5x (12-17k vs 3-3.5k tok/s), decode without drafter ~1.9x
  (139-171 vs 76-88), ~3x with drafter; gate upstream 96.0 / 98.5 / 90.5 vs ours 97.0 / 98.5 / 92.9, both pass.
  → **Our port is superseded.**
- Anomaly kept open: our binary did ~87 tok/s on 30/11 where it did ~128 on 29/11, same binary, identical engine
  log. Cause not found.
- **Decision (operator): "switch to upstream (Recommended)"**. 08:10 install = upstream main **0d6524cd**
  (`MODELS=all`, `bin/basalt.exe` sha256 e26d53f2…) + upstream serve with the norms patch re-applied by hand;
  `gemma` → upstream pack, `kv fp8`, ctx 65536, drafter on. Backup `2026-11-30_pre-upstream-gemma4`. Smoke OK
  (gemma short 173 tok/s, thinking 202 tok/s, tool call ok). Open WebUI entry renamed "Gemma 4 · 26B-A4B ·
  ~180 tok/s (upstream)"; HF card marked Superseded; issue #520 answered (upstream: native since 0.6.0).
- Restart gotcha found: killing the `pwsh` start script leaves an orphan engine `basalt.exe` → kill it before
  replacing `bin\`.

## After the window (for context)

- 2026-12-03 04:15: on the upstream install, a `qwen-abliterated` generation (8,941-token prompt) slowed to ~1 tok/s
  at token 83 and hit the engine's stall watchdog ("decode -1 for 60 s, 0 layers served"), the engine ended with `0xC0000409`, and the router reloaded the model
  with only 40.5 GiB RAM free (26.7 GiB of experts on SSD). Not investigated here; see
  [LESSONS.md](LESSONS.md#ram-headroom-decides-speed).
