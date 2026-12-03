# Lessons and gotchas

Things that cost time on this box, stated so the next person does not pay twice.

## Windows runtime and install

- **Silent exit 53**: `basalt.exe` with no CUDA 13 DLLs on `PATH` exits with code 53 and prints nothing. The DLLs
  come from pip wheels (`nvidia-cuda-runtime`, `nvidia-cublas`) in the install's `.venv`; the start script adds
  `...\nvidia\cu13\bin\x86_64` to `PATH`.
- **Orphan engine on restart**: killing the `pwsh` running `start-basalt.ps1` does not kill the engine child
  `basalt.exe`. It keeps VRAM and locks `bin\basalt.exe`. Stop every `basalt.exe` before copying a new `bin\`.
- **Build without admin**: nvcc 13.5 and cuBLAS come from pip wheels; the cuBLAS wheel has no `.lib` import
  libraries, so they are generated from the DLL exports (`implib.cmd`). See [../install/INSTALL.md](../install/INSTALL.md).
- **Always install a `MODELS=all` build.** A single-architecture build serves only that model; the router then
  fails on every other alias.
- **Config v2**: `vision` belongs under `engine` (or a model entry), not under `server`.
- **API model id**: a direct (non-router) server wants `model` = the exact id from `/v1/models`, otherwise the
  response has no `choices`. Through the router the alias is the model name.
- **Hugging Face downloads**: use the venv's `hf.exe` (with `hf_xet`) for multi-GB packs. Keep the token in an env
  var for the one command, never `hf auth login` on a shared box.
- **Git Bash heredocs on this box ate backslashes** in Windows paths and C++ escapes when generating patches; write
  patch files with an editor/tool instead of `cat <<EOF`.

## VRAM and RAM

- **16 GB is the hard wall for dense models**: Qwen3.8-27B dense needs 16.00 GiB of weights on the GPU alone.
  MoE packs with experts in RAM are the only way to run large models on one 5080.
- **RAM bandwidth, not GPU, decides MoE decode** when half the experts run on the CPU: 4 dual-rank DDR5 DIMMs
  (2 per channel) on AM5 train only at 3600 MT/s here (~40-46 GB/s measured by basalt-probe). The 9950X3D
  (two CCDs) gave +20 % over the 7800X3D on the same RAM.
- <a id="ram-headroom-decides-speed"></a>**RAM headroom decides speed**: the pack is read into RAM at load; if other
  processes hold memory, the remainder is read from SSD while generating ("N experts on SSD" in the log) and decode
  collapses (9.6 tok/s on 63 GB RAM vs ~45 on 128 GB). Check the `experts on SSD` line after every (re)load.
- **Windows desktop VRAM moves the floor**: Inkling loaded with `expert-cache 1700` before a reboot and only with
  1500 after it (the desktop took ~1.9 GiB). On Windows the inkling2 VRAM planner reported "about 0 positions fit"
  without an explicit `expert-cache`.
- **`--vram-reserve-mib` below the default is not free speed**: 300 vs 1024 gave no gain and VRAM warnings.
- **Long context on a small card is a VRAM trade**: KV grows, experts get evicted from the GPU, decode drops.
  Qwen3-Coder with fp16 KV: 79 → 34 of 128 experts per layer from 8k to 64k, decode 59 → 19 tok/s. Smaller KV
  (`int8`) buys experts back (34 → 59 at 64k, +20 % decode) at a small prefill cost; measure quality before adopting.
- **PCIe x8**: the card links at Gen5 x8 here (physical issue, BIOS and reseat did not fix it). Expert misses over
  the bus are correspondingly more expensive; numbers here are not comparable with x16 boxes.

## Benchmarking

- **Native vs API numbers differ**: same model, same day, the router API adds overhead and uses the model's defaults
  (drafter, thinking). Never put a native A/B number in a row labelled API (an HF card had to be corrected for this).
- **Same window or it does not count**: our Gemma binary measured ~87 tok/s on 30/11 and ~128 on 29/11 with an
  identical engine log; cause not found. Comparisons were only trusted when both sides ran back to back in one GPU
  window, and an unexplained drift was reported, not hidden.
- **Short decode samples are noise**: 13-token decodes in the long-context runs swing 12-40 tok/s; use ≥256 tokens.
- **Probe suggestions are hints**: `--pool-workers 8` / `--prefill-cpu-share 0.50` improved basalt-probe but made
  no measurable difference through the API.
- **Reference logits need raw sampling settings**: Qwen3-Coder's `generation_config` sets
  `repetition_penalty=1.05`; a logit reference must use 1.0 or the "reference" diverges on chat fixtures.
- **bf16 ties are real**: compare top-1 tie-aware; a forward-vs-cached-step difference of 1 bf16 ulp (0.03125) is
  normal at that logit scale.
- **Gates on a fixed prompt set**: teacher-forcing top-1 / top-5 against a CPU BF16 reference (`engine_gate.py`)
  caught a router-weight bug in the Gemma port that free-running text alone did not show.
- **Book the GPU**: with two agents (or people) on one card, a written lock / release line in a shared file avoided
  a benchmark running while the server was swapping models. Every GPU run unloaded the server's model and restored
  it after (`restore.json`).

## Upstream relationship

- **Check upstream before porting**: the Gemma 4 port took days of work; upstream shipped an official one shortly
  after, 4.5x faster on prefill and ~1.9x on decode. Watch upstream branches/issues of the architecture first and
  ask the maintainer early.
- **Keep local patches small and as a patch file**: the only local change kept after the switch is the norms patch
  (`install/norms.patch`), re-applied by hand to upstream serve and verified with `git apply` + `diff -r`.
- **Upstream serve tests on Windows**: 14 tests (process groups, signals, paths) fail on Windows also on pristine
  upstream; compare failure lists, not counts of passes.

## Open WebUI

- **Write through Open WebUI's own models API, not SQL**: inside the container,
  `open_webui.models.models.Models` / `open_webui.models.access_grants.AccessGrants`. In Open WebUI 0.13.4
  `update_model_by_id` calls `AccessGrants.replace_access_grants(..., form.access_grants)`: read the current grants
  with `get_grants_by_resource` and pass them back in the form, otherwise you risk a model that silently becomes
  admin-only. See [../nas/README.md](../nas/README.md).
- **Custom request headers per connection** (Admin → Connections → Advanced → Headers) let the server tailor its
  response for that client without affecting benchmarks or other clients (`X-Basalt-Timings: summary`).
