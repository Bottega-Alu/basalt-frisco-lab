# Install, upgrade and rollback (Windows 11, RTX 5080)

This is how the local install at `C:\PROJECTS\basalt` is built and run. It is **not** a git checkout: it is a
release-style tree (`bin/`, `serve/`, `tools/`, `data/`, `models/`, `basalt_config.json`, `start-basalt.ps1`) that
is refreshed by copying build outputs into it.

State since 2026-11-30 08:10: upstream `jesdga95/basalt` main **0d6524cd** (built with `BASALT_MODELS=all`,
`bin/basalt.exe` sha256 `e26d53f2…`) + upstream `serve/` with the local [norms patch](norms.patch) re-applied.

## Files in this folder

| File | What it is |
|---|---|
| `basalt_config.json` | router config (v2): five aliases, engine and server section. LAN IP replaced by `<lan-ip>`. |
| `start-basalt.ps1` | start script: CUDA DLLs from pip wheels on `PATH`, API key from Windows Credential Manager, log with timestamps. Comments are in Italian. |
| `build.cmd` | builds Basalt from source with MSVC + CUDA from pip wheels, no admin rights, no system CUDA Toolkit. |
| `implib.cmd` | generates `cublas.lib` / `cublasLt.lib` import libraries from the wheel DLLs (the wheel ships only DLLs). |
| `norms.patch` | unified diff of the local serve changes against pristine upstream 0d6524cd `serve/`. |

## 1. Runtime prerequisites

- NVIDIA driver with CUDA 13 support. No system CUDA Toolkit is installed.
- A Python venv at `C:\PROJECTS\basalt\.venv` with `keyring`, `nvidia-cuda-runtime` and `nvidia-cublas`
  (plus `nvidia-cuda-nvrtc`): `cudart64_13.dll` / `cublas64_13.dll` are loaded from
  `.venv\Lib\site-packages\nvidia\cu13\bin\x86_64`. Without that folder on `PATH`, `basalt.exe` exits with code 53
  and **no output**. `start-basalt.ps1` prepends it.
- API key in Windows Credential Manager, service `basalt`, user `api-key` (read via `keyring`). The start script
  refuses to serve the network without it (exit 3). The key is never written to a file.
- Windows firewall: inbound TCP 8080 allowed only from the NAS that runs Open WebUI (see [../nas/](../nas/README.md)).
- For large Hugging Face downloads use the venv's `hf.exe` (it has `hf_xet`), not a system `hf`.

## 2. Build toolchain (no admin)

`C:\PROJECTS\basalt\.work\toolchain\`:

- VS 2022 Build Tools, MSVC 14.44 (compiler 19.44), installed with `vs_BuildTools.exe`.
- A venv `toolchain\venv` with: `cmake`, `ninja`, `nvidia-cuda-nvcc` 13.5.37, `nvidia-cuda-runtime` 13.5.37,
  `nvidia-cuda-crt`, `nvidia-nvvm`, `nvidia-cuda-cccl`, `nvidia-cuda-nvrtc` 13.5.37, `nvidia-cublas` 13.10.0.20.
- Run `implib.cmd` once: it writes `cublas.lib` and `cublasLt.lib` into `venv\Lib\site-packages\nvidia\cu13\lib\x64`
  from the DLL exports (`dumpbin /exports` → `.def` → `lib /def`).

Build:

```bat
rem build.cmd SRC_DIR "MODELS"   (MODELS defaults to all)
C:\PROJECTS\basalt\.work\toolchain\build.cmd C:\PROJECTS\basalt\.work\basalt-src all
```

It configures CMake/Ninja Release with `-DBASALT_MODELS=...`, points `CUDAToolkit_ROOT` and `CMAKE_CUDA_COMPILER` at the
wheel's `nvcc.exe`, and keeps `TEMP`/`TMP` inside `build\tmp`. Exit codes: 1 = vcvars, 2 = configure, 3 = build.
The executables land in `SRC_DIR\bin\` (`basalt.exe`, `basalt-bench.exe`, `basalt-probe.exe`, `basalt-vision.exe`).

Always install a `MODELS=all` build: a single-model build (e.g. gemma4 only, ~77 MB) cannot serve the other aliases.

## 3. Upgrade procedure (as done on 2026-11-30)

1. Build the new engine in its own source tree (`.work/basalt-src` at the target commit) with `build.cmd ... all`.
2. Prepare a staging copy of `serve/` (here `.work/install-upstream/`): take the upstream `serve/`, `tools/`, `data/`
   at the same commit and apply the local patch:
   ```sh
   git -C .work/basalt-src archive 0d6524cd serve tools data | tar -x -C .work/install-upstream
   cd .work/install-upstream && git apply ../../path/to/norms.patch
   ```
   Run the serve unit tests (`python -m unittest discover -s serve/tests -t .`) and compare the failure list with
   pristine upstream on the same machine. On 2026-11-30 the patched tree ran 1625 tests with 3 failures + 11 errors
   (`.work/install-upstream/serve-tests.log`); the operator's note says the same 14 fail on pristine upstream on
   Windows (process-group / signal / path tests). The pristine run's log was not kept, so that comparison is not
   re-verifiable from files.
3. Back up what will be replaced: `ops\backup\<date>_<reason>\{bin,serve,tools,data,basalt_config.json,start-basalt.ps1}`.
4. Ask the other GPU users for a window (here: a second agent, via `ops/run/claude-to-codex.md`).
5. Stop the server (see the gotcha below), copy `bin\*`, `serve\`, `tools\`, `data\` into the install, edit
   `basalt_config.json` if packs or flags changed.
6. Start it: `Start-Process pwsh -ArgumentList '-NoProfile','-File','C:\PROJECTS\basalt\start-basalt.ps1' -WindowStyle Hidden`.
7. Smoke through the API (short chat, tool call, ~15k prompt, thinking) and check `/v1/models`:
   [../bench/gemma4-vs-upstream/smoke_install.py](../bench/gemma4-vs-upstream/smoke_install.py),
   output in [../bench/gemma4-vs-upstream/smoke-upstream-2026-11-30.log](../bench/gemma4-vs-upstream/smoke-upstream-2026-11-30.log).

### Gotcha: orphan engine after stopping the start script

`start-basalt.ps1` runs `basalt.exe serve`, which spawns the engine as a child `basalt.exe`. Killing the `pwsh`
process (e.g. `taskkill` on the script) leaves an **orphan `basalt.exe` engine** holding VRAM and the file lock on
`bin\basalt.exe`. Before copying a new `bin\`, list and stop every `basalt.exe`:

```powershell
Get-Process basalt -ErrorAction SilentlyContinue | Format-Table Id, StartTime, Path
Get-Process basalt -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
```

Then check `nvidia-smi` shows the VRAM released before starting again.

## 4. Rollback

Every install step has a backup under `ops\backup\` (not published here):

| Backup | Taken before |
|---|---|
| `2026-11-22_pre-gemma4` | first install of the Gemma 4 port build |
| `2026-11-22_pre-gemma4-perf` | port build with tiled prompt attention + CUDA graphs |
| `2026-11-23_pre-gemma-tools-fix` | a Gemma tool-call fix in serve (meaning inferred from the folder name) |
| `2026-11-23_pre-upstream` | upstream main merged into the port |
| `2026-11-24_pre-norms` | serve `norms.py` hooks |
| `2026-11-24_usb-stick` | USB appliance experiment |
| `2026-11-29_pre-split-decode` | split decode attention build |
| `2026-11-30_pre-upstream-gemma4` | switch to upstream main 0d6524cd |

Rollback = stop server (kill orphans), copy the backup's `bin\`, `serve\`, `tools\`, `data\`, `basalt_config.json`
back, start, smoke. Note: rolling back past 2026-11-30 also needs the `gemma` alias to point at the old pack
`models/Gemma-4-26B-A4B-it-NVFP4.basalt` (the port's pack), not the upstream `NVFP4-F8` pack.

## 5. The norms patch

`norms.patch` adds `serve/norms.py` and `serve/tests/test_norms.py` and hooks into `serve/api/openai.py`,
`serve/handler.py`, `serve/service.py`, `serve/tests/__init__.py`. For every finished OpenAI request it adds to
`timings`: `context_window/used/free/used_pct`, `decode_vs_norm`, `prefill_vs_norm`, `norm_check`. The reference is
the median of the model's last 30 requests (prefill bucketed by power-of-two prompt size), persisted in
`%USERPROFILE%\.cache\basalt\norms_history.json`; until 5 samples exist it falls back to `basalt_norms.json`
written by [../bench/api-router/bench_api.py](../bench/api-router/bench_api.py). With the request header
`X-Basalt-Timings: summary` the timings are replaced by four short Italian lines (status light 🟢/🟡/🔴/⚪ at
85 % / 75 % of the norm, speed, prompt read, context), which Open WebUI shows in the (i) tooltip under each answer.
The test env var `BASALT_NORMS_HISTORY` keeps the mock engine out of the real history.

Verification of the patch file (2026-12-03): applied with `git apply` to `git archive 0d6524cd serve` and compared
with `diff -r` against the installed `C:\PROJECTS\basalt\serve` → identical (exit 0). The installed serve and the
staging copy `.work/install-upstream/serve` are also identical (`diff -rq`, no output besides `__pycache__`).
