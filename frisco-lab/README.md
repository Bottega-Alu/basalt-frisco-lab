# frisco-lab: one Basalt install, documented

This folder documents a single local installation of [Basalt](https://github.com/jesdga95/basalt) (the C++/CUDA
local inference engine by jesdga95) on a Windows desktop with one 16 GB Blackwell card: how it is built and run,
what was measured, which decisions were taken and why, and how an Open WebUI instance on a NAS uses it.

It lives in the [Bottega-Alu/basalt-frisco-lab](https://github.com/Bottega-Alu/basalt-frisco-lab) fork. The rest of
the fork is upstream Basalt plus the (now superseded) Gemma 4 port on branch `gemma4`; this folder is notes and
evidence, not engine code.

## Hardware

| Part | Detail |
|---|---|
| GPU | NVIDIA RTX 5080 16 GB (sm_120), power limit 360 W, linked at **PCIe 5.0 x8** (physical issue, see diary 24/11) |
| CPU | AMD Ryzen 9 9950X3D (16 cores, two CCDs); Ryzen 7 7800X3D until 2026-11-23 |
| RAM | 128 GB DDR5 (4x32 GB) at **3600 MT/s** (4 dual-rank DIMMs; ~40-46 GB/s measured) |
| Board / OS | ASRock X870 (BIOS 4.43 after a 4.60 round trip), Windows 11 |
| Storage | packs on the system NVMe (`C:\PROJECTS\basalt\models`) |

## Current install state (since 2026-11-30)

- Engine: upstream main **0d6524cd**, built locally with `BASALT_MODELS=all` (MSVC 14.44 + CUDA 13.5 from pip
  wheels), `bin/basalt.exe` sha256 `e26d53f2…`.
- Server: upstream `serve/` with one local patch, [install/norms.patch](install/norms.patch) (speed-vs-norm and
  context fields in each response; short form for Open WebUI).
- Lazy start (`server.lazy: true`, since 2026-12-03): the server comes up with no model in memory; the first request
  (or the tray's *Carica modello*) loads one. Without it the router preloads its first alias at every start.
- Router aliases ([install/basalt_config.json](install/basalt_config.json)):

| Alias | Pack | Context / KV | Typical decode (API) |
|---|---|---|---|
| `qwen` | Qwen3.8-Flash-Next NVFP4/DQ6_K (122.6 GiB, experts in RAM) | 64k, int8 | ~57-63 tok/s |
| `qwen-abliterated` | same, refusal direction patched into 96 tensors | 64k, int8 | ~57-69 tok/s |
| `qwen-iq3` | Qwen3.8-Flash-Next UD-IQ3_XXS (81.6 GiB) | 64k, int8 | ~77-91 tok/s |
| `gemma` | upstream Gemma 4 26B-A4B NVFP4-F8 with drafter (`jesdga/Gemma-4-Basalt`) | 64k, fp8 | ~173-202 tok/s (smoke 30/11) |
| `inkling` | Inkling 2 Mini NVFP4-MX8, `expert-cache 1500` | 32k, fp8 | ~40-50 tok/s |

- Not installed: the Qwen3-Coder-30B-A3B port (branch `qwen3-moe`, waiting on long-context work), our Gemma 4 port
  (superseded by upstream on 30/11), Hy4-flash (rejected 21/11).
- Clients: Open WebUI on the LAN NAS ([nas/](nas/README.md)); local scripts via `http://127.0.0.1:8080/v1`.

## Index

| Folder | What is in it |
|---|---|
| [install/](install/INSTALL.md) | sanitized `basalt_config.json` and `start-basalt.ps1`, build scripts (`build.cmd`, `implib.cmd`), `norms.patch`, and `INSTALL.md` (build, upgrade, rollback, restart gotchas) |
| [bench/](bench/README.md) | results by topic with the scripts that produced them, and a table of headline numbers with their source files |
| [docs/DIARY.md](docs/DIARY.md) | dated decisions 2026-11-20 → 2026-11-30 |
| [docs/LESSONS.md](docs/LESSONS.md) | gotchas: Windows runtime, VRAM/RAM, benchmarking, upstream, Open WebUI |
| [nas/](nas/README.md) | how Open WebUI on the NAS consumes Basalt: connection, model naming, writes through Open WebUI's Python API |
| [tray/](tray/README.md) | Basalt Tray: notification-area icon with the server state (loading, model, thinking, answering) and load / unload / stop / start, no console windows |

## Conventions

- Private details are replaced by placeholders: `<lan-ip>` (the PC on the LAN), `<nas-host>`, `<admin-user-id>`,
  `<group-id>`, `%USERPROFILE%`. API keys never appear: the server key lives in Windows Credential Manager.
- Logs are copied verbatim apart from those substitutions; many are in Italian (the operator's language).
- Model weights, `.npz`/`.npy` fixtures, packs, binaries and build logs are not included.
