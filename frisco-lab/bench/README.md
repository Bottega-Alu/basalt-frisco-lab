# Benchmarks and tests (2026-11-20 → 2026-11-30)

Machine for every number: RTX 5080 16 GB (PCIe 5 **x8**, 360 W limit), Ryzen 9 9950X3D (7800X3D before
2026-11-23 afternoon), 4x32 GB DDR5 at 3600 MT/s, Windows 11. Numbers are single runs or 2-3 reps unless stated;
treat ±10 % as noise (see "run-to-run drift" in [../docs/LESSONS.md](../docs/LESSONS.md)).

Three kinds of measurement appear and are **not interchangeable**:

- **native**: a Python harness drives `basalt.exe` directly over its stdin protocol (`engine_gate.Engine`), greedy,
  fixed token counts, engine clock (`DONE` line). Used for A/Bs of the same binary.
- **API**: streaming `/v1/chat/completions` through the router (`bench_api.py`, smoke scripts); client-side clock,
  includes server overhead and the model's default sampling/drafter.
- **basalt-bench / basalt-probe**: upstream's own tools (`--community` rows, probe sweeps).

## Headline numbers

| Topic | Result | Source |
|---|---|---|
| Gemma 4 port, split decode (29/11) | decode @16k ctx: **22.2 → 106.4 tok/s** (split off → on, same binary) | [gemma4-split-decode/dec-s1-split0.log](gemma4-split-decode/dec-s1-split0.log), [dec-s1-split1.log](gemma4-split-decode/dec-s1-split1.log) |
| | decode @2k: 37.6-56.7 → 128.0-128.1; @48 tok: 69.8-118.5 → 126.8-131.9 tok/s | same |
| | kernel parity split vs simple max\|d\| ≤ 3.6e-6; 1-row global attention at 16k 2.86 → 0.24 ms (x11.9) | [parity-split1.log](gemma4-split-decode/parity-split1.log) |
| | gate (split on) top-1 conv/struct/prose 97.0 / 98.5 / 92.9 %, top-5 100 % → GATE OK | [gate-s1-split1.log](gemma4-split-decode/gate-s1-split1.log) |
| | API smoke on the installed build: short 125.4 tok/s, 14,964-tok prompt → 100.3 tok/s decode, 2977 tok/s prefill | [smoke-split-2026-11-29.log](gemma4-split-decode/smoke-split-2026-11-29.log) |
| | 64k native: 65,272-tok prompt, prefill 33.75 s (~1934 tok/s), 256 tok at **58.5 tok/s**, 3/3 needles | [gemma64k-result.json](gemma4-split-decode/gemma64k-result.json) |
| Gemma 4 ours vs upstream (30/11, same window, same harness) | prefill 2k-16k: ours **3,047-3,517** vs upstream **12,400-17,474 tok/s** (~4.5x) | [gemma4-vs-upstream/dec-ours.log](gemma4-vs-upstream/dec-ours.log), [dec-up-nospec.log](gemma4-vs-upstream/dec-up-nospec.log), [dec-up-spec.log](gemma4-vs-upstream/dec-up-spec.log) |
| | decode no drafter: ours **75.8-88.1** vs upstream **139.4-171.0 tok/s** (~1.9x) | dec-ours.log, dec-up-nospec.log |
| | decode with drafter: upstream 143.9-384.4 (KV default), 211.6-494.9 tok/s (`--kv fp8`) (~3x ours) | [dec-up-spec.log](gemma4-vs-upstream/dec-up-spec.log), [dec-up-fp8.log](gemma4-vs-upstream/dec-up-fp8.log) |
| | gate top-1 conv/struct/prose: ours 97.0 / 98.5 / 92.9, upstream 96.0 / 98.5 / 90.5 % — both GATE OK | [gate-ours.log](gemma4-vs-upstream/gate-ours.log), [gate-up.log](gemma4-vs-upstream/gate-up.log) |
| | API smoke after switching the install: gemma short 173.3 tok/s, thinking 201.9 tok/s, tool call ok | [smoke-upstream-2026-11-30.log](gemma4-vs-upstream/smoke-upstream-2026-11-30.log) |
| Gemma 4 port history (22-23/11) | v1 gate 96.0 / 98.5 / 95.2 %; decode ~54 tok/s incl. prompt | [gemma4-port/gate-v1.log](gemma4-port/gate-v1.log), [PLAN.md](gemma4-port/PLAN.md) |
| | phase 5: pp512 2379, pp2048 3075, pp8192 2248, pp16000 **1650** tok/s; gate 97.0 / 98.5 / 92.9 % | [pp-p5-final.log](gemma4-port/pp-p5-final.log), [gate-p5-final.log](gemma4-port/gate-p5-final.log) |
| | tiled prompt attention + graphs: pp16000 **3929** tok/s; decode 110.7-113.2 tok/s short, 56 tok/s after 3.8k | [pp-merge.log](gemma4-port/pp-merge.log), [decode-merge.log](gemma4-port/decode-merge.log) |
| | after upstream merge (23/11): gate 96.0 / 98.5 / 94.0 % | [gate-upstream.log](gemma4-port/gate-upstream.log) |
| Qwen3.8 Flash-Next long context (29/11, native, DQ6_K pack) | 64k-128k windows, int8 and k8v4 KV: all 6 runs recovered 3/3 codes; prefill **3,708-5,182 tok/s** | [qwen-flash-next-long-context/cw-live-20261129/summary.csv](qwen-flash-next-long-context/cw-live-20261129/summary.csv) |
| | 128k sustained, 2 turns x 512 tok: prefill 3,878 (int8) / 3,694 (k8v4) tok/s, decode **44.8-48.0 tok/s**, 2nd turn reused 129,983 tok (0.69 s prefill) | [cw-sustained-live-20261129/results.json](qwen-flash-next-long-context/cw-sustained-live-20261129/results.json) |
| Qwen3-Coder-30B-A3B port (Codex, branch `qwen3-moe`, not installed) | gate vs BF16 reference: bugfix/chat/coding 16/16, tools 9/9, tools_result 6/6, **chat_long 9/11** top-1 (11/11 top-5) | [qwen3-coder/gate-basalt-05.log](qwen3-coder/gate-basalt-05.log) |
| | decode / prefill by window (KV fp16): 8k 58.9 / 1809, 16k 60.5 / 1545, 32k 34.7 / 1001, 64k **19.0** / 634 tok/s; experts on GPU 79 → 34 of 128 | [windows-8k-64k.log](qwen3-coder/windows-8k-64k.log), [windows-32k-64k-cache-floor.log](qwen3-coder/windows-32k-64k-cache-floor.log) |
| | KV int8 A/B at 64k (ABBA): decode 23.5 / 23.7 (int8) vs 19.3 / 20.0 (fp16) tok/s; prefill 566-569 vs 614-620; experts on GPU 59 vs 34 | [kv-abba-64k-final.log](qwen3-coder/kv-abba-64k-final.log) |
| | KV int8 at 32k: decode 43.9 tok/s (vs 34.7 fp16), 72/128 experts on GPU | [kv-int8-32k.log](qwen3-coder/kv-int8-32k.log) |
| | API short chat 119.2 tok/s; BF16 CPU reference 6/6 fixtures CHECK OK | [gate-basalt-05/api.log](qwen3-coder/gate-basalt-05/api.log), [fixtures-official-greedy/check_full_ant.log](qwen3-coder/fixtures-official-greedy/check_full_ant.log) |
| Router API bench (24/11, BIOS 4.43, 9950X3D) | decode: gemma (port) 115-119, qwen 63, qwen-abliterated 62-69, qwen-iq3 85-91, inkling 43-50 tok/s; prefill 3.6-4.5k tok/s on 12-13k prompts | [api-router/api-2026-11-24-bios443.log](api-router/api-2026-11-24-bios443.log) |
| | a later run the same night was slower (qwen 48-51, inkling 27-38): it seeded `basalt_norms.json` | [api-2026-11-24-norms.log](api-router/api-2026-11-24-norms.log) |
| basalt-probe, Qwen DQ6_K | 7800X3D (22/11): adapt default 55-57 tok/s, cold prose 37; 9950X3D (23/11): 67-68 tok/s, cold prose 60; suggested `--pool-workers 8`, `--prefill-cpu-share 0.50` | [probe/probe-2026-11-22.txt](probe/probe-2026-11-22.txt), [probe-2026-11-23-9950x3d.txt](probe/probe-2026-11-23-9950x3d.txt) |
| | IQ3_XXS pack: adapt 75-79 tok/s (+18 %); `--vram-reserve-mib 300` no gain (63 vs 65) | [probe-2026-11-22-iq3xxs-*.txt](probe/), [probe-2026-11-22-reserve300-*.txt](probe/) |
| Community rows (`basalt-bench --community`, 23/11) | Qwen3.8-FN DQ6_K: decode 70.1, prefill 16k 4795 / 64k 5267 tok/s; Inkling 2 Mini: decode 55.7, prefill 4920 / 4331 tok/s | [community/Qwen3.8-FN-NVFP4-DQ6_K.log](community/Qwen3.8-FN-NVFP4-DQ6_K.log), [community/Inkling-2-Mini-NVFP4-MX8.log](community/Inkling-2-Mini-NVFP4-MX8.log) |
| Coding bench (23/11, 12 problems, executed tests) | qwen, qwen-abliterated, qwen-iq3 **12/12**; gemma (port) 10/12; inkling 10/12 (2 hit the 12k-token cap with no code) | [coding/run-2026-11-23/summary.json](coding/run-2026-11-23/summary.json) |
| Inkling 2 Mini VRAM (29/11) | loaded 13,603 MiB used of 16,303 (Windows alone 1,657) | [inkling/vram-2026-11-29.txt](inkling/vram-2026-11-29.txt) |
| Usage stats from serve.log (20/11-03/12, 375 real requests, 0 request errors) | token-weighted decode over the whole period: gemma 84.9, qwen 65.3, qwen-abliterated 50.8, qwen-iq3 85.9, inkling 65.4 tok/s; gemma on 30/11 after the upstream switch 161.6 (4 requests) | [serve-stats/serve-stats-2026-12-03.txt](serve-stats/serve-stats-2026-12-03.txt) |
| Hy4-flash NVFP4 (21/11, rejected) | basalt-bench decode 19 / 23 / 19 tok/s (conv/struct/prose) vs Qwen3.8-FN 62 / 87 / 66; 16k prefill and even a 53-token prompt stalled → watchdog → 503 | operator notes only; raw output not kept |

## Folders

| Folder | Content | Scripts |
|---|---|---|
| [gemma4-split-decode/](gemma4-split-decode/) | A/B `GEMMA4_SPLIT=0/1` on the port's binary, gate, kernel parity, 64k native test, API smoke | `run_split.sh`, `dec_bench.py`, `tf_long.py`, `lock.py`, `gemma64k.py` |
| [gemma4-vs-upstream/](gemma4-vs-upstream/) | our port vs upstream main 0d6524cd + `jesdga/Gemma-4-Basalt` NVFP4-F8 pack | `run_cmp.sh`, `dec_cmp.py`, `server.py` (load/unload), `smoke_install.py` |
| [gemma4-port/](gemma4-port/) | port plan and gate/prefill/decode logs from 22-23/11 | `publish_bench.py`; the gate/bench scripts themselves are in this fork at [`bench/gemma4/`](../../bench/gemma4/) |
| [qwen-flash-next-long-context/](qwen-flash-next-long-context/) | 64k/96k/128k needle runs, int8 vs k8v4 KV, sustained 2x512 | `qwen_window.py` |
| [qwen3-coder/](qwen3-coder/) | Qwen3-Coder-30B-A3B port: pack receipt, gate, window/KV sweeps, CPU BF16 reference runner | `gate_basalt.py`, `bench_windows.py`, `run_reference.py`, `runner/` |
| [api-router/](api-router/) | `/v1/chat/completions` bench of every alias | `bench_api.py` |
| [coding/](coding/) | 12 coding problems, answers executed against tests | `run_coding.py`, `problems.py` |
| [probe/](probe/) | `basalt-probe` sweeps (adapt, prefill share, VRAM reserve, IQ3) | `ab_reserve.py`, `probe_iq3.py` |
| [inkling/](inkling/) | Inkling probe attempt (no probe for inkling2) and VRAM snapshot | — |
| [community/](community/) | `basalt-bench --community` rows submitted upstream (PR #613) | — |
| [serve-stats/](serve-stats/) | per-model usage stats from the server log | `serve_stats.py` |

## Notes on the evidence

- The scripts were copied as they ran: they contain absolute paths of this machine (`C:\PROJECTS\basalt\...`),
  read the API key from the OS keyring, and some import `engine_gate.py` from the port's tree. They document the
  method; they are not a portable harness.
- Per-run engine logs, GPU sample CSVs, `.npz` fixtures and the model packs are not included (size / not results).
- `gate-basalt-01/02/04` and `kv-abba-64k.log` of Qwen3-Coder were failed attempts (engine exited before READY,
  `--kv` not yet supported, KeyError in the API smoke); only `kv-abba-64k.log` is kept, as the record of the
  missing flag. The successful reruns are `gate-basalt-03/05` and `kv-abba-64k-final`.
- No gate with `--kv int8` for Qwen3-Coder was found in the logs: the KV int8 request of 30/11 is only half done.
- The "ours" numbers of 30/11 (decode 76-88 tok/s) are ~30 % below what the same binary did on 29/11
  (106-132 tok/s): unexplained, engine log identical. The ours-vs-upstream ratio is valid because both ran in
  the same window, but the absolute "ours" figures of 30/11 are likely low.
