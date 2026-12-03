One community-1 row from [Bottega Alu](https://github.com/Bottega-Alu): Inkling 2 Mini, NVFP4-MX8 pack, on a single RTX 5080 16 GB (360 W) under Windows 11, Ryzen 9 9950X3D, 4x32 GB DDR5 at 3600 MT/s, with 0 SSD spill.

- decode 55.7 tok/s (conv 57.0, struct 54.9, prose 61.2)
- prefill 4920 tok/s at 16k, 4331 tok/s at 64k

Produced by `basalt-bench --community --submitter Bottega-Alu`, with `--fixtures data/bench/inkling2` because the install's default fixtures are Qwen's. `tools/check_benchmarks.py` passes (146 runs).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
