# Muse Glimmer 1.5 NVFP4 (Basalt 0.10.0) vs Mistral 5 Nano (Basalt 0.9.0) on the 5090 (2026-12-20)

Muse Glimmer 1.5 30B (`jesdga/Muse-Glimmer-1.5-Basalt`, 17.98 GiB bit-exact Meta NVFP4 +
DFlash-2 + vision/video, rev `cc9927ff...`, sha256 `81e22de2...`) on **Basalt 0.10.0**
(`--kv nvfp4`), compared against production **Mistral 5 Nano Preview** (`Basalt 0.9.0`,
`--expert-cache 5000 --vision dynamic`) on the desktop RTX 5090 (32 GB VRAM, 60 GiB RAM).

Arms, one server at a time on `:18100`:

- **Nano**: production k8s Deployment (`basalt-nano`, Basalt 0.9.0, MXFP4 + MTP, `--kv int8
  --max-context 262144 --max-running 8 --vram-reserve-mib 512 --expert-cache 5000 --vision
  dynamic`), via `kubectl port-forward`.
- **Glimmer**: Basalt 0.10.0 (`basalt:0.10.0-local`, archive sha256 `9770620d...`),
  `Muse-Glimmer-1.5-30B-NVFP4.basalt`, `--kv nvfp4 --max-context 262144 --max-running 8
  --vram-reserve-mib 3072 --vision dynamic` (DFlash-2 `--spec 16` default).

`ab_5090_glimmer.sh` runs everything. `reasoning_effort: low` for both arms in speed blocks
(Basalt maps `enable_thinking: false` to `low` on both models).

## Speed

Blocks alternate Nano, Glimmer x3; each block is 2x `bench_speed.py` + 2x
`bench_code_long.py --long-max-tokens 512`. tok/s, median of 6 (range):

| | Nano (prod Basalt 0.9.0, `cache 5000`) | **Glimmer 1.5 NVFP4 (Basalt 0.10.0)** | Glimmer `--spec 0` (n=2) | *Glimmer llama.cpp (12-18)* |
|---|---|---|---|---|
| decode, 1 stream (story) | 160.3 (73.5–177.0) | **187.6** (180.4–198.0) | 97.7 (97.5–97.9) | *108.8* |
| code decode, temp 0, 1024 tok | 160.2 (86.7–189.9) | **495.3** (455.3–530.5) | - | *357.4* |
| aggregate, 8 streams | 369.3 (196.9–383.5) | **603.2** (597.4–617.3) | **671.4** (671.0–671.7) | *271.7 (491 no spec)* |
| prefill, ~14k prompt | 10.5k (10.1k–10.9k) | **13.3k** (12.2k–13.4k) | 12.5k | *4.1k* |
| decode after ~14k context | 151.2 (47.1–160.5) | **163.5** (145.7–180.4) | 91.8 | *117.3* |
| ~85k-token prompt: prefill | **10.0k** (6.1k–12.4k) | 7.94k (7.53k–7.98k) | - | *3.60k* |
| ~85k-token prompt: time to answer | **8.6 s** (7.0–14.1) | 10.4 s (10.4–11.0) | - | *23.0 s* |

0 errors on either side; all 12 long-prompt needles answered correctly; every code run hit
1024 tokens.

**Memory & load:** Glimmer loaded **16.3 GiB in 3.1 s**, used **23.2 GiB VRAM** (9.0 GiB free
with desktop) and left **44.9 GiB of host RAM available** (vs Nano's **12.7–13.2 GiB**
available and 25.6–26.3 GiB VRAM).

**Limiter:** Without DFlash-2 (`--spec 0`), Glimmer decoded 97.7 tok/s against a ~114 tok/s
bandwidth ceiling on its ~15.7 GB NVFP4 weights (~86% of theoretical 5090 bandwidth, vs
llama.cpp's 71.5 tok/s). DFlash-2 (`--spec 16`) lifted prose 1.9x (to 187.6 tok/s) and code
5.1x (to 495.3 tok/s) while costing only ~10% on 8-stream aggregate (603 vs 671 tok/s).
W4A4 FP4 tensor-core prefill hit 13.3k tok/s at 14k (3.3x llama.cpp's int8 MMQ path).

## Quality: MMLU-Pro, coding, vision

- **MMLU-Pro (`low`, same 210 seeded questions, parquet `0e24a191921c`):** **177/210 = 84.3%**
  (0 errors, 0 truncated, 70.0k completion tokens, **87 s wall**). Identical accuracy to
  llama.cpp INT4 (`177/210 = 84.3%`, 158 s), confirming Meta's NVFP4 + `--kv nvfp4` loses no
  measurable quality here, and 6x faster wall time than Nano `low` (`173/210 = 82.4%`, 544 s).
- **Coding suite (`hard_compare.py --coding-only --thinking`, 8 turns):** **8/8 turns passed**
  (38.2k completion tokens, **109.8 s**), vs Nano's 8/8 in 229 s and Qwen4's 8/8 in 93 s.
- **Vision (`vision_check.py` cases with `max_tokens=512`):** **5/5 PASS** in 3 s
  (`receipt`, `chart`, `table`, `shapes`, `sign`, 72 tokens on `sign`). Note: `vision_check.py`'s
  default `max_tokens=64` truncates Glimmer mid-thinking (`1/5`); CleanFlix uses `max_tokens=256`.

## Jarvis live evaluator

`jarvis 60c1428`, 48 synthetic cases, production settings (`temp 0`, `max_tokens 512`, strict
tool schemas, `enable_thinking: false`), alternating Nano, Glimmer x3:

| | runs (/48) | case latency median / p90 / max | cold first / warm max |
|---|---|---|---|
| Nano (prod Basalt 0.9.0) | **47, 45, 46** | 1,509 / 2,565 / 3,873 ms | 1,856 / 3,873 ms |
| **Glimmer 1.5 NVFP4 (Basalt 0.10.0)** | 45, 45, 45 | **416 / 845 / 1,993 ms** | **1,156 / 1,993 ms** |
| *Glimmer llama.cpp (2026-12-18)* | *46, 46, 46* | *657 / 1,428 / 7,250 ms* | *7,250 / 3,100 ms* |

- **Glimmer latency:** **3.6x faster median than Nano** (416 vs 1,509 ms), **3.0x faster p90**
  (845 vs 2,565 ms), **1.16 s cold start** (6.3x faster than llama.cpp's 7.3 s), and **<2.0 s
  max across all 144 cases** — faster than MacBook Qwen4 (`591 ms` med / `5.2 s` cold) while
  making 0 destructive/wrong actions.
- **Glimmer's 3 identical misses across all 3 runs:**
  - `heldout-message-refusal`: one extra `describe_person("Riley")` read before the correct refusal.
  - `heldout-calendar-read`: passed `span="2026-09-09"` instead of `"tomorrow"` and reported inability.
  - `heldout-task-duplicate`: tried `complete_task(title="appointment task")` (failed cleanly), then listed tasks and completed the right `task_id=41` on turn 1.
- **Nano's misses** were extra `describe_person` / `get_calendar` reads (0 destructive actions).

## Verdict

Glimmer 1.5 NVFP4 on Basalt 0.10.0 is the clear best fit for the RTX 5090: faster than Nano
on every decode and concurrency metric (3.1x on code, 1.6x on 8-stream), **3.6x faster on
Jarvis** (`416 ms` median, `1.16 s` cold), equal or higher on MMLU-Pro (`84.3%` in 87 s),
8/8 coding in 110 s, 5/5 vision, and **frees ~32 GiB of desktop RAM** (~45 GiB available vs
13 GiB with Nano).
