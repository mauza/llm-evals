# Mistral 5 Nano vs Qwen4-35B-A3B on the MacBook Pro M3 Max 64 GB (2026-12-18)

Question: is Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B
active, released 2026-12-17) worth running on the M3 Max (40-core GPU, 400 GB/s, 64 GB) in
place of production Qwen4 on Splash? Mistral 5 Flash (422B / 24B, smallest GGUF 233 GB) does
not fit this Mac or the 5090 box at all, so it was not tested.

Answer: no. Nano on MLX matches Qwen4 with thinking off on the MMLU-Pro sample, loses to Qwen4
with thinking on, and is 2.5x slower to decode, 5x slower on code and 2.5x slower to read prompts.

## Arms

- **Qwen4**: production Splash 1.8.2, `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` (launchd
  `ai.inco.splash`), DFlash2 drafting.
- **Nano MLX**: `botdevhq/Mistral-5-Nano-95B-MLX-64GB` (rev 24adbd3, BG4v3 trellis 2/3-bit
  experts, native MXFP8 spine, MTP), `botdevhq/mlx-serve` v26.12.4-botdev.7 prebuilt runtime
  (`botdev-local` 0.1.0, SHA-256 verified), `--ctx-size 65536 --max-concurrent 4 --mtp
  --no-drafter --skip-mem-preflight`. 38.9 GiB resident; no sysctl change.
- **Nano Q3_K_M**: `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF` rev 00da9f5 (47.6 GB, sha256
  2aa9ec38...), llama.cpp ef5421c (Metal, includes NemoChonk PRs #35028 and #35052),
  `-ngl 99 -fa on -c 65536 -np 4 --kv-unified --jinja`, `iogpu.wired_limit_mb=55296`.
- **Nano IQ2_M**: `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` rev 5b23cec (37.0 GB,
  sha256 b5975acc...), same llama.cpp flags, default wired limit.

Nano cannot turn reasoning off; `reasoning_effort` low is its minimum (`chat_template_kwargs`
for llama.cpp, top-level for mlx-serve; both sent). Nano sampling per its card: temperature 1.0,
top_p 1.0, min_p 0.005. Greedy (temp 0) made the IQ2_M build loop in its reasoning on a trivial
question, so the code test ran Nano at the card's sampling, not greedy. Qwen4 ran thinking off
for speed, as in earlier notes.

## Speed (`ab_mbp.sh`: `bench_speed.py` x3 + `bench_code_long.py` x3 per block, one server at a time)

tok/s, median (range), n=3 per cell (IQ2_M: n=6 for the bench_speed rows, two blocks).

| | Qwen4 (Splash) | Nano MLX | Nano Q3_K_M | Nano IQ2_M |
|---|---|---|---|---|
| decode, 1 stream | **88.2** (84.6-92.4) | 35.5 (26.7-36.7) | 34.3 (33.1-35.7) | 31.5 (28.6-33.1) |
| 8 requests at once, total | **207** (198-216) | 83 (69-112) | 65 (63-68) | 68 (66-71) |
| prefill, ~14k prompt | **1325** | 541 | 343 | 362 |
| decode after ~14k context | **87.7** | 29.8 | 32.9 | 29.6 |
| code, 1024 tokens | **173.9** (154-177) | 34.0 (32.8-34.3) | 31.6 (30.9-32.0) | 29.4 (28.0-29.5) |
| 27.6k-token needle, time to answer | **21.0 s** | 56.2 s | 91.7 s | 86.6 s |
| lowest free memory in block | 45% | 25% | 12% | 37% |

0 errors, every needle answered correctly, every output hit its exact length. No swapouts during
any block (`mem.log`; one burst of 272 at the Q3 to IQ2 switch). Splash and mlx-serve cap
concurrency below 8, so the 8-request row queues. Only round 1 ran for all arms (plus a second
IQ2_M speed block): the run was stopped to keep only the MLX build, so this is not interleaved A/B;
the Qwen4 numbers match earlier runs (82.2 decode on 2026-12-14). Limiter not profiled. IQ2_M is
slower than Q3_K_M despite being smaller, which points at IQ dequant cost on Metal, not bandwidth.

During MMLU (4 concurrent non-streamed requests) mlx-serve decoded only ~7.8 tok/s per request,
~31 tok/s total, well under the 83 tok/s total of the speed test. Not explained.

## Quality: MMLU-Pro seeded sample (`mmlu_pro_sample.py --seed 1`, 15/category = 210)

Same items as the 2026-12-04 notes, concurrency 4.

| | accuracy | truncated | answered-only accuracy | completion tokens | wall |
|---|---|---|---|---|---|
| Nano MLX, reasoning low, 8192 cap | 167/210 = 79.5% | 2 | 80.3% | 148k | 80 min |
| Qwen4, thinking off, 4096 cap | 164/210 = 78.1% | 1 | 78.5% | 132k | 13 min |
| Qwen4, thinking on, 8192 cap | **174/210 = 82.9%** | 9 | 86.6% | 266k | 24 min |

Paired: Nano right / Qwen4-off wrong on 18 items vs 15 the other way (exact McNemar p=0.73, a tie).
Nano vs Qwen4-on: 9 vs 16 (p=0.23, Qwen4 ahead but not significant at n=210). Nano won math
(15/15) and lost health (8 vs 12/11), history and other; Qwen4 thinking-off lost philosophy (7/15).
Qwen4 on this Mac scored like Qwen4 on the 5090 (Basalt, 79.5% thinking off).

## Not measured

Tool calling, agentic or coding tasks (Mistral's claimed gains are on AutomationBench,
Terminal-Bench, CritPt, hallucination), Nano at `high` effort, vision, quality of the Q3_K_M
and IQ2_M builds, MLX speed with prompt cache on.
