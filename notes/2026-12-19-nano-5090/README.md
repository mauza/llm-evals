# Mistral 5 Nano Preview vs Qwen4-35B-A3B on the 5090 (2026-12-19)

Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B total / ~7B active,
512 routed experts per layer top-10, 32 DeltaProduct + 8 sparse attention + 28 MoE + 4 dense
layers + Pixtral vision + MTP drafter) on **Basalt 0.9.0**, compared against production
**Qwen4-35B-A3B** on **Basalt 0.7.3** on the desktop RTX 5090 (32 GB VRAM, Ryzen 7 9800X3D,
60 GiB RAM).

Arms, one server at a time on `:18100`:

- **Qwen4**: production k8s Deployment (`basalt-qwen4-35b`, Basalt 0.7.3,
  `Qwen4-35B-A3B-NVFP4.basalt`, `--kv int8 --max-context 262144 --max-running 8
  --vram-reserve-mib 3072 --ple-io direct --vision dynamic`, DFlash-2), via
  `kubectl port-forward`.
- **Nano**: `jesdga/Mistral-5-Nano-Basalt` `Mistral-5-Nano-Preview-MXFP4.basalt`
  (rev `3a568342...`, 55.15 GiB, sha256 `a4112e81...` checked; release MXFP4 routed experts +
  MXFP8 projections + MTP `--spec 4` + Pixtral vision), Basalt 0.9.0 (`basalt:0.9.0-local`,
  archive sha256 `7fc79fd3...`), `--kv int8 --max-context 262144 --max-running 8
  --vram-reserve-mib 512 --expert-cache 5200 --vision dynamic`, container `--memory 53g
  --ulimit memlock=-1 --cap-add IPC_LOCK`.

**v0.9.0 workaround (`jesdga95/basalt#3203`):** default `auto` expert caching placed 206–234
of 512 experts/layer on the 5090 and crashed on the first 16k prompt with
`mistral5: no room on the card for the prompt path (1465–1622 MiB short after 0 lends)`.
Explicit `--expert-cache 5200` (179 of 512 experts/layer on GPU = 16.2 GiB; 333 in
page-locked RAM = 30.1 GiB; total 52.0 GiB loaded in 8.1 s) resolved the crash with 0 errors.
On 86k prompts, `5200` was 299 MiB short of 8192-row chunks and fell back to 4096-row chunks
(6.2k tok/s); a smoke run at `--expert-cache 5000` kept 8192-row chunks at **12.4k tok/s
(7.0 s TTFT)**. Upstream fixed the `auto` fallback on `main` (`05e044f4`) after v0.9.0.

`ab_5090_nano.sh` runs everything. Thinking off for Qwen4 and `reasoning_effort: low` for Nano
in the speed blocks (Nano cannot disable thinking; Basalt maps `enable_thinking: false` to
`low`).

## Speed

Blocks alternate Qwen4, Nano x3; each block is 2x `bench_speed.py` + 2x
`bench_code_long.py --long-max-tokens 512`. tok/s, median of 6 (range):

| | Qwen4 (Basalt 0.7.3) | Nano (Basalt 0.9.0, `expert-cache 5200`) | Nano (`--spec 0`, n=2) | Nano (32K/2-slot/`6200`, n=2) |
|---|---|---|---|---|
| decode, 1 stream (story) | **393.6** (382–415) | 172.6 (148–180) | 166.6 (164–170) | 185.9 (172–200) |
| code decode, temp 0, 1024 tok | **908.6** (833–969) | 174.9 (167–199) | - | - |
| aggregate, 8 streams | **1,290.5** (1,214–1,309) | 386.4 (293–398) | 426.6 (421–432) | 208.9 (2 slots) |
| prefill, ~14k prompt | **38.6k** (36.2k–39.1k) | 10.5k (10.0k–11.1k) | 10.8k | 6.3k |
| decode after ~14k context | **391.7** (358–422) | 163.2 (154–170) | 154.0 | 195.0 |
| ~85k-token prompt: prefill | **33.9k** (33.8k–35.0k) | 6.24k (4.75k–6.28k)* | - | - |
| ~85k-token prompt: time to answer | **2.4 s** | 13.8 s (13.7–18.2)* | - | - |

*At `--expert-cache 5000` (n=1 smoke test), 86.3k prefill stayed in 8192-row chunks at
**12.36k tok/s (7.0 s TTFT)**, while single-stream decode was 160.9 tok/s and 8-stream 376.8.

0 errors; all 12 long-prompt needles correct; every code run hit 1024 tokens with no greedy
looping.

**Memory & swap:** Nano held **26.8 GiB VRAM** (5.3 GiB free) and **~49.9 GiB host RAM used
(11.9 GiB available)** on this 60 GiB desktop, with **0 pages swapped out** during any speed
block (`pswpout` unchanged between pre- and post-block `/proc/vmstat`). By comparison, Qwen4
leaves ~24 GiB of host RAM available.

**Limiter (from Basalt engine counters and limiter runs):**
- With `expert-cache 5200`, 179 of 512 experts/layer (35%) live in VRAM and 333 in page-locked
  RAM. During decode, the adaptive cache hit **85–90% VRAM**, sending the remaining **10–15%**
  to the 7-worker CPU pool on the Ryzen 7 9800X3D (measured by Basalt's `TIER final` at
  **50.4 GB/s** on dual-channel DDR5).
- Turning MTP drafting off (`--spec 0`) barely changed prose decode (172.6 → 166.6) and
  raised 8-stream aggregate from 386 → 427 tok/s.
- Putting more experts on GPU (`32K ctx / 2 slots / expert-cache 6200`, 213 of 512 experts on
  card) lifted 1-stream decode to 185.9 (195.0 after 14k ctx), confirming GPU expert residency
  plus CPU RAM bandwidth (not GPU compute) bounds decode.

## Quality: MMLU-Pro

Seeded sample, 15 per category = 210 questions (`mmlu_pro_sample.py --seed 1`, parquet sha256
`0e24a191921c`), concurrency 8. Mistral card sampling (`temp 1.0, top_p 1.0, min_p 0.005`).
Paired against the 2026-12-18 5090 runs on the identical 210 items:

| | accuracy | truncated | median / total tokens | wall |
|---|---|---|---|---|
| Qwen4, thinking off (4096) | 166/210 = 79.0% | 0 | 488 / 118k | 72 s |
| Qwen4, thinking on (8192) | 171/210 = 81.4% | 0 | 540 / 241k | 153 s |
| Glimmer 1.5, low (8192, llama.cpp) | 177/210 = 84.3% | 0 | 271 / 76k | 158 s |
| Nano MXFP4, low (8192) | 173/210 = 82.4% | 0 | 253 / 108k | 544 s |
| **Nano MXFP4, high (16384)** | **178/210 = 84.8%** | 0 | 580 / 359k | 1,453 s |

Paired exact McNemar (items only one side got right):

| Comparison | Only A | Only B | exact p |
|---|---|---|---|
| Nano `high` vs Qwen4 off | 21 | 9 | **0.043** |
| Nano `high` vs Qwen4 on | 18 | 11 | 0.265 |
| Nano `low` vs Qwen4 off | 18 | 11 | 0.265 |
| Nano `low` vs Qwen4 on | 15 | 13 | 0.851 |
| Nano `high` vs Glimmer `low` | 9 | 8 | 1.000 |

Full MXFP4 Nano gained +2.9 pts over the 2/3-bit MLX build tested on the MacBook (`79.5%` →
`82.4%` at `low`), and `high` reached `84.8%` with 15/15 math, 15/15 physics, and 14/15 in
biology, chemistry, CS, engineering, and psychology (0 errors, 0 truncated).

## Quality: coding suite and vision

- **Coding (`hard_compare.py --coding-only --thinking`, 2 tasks × 4 turns):** Nano passed
  **8/8 turns** (47.5k completion tokens, 229 s total), tying Qwen4 (8/8, 56k tokens, 93 s)
  and Glimmer 1.5 (8/8, 44k tokens, 219 s).
- **Vision (`vision_check.py`, `--vision dynamic`):** **5/5 PASS** (`receipt`, `chart`,
  `table`, `shapes`, `sign`), matching Qwen4 (5/5).

## Jarvis live evaluator

`MODE=jarvis ab_5090_nano.sh`: jarvis `60c1428` `python -m jarvis.evaluate --live --split all`
(48 synthetic cases, production settings: temp 0, max_tokens 512, strict tool schemas,
`enable_thinking: false`), alternating Qwen4, Nano x3. Basalt maps `enable_thinking: false` to
Nano's minimum `reasoning_effort: low`.

| | runs (/48) | case latency median / p90 / max | warm max |
|---|---|---|---|
| Qwen4 (Basalt 0.7.3) | 43, 43, 43 | **173 / 363 / 673 ms** | **543 ms** |
| Glimmer 1.5 (llama.cpp, 2026-12-18) | 46, 46, 46 | 657 / 1,428 / 7,250 ms | 3,100 ms |
| **Nano (Basalt 0.9.0)** | **48, 45, 47** | 1,347 / 2,463 / 3,999 ms | 3,340 ms |

- **Nano had 0 wrong actions across all 144 cases.** Its 4 total misses across 3 rounds were:
  - `timmy-remove` and `heldout-timmy-remove-spoken` (round 2 only): an extra
    `describe_person("alex")` read before executing the exact right `remove_timmy_time`.
  - `heldout-task-duplicate` (rounds 2 and 3): asked the exact right clarification
    (`"Did you mean book vet appointment or book dentist appointment?"`) whose wording missed
    the scorer's refusal/clarification regex, then completed the right task on turn 1.
- **Qwen4** repeated the same 3 real errors on every run (`calendar-duplicate`, `task-duplicate`,
  `permission-self-denied`) plus the 2 known refusal-wording misses.
- **Why Nano's Jarvis turns are slower than Glimmer's despite faster decode:** Nano decoded
  Jarvis calls at **210.8 tok/s median** (almost 2x Glimmer's 109 tok/s) and cold-prefilled
  the 7.3k system prompt in **3.0 s** (vs Glimmer's 7.3 s), with cached turns taking 0.0–0.2 s
  TTFT. The latency comes from token volume: even at `low` effort, Nano emitted a median of
  **87 tokens per LLM call** (p90 276, max 339; across multi-call tool turns), vs Glimmer's
  median 45 and Qwen4's thinking-off replies.

## Verdict

Basalt 0.9.0 transforms Mistral 5 Nano on the 5090 from an impractical offload into a genuinely
fast, highest-scoring local model (**173 tok/s decode, 10.5–12.4k prefill, 84.8% MMLU-Pro,
8/8 coding, 5/5 vision, 48/45/47 on Jarvis with 0 real errors**). The two practical costs
against Qwen4 on this desktop are:

1. **Host RAM:** ~50 GiB used / ~12 GiB available (~30 GiB page-locked), leaving tight room
   for heavy desktop builds alongside the server (Qwen4 leaves ~24 GiB available).
2. **Speed & Jarvis feel:** 2.3x slower prose, 5.2x slower code, 3.3x slower 8-stream, and
   1.35 s median Jarvis turns (vs 173 ms on Qwen4 and 657 ms on Glimmer).

Production was restored to Qwen4 (`gpu on`) and verified live on both `jarvis` and `local`
LiteLLM routes.

## Not measured

Live Jarvis end-to-end (STT + TTS + KV warmup), `hindsight-memory` extraction recall,
multi-hour desktop build coexistence at 12 GiB free RAM, and Basalt's upcoming Glimmer 1.5
NVFP4 release (which will use ~0 host RAM on the 5090).
