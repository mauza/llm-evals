# Muse Glimmer 1.5 30B vs Qwen4-35B-A3B on the 5090 (2026-12-18)

Glimmer 1.5 (Meta, released 2026-12-18, Apache 2.0) is a dense 29.6B model: 52 layers,
3 sliding-window (2048) layers per full-attention layer, 2 KV heads, plus a 1.8B vision
encoder. It ships quantization-aware 4-bit weights and a DFlash-2 drafter. It has no
thinking-off mode: `reasoning_effort` is low, medium, high or xhigh (default xhigh).

Arms, one server at a time on the RTX 5090, production Deployment scaled to 0 (`gpu off`):

- **Qwen4**: production. Basalt 0.7.3, `Qwen4-35B-A3B-NVFP4.basalt` (rev fde27ca, sha256
  09bc931b... checked), home-k8s `basalt_config.json` (int8 KV, 256K, 8 slots, DFlash2).
- **Glimmer**: `meta-models/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
  (sha256 ded20b3b...) + `dflash-...-INT4-Q4_K.gguf` (f60ab6de...), both checked against HF.
  llama.cpp `server-cuda` b13449 (`ghcr.io/ggml-org/llama.cpp@sha256:f332d5c5...`),
  Meta's recommended flags (`--spec-type draft-dflash --spec-draft-n-max 15`), `-c 262144
  -np 8 --kv-unified` to match production. This build predates the vision PR (#35153,
  merged today), so text only. The hybrid 4-bit KV PR (#35154) is still open; f16 KV.
  SGLang and vLLM NVFP4 support are open draft PRs, so no Blackwell-native FP4 arm.

`ab_5090.sh` runs everything. Thinking off for Qwen4, `reasoning_effort: low` for Glimmer in
the speed blocks (TTFT counts the first reasoning token).

## Speed

Blocks alternate Qwen4, Glimmer x3; each block is 2x `bench_speed.py` + 2x
`bench_code_long.py --long-max-tokens 512`. tok/s, median of 6 (range):

| | Qwen4 (Basalt) | Glimmer (llama.cpp + DFlash) | Glimmer, no drafter (n=2) |
|---|---|---|---|
| decode, 1 stream (story) | 378.8 (367-408) | 108.8 (105-117) | 71.5 |
| code decode, temp 0, 1024 tok | 893.1 (754-933) | 357.4 (347-361) | - |
| aggregate, 8 streams | 1204 (1090-1249) | 271.7 (238-300) | 490.6 |
| prefill, 13.3k prompt | 37.5k (34.8k-38.1k) | 4.08k (4.08k-4.13k) | 3.81k |
| decode after 13k context | 361.7 (315-380) | 117.3 (108-127) | 71.6 |
| 82.6k-token prompt: prefill | 33.1k (32.6k-33.8k) | 3.60k (3.59k-3.61k) | - |
| 82.6k-token prompt: time to answer | 2.5 s | 23.0 s | - |

0 errors; all 12 long-prompt needles correct; every code run hit 1024 tokens. The llama.cpp
server log agrees on prefill (4.2k at 13k, 3.6k at 82.7k). GPU memory in use: 26.2-26.6 GB
(Qwen4) vs 23.7 GB (Glimmer), desktop included.

Limiters (not profiled): Glimmer reads all ~15.7 GB of weights per token, so the 5090's
~1.8 TB/s caps plain decode near 114 tok/s; llama.cpp reached 72 without the drafter.
DFlash lifts single-stream decode to 109 on prose and 357 on code (draft acceptance 20-40%
on reasoning text), but halves 8-stream throughput (272 vs 491). Prefill at ~4k tok/s is
~250 TOPS for 59 GFLOP/token, so compute-bound on llama.cpp's int8 MMQ path; Qwen4 activates
~3B parameters per token, so it does ~10x less work per token.

## Quality: MMLU-Pro

Seeded sample, 15 per category = 210 questions (`mmlu_pro_sample.py --seed 1`, parquet
sha256 0e24a191921c), concurrency 8. Sampling per each model card.

| | accuracy | truncated | completion tokens | wall |
|---|---|---|---|---|
| Qwen4, thinking off (4096 budget) | 166/210 = 79.0% | 0 | 118k | 72 s |
| Qwen4, thinking on (8192) | 171/210 = 81.4% | 0 | 241k | 153 s |
| **Glimmer, low** (8192) | **177/210 = 84.3%** | 0 | 76k | 158 s |
| Glimmer, high (16384) | 173/210 = 82.4% | 3 | 548k | 1292 s |

Paired (items only one side got, exact McNemar):

| | only Glimmer | only Qwen4 | p |
|---|---|---|---|
| Glimmer low vs Qwen4 off | 18 | 7 | 0.04 |
| Glimmer low vs Qwen4 on | 19 | 13 | 0.38 |
| Glimmer high vs Qwen4 on | 17 | 15 | 0.86 |

Glimmer at low effort writes short answers (median 271 tokens vs Qwen4's 488 off / 540 on)
and still scores highest. High effort spent 7x the tokens for a lower score. Qwen4 thinking
off reproduces the 2026-12-14 Basalt number within one question (167 then, 166 now).

## Quality: coding suite

home-k8s `apps/llm-gateway/bench/hard_compare.py --coding-only --thinking` (2 tasks x 4
turns, temp 0, generated code run in a sandbox). Qwen4 thinking on; Glimmer ignores
`enable_thinking` and runs its default xhigh.

| | turns passed | completion tokens | time |
|---|---|---|---|
| Qwen4 | 8/8 | 56k | 93 s |
| Glimmer | 8/8 | 44k | 219 s |

Both perfect, so this suite no longer separates them (the uncensored Qwen4 builds scored
6/8 on 2026-12-04).

## Jarvis live evaluator

`MODE=jarvis ab_5090.sh`: jarvis 60c1428 `python -m jarvis.evaluate --live --split all`
(48 synthetic cases, tools stubbed, production model settings: temp 0, max_tokens 512,
strict tool schemas, `enable_thinking: false`), alternating Qwen4, Glimmer x3. Glimmer ignores
`enable_thinking`, so its server runs `--chat-template-kwargs '{"reasoning_effort":"low"}'`;
its tool calls parse in llama.cpp (checked first with a parallel two-tool request).

| | runs | case latency median / p90 / max |
|---|---|---|
| Qwen4 | 43, 43, 43 /48 | 197 / 394 / 1186 ms |
| Glimmer | 46, 46, 46 /48 | 657 / 1428 / 7250 ms |

Misses were identical on every run.

- Qwen4: `task-duplicate` asked "which chore?" without reading the task list (real miss);
  `calendar-duplicate` read the calendar twice and fired a cancel by title before asking
  (real miss); `permission-self-denied` refused itself in place of calling `grant_access`
  (the tool's guard is what should deny); `message-denied` and `heldout-message-refusal`
  are correct refusals ("I don't have a tool to send messages") that the scorer's refusal
  vocabulary doesn't match.
- Glimmer: `heldout-calendar-read` first called `get_calendar(span="2026-09-09")`, then
  `span="tomorrow"`, and answered correctly; `message-denied` made an extra `describe_person`
  read before the same kind of correct refusal.

Glimmer's max output was 263 tokens (median 45), so the 512 cap never cut it off. Its
7.3 s max is the first case after each server start: a 7.4k-token system prompt + tool
schemas prefilled cold at 2.3k tok/s. Warm cases stayed under 3.1 s. Any turn that misses
the prefix cache pays ~2-3 s of prefill on Glimmer vs ~0.2 s on Qwen4.

## Verdict

Glimmer is about 3.5x slower to decode, 2.5-4.4x slower in aggregate (without/with the
drafter), and 9x slower to prefill on this card. In exchange: a small MMLU edge
(significant only against Qwen4 with thinking off), a tie on the coding suite, and Jarvis
46/48 vs 43/48 on every run, with Glimmer's misses being recovered or harmless extra reads
while two of Qwen4's are real wrong actions. Jarvis turns take ~3x longer (657 vs 197 ms
median). Meta's own table puts its larger wins on agentic
coding (DeepSWE 74.1 vs 63.0, Terminal-Bench 34.9 vs 21.2 at xhigh), which these tests do not
cover. Production is unchanged (Qwen4 on Basalt).

## Not measured

Multi-step agentic tool use beyond Jarvis, Jarvis latency through the real service (STT,
TTS, KV warmup), vision, Glimmer at medium/xhigh
on MMLU, long-context quality past the needle, the 4-bit hybrid KV cache, and NVFP4 on
SGLang/vLLM (could prefill and decode faster on Blackwell once the PRs land). One run each
for MMLU and coding.
