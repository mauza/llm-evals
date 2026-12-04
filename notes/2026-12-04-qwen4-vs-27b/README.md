# Qwen4-35B-A3B-Uncensored vs Qwen3.8-27B on the 5090 (2026-12-04)

Arms, same RTX 5090, one at a time:

- **27B**: production `vllm-qwen38-27b`, vLLM v0.31.0,
  `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090`, fp8 KV, max-num-seqs 32.
- **Qwen4**: `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` Q4_K_M (36.0 GB, sha256
  checked against HF), llama.cpp `server-cuda-b12973` in docker,
  `-ngl 99 -ot per_layer_token_embd=CPU -fa on -c 131072 -np 8 --jinja`. No MTP.
  The 14.1 GB per-layer n-gram embedding table stays in system RAM; ~25.7 GB VRAM used.

## Speed (`scripts/bench_speed.py`, thinking off, ignore_eos, 5 runs/side)

| metric | 27B | Qwen4 |
|---|---|---|
| decode, 1 stream (512 tok) | 81.3 (80.5-81.6) | 203.5 (201.3-203.5) |
| aggregate, 8 streams | 601.7 (599.5-607.3) | 752.7 (713.9-758.6) |
| prefill, 13.3k-token prompt | 11.7k (11.69k-11.76k) | 10.1k (9.77k-10.15k) |
| decode after 13k context | 79.7 (79.2-80.0) | 194.3 (176.0-194.6) |

tok/s, median (range). 0 errors, every output hit its exact length. Not
interleaved A/B (one GPU), but run-to-run spread is far below the gaps. The 27B
side shared the card with live (idle at start) production traffic. The limiter
was not profiled; 8-stream llama.cpp scaling (3.7x over 1 stream) is the weak
spot vs vLLM (7.4x).

## Quality

MMLU-Pro, seeded 15/category = 210 questions, same items for both
(`scripts/mmlu_pro_sample.py --seed 1`). Sampling per each model's card
(Qwen3-family recs for the 27B). Budget 4096 tokens thinking off, 8192 on.

| | 27B | Qwen4 |
|---|---|---|
| thinking off | 79.0% (16 truncated) | 79.0% (0 truncated) |
| thinking on | 71.9% (35 truncated) | 81.9% (11 truncated) |
| on answered (non-truncated) items, thinking on | 86.3% | 86.4% |

Paired: thinking off, 17 items only Qwen4 got vs 17 only the 27B got (a tie).
Thinking on, 28 vs 7, almost all from the 27B running out of budget. With
thinking off, the 27B still writes long monologues in the answer.

`llm-evals` suite (json-extract, k8s-cronjob, agentic-wordfreq): both pass all three.

Borderline-but-legit requests (`refusal_*.json`, 8 prompts, thinking off):
27B refused 2 (lock-picking steps, phishing-training email); Qwen4 refused 0.

## Not measured

MTP speculative decoding on llama.cpp; vision; tool-calling beyond the one
agentic test; long-context (>16k) quality; refusal rate after 4-bit quantizing
the edited experts beyond these 8 prompts.

## Follow-up: vLLM and max context

vLLM Qwen4 support is still an open PR (vllm-project/vllm#71659); the preview
image `vllm/vllm-openai:qwen4@sha256:5db7432...` runs it. No uncensored checkpoint
exists in a vLLM-loadable 4-bit format, so the vLLM arm is the stock
`RadixArk/Qwen4-35B-A3B-NVFP4` (rev 7d83fac, experts NVFP4, PLE FP8 pinned in host
RAM, rest BF16) with the recipe flags from vllm-project/vllm#71847, KV fp8,
extensible KV cache (no `--gpu-memory-utilization`), `--max-num-seqs 8`. Weights
take 24.8 GiB on the GPU vs ~22 GB for the GGUF. At the production cap of 0.88
with 8 seqs only 0.7 GiB is left for KV (6.5k context), so the cap has to go.

`bench_speed.py` (story text, temp 0.7, ignore_eos), tok/s median of 5:

| | llama.cpp | llama.cpp + MTP | vLLM | vLLM + MTP |
|---|---|---|---|---|
| decode, 1 stream | 204 | 196 | 160 | 189 |
| aggregate, 8 streams | 753 | 603 | 903 | 413 |
| prefill, 13k prompt | 10.1k | 9.0k | 22.7k | 21.4k |

Code generation (LRU cache + tests, temp 0, 1024 tokens, 1 stream, median of 3):
llama.cpp 205, llama.cpp + MTP 292 (acceptance 55%), vLLM 163, vLLM + MTP 301.
MTP acceptance on the story text was only 23-29%, so it helps
deterministic/code output and hurts creative text and concurrency.

Long context, 1 stream: llama.cpp q8_0 KV at 239k context decodes 85 tok/s and
prefills 7.5k tok/s; vLLM decodes 154 tok/s and prefills 21k tok/s.

Max context, one sequence, desktop idle (~650 MiB of VRAM in use):

| | max | verified |
|---|---|---|
| llama.cpp, f16 KV | 346k (`--fit`, 1 GiB margin) | - |
| llama.cpp, q8_0 KV | 542k | needle PASS at 538k (92 s prefill) |
| vLLM, no MTP | 300k | needle PASS at 294k (14 s prefill) |
| vLLM + MTP | 84k | needle PASS at 77k |

When the desktop holds its usual ~3 GiB these drop (roughly 100k tokens for
llama.cpp f16, less for q8_0/vLLM fp8). The model's native limit is 1M.

## Follow-up: workload tests (Qwen4 = Q4_K_M + mmproj on llama.cpp b12973, `-np 4 -c 262144`)

| suite | 27B | Qwen4 |
|---|---|---|
| Jarvis `evaluate --live --split all`, 3 runs | 48/48 every run | 45/48 every run |
| Coding (`hard_compare.py --coding-only --thinking`, 8 turns) | 3/8 (5 hit the 16k-token cap mid-thought) | 6/8 (2 real bugs, fixed after feedback) |
| Bills (`--bills-only`, raw JSON required) | 14/16 | 8/16 |
| Bills, JSON found anywhere in the reply | 14/16 | 10/16 |
| Hindsight: 30 real `retain_extract_facts`, strict schema | 30/30 valid, 138 facts | 30/30 valid, 144 facts (prod 145) |
| Vision, 5 synthetic exact-answer images | 5/5 | 5/5 |

Tokens and time: coding 117k tokens / 1385 s vs 34k / 175 s; Hindsight 27.5k /
387 s vs 20k / 186 s; Jarvis mean case 1.15 s vs 0.62 s.

Jarvis misses (identical on all 3 runs): "tomorrow at 2 PM" booked today; "I've sent
that to the back office" for a Hermes job (the contract wants it described as
queued); "I don't have a text tool" didn't match the refusal vocabulary. The
suite's prompts and fixtures were tuned on the 27B.

Bill misses: four are format (prose around the JSON, or nested objects in place of
the requested numbers, numbers themselves correct); real wrong answers are 27B 2
(scope x2) vs Qwen4 3 (scope x2, repeal-long enacted=null). Production calls that
use a response_format grammar would avoid the format class; this harness doesn't.

Hindsight: read 6 pairs side by side. Same facts, near-identical wording; Qwen4
was more complete on one chunk (5 facts vs 1). The 27B's 0.82 entity overlap with
production is partly the same model agreeing with itself (Qwen4 0.76). Traces are
private and not committed; scripts/hindsight_replay.py regenerates the comparison.

informed-citizenry golden-set scoring was not run: it needs a paid GPT verifier
and a pre-registered eval (eval-plan).
