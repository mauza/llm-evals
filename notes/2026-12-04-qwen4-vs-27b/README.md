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

## Follow-up: SGLang + DFlash2 with a second uncensored build

Checkpoint: `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` rev d5c7e9e (GPTQ-NVFP4 experts
calibrated on their uncensored BF16, PLE FP8 in host RAM, rest BF16; same quantized-layer
layout as RadixArk's; bundled `dflash2/` is byte-identical to `RadixArk/Qwen4-35B-A3B-Dflash2`;
remote code differs from RadixArk's only in training-mask and kwarg-warning lines).
License: personal/internal use, hosted third-party service needs their agreement.
Engine: `lmsysorg/sglang:qwen4@sha256:a574b8c...` (sglang 0.5.24.dev1+gcd1dc28).
Splash (Inco AI) is Apple-silicon only; Strata is an expert-offload engine for small-memory machines.
Neither applies to a 5090 that holds the whole model.

Flags that fit 32 GB: `--ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16
--linear-attn-{prefill,decode}-backend flashinfer --kv-cache-dtype fp8_e4m3 --disable-prefill-cuda-graph
--chunked-prefill-size 2048 --mem-fraction-static 0.92`, plus for DFlash2
`--speculative-algorithm DFLASH --speculative-draft-model-path /model/dflash2 --speculative-dflash-block-size 8
--speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification`. Prefill CUDA graphs OOM at
capture; 0.88 leaves no room for the linear-attention state cache; chunk 4096 OOMed on a 13k prompt.

| tok/s | SGLang DFlash2, 1 slot | DFlash2, 2 slots | SGLang no spec | (llama.cpp) | (vLLM) |
|---|---|---|---|---|---|
| code, temp 0, 1 stream | 604 | 611 | 188 | 205 | 163 |
| story, temp 0.7, 1 stream | 208 | 206 | 185 | 204 | 160 |
| aggregate, 8 streams | 200 | 348 | 1089 | 753 | 903 |
| prefill, 13k prompt | 18.4k | 18.4k | 18.6k | 10.1k | 22.7k |
| KV pool (tokens, shared) | 75k | 52k | 161k | 262k | 300k |

DFlash2 acceptance: 5-6 tokens/step on code, about 3 on thinking text, low on creative text.
DFlash caps concurrency through the linear-attention state cache (5 slots per request):
1 request by default, 2 with `--max-mamba-cache-size 10`, 4 does not fit.

Workload suite on the DFlash2 server (1 slot):

| suite | 27B | OpenUncensored Q4_K_M (llama.cpp) | dealignai NVFP4 (SGLang DFlash2) |
|---|---|---|---|
| Jarvis, 3 runs | 48, 48, 48 | 45, 45, 45 | 45, 44, 43 |
| Coding, thinking on | 3/8, 117k tok, 1385 s | 6/8, 34k tok, 175 s | 6/8, 53k tok, 126 s |
| Bills strict / JSON-anywhere | 14 / 14 | 8 / 10 | 8 / 9 |
| Hindsight (30 traces, prod 145 facts) | 30 valid, 138 facts, recall 0.82 | 30 valid, 144, 0.76 | 30 valid, 138, 0.66, median 5.6 s serialized |
| Vision | 5/5 | 5/5 | 5/5 |
| Borderline refusals | 2/8 | 0/8 | 0/8 |

dealignai Jarvis misses: on "Cancel the Planning event" with two matches it picked the
morning one itself and cancelled without asking (all 3 runs, a real error); an extra
`get_timmy_time` read before a correct removal (scoring strictness); the same
text-refusal wording miss; job-status double read / stray `describe_person` (2 of 3).
It did not repeat OpenUncensored's tomorrow-booked-today error. Coding: ledger turn 2 one
failing check (duplicate conflict should raise), turn 4 hit the 16k thinking cap.
Hindsight: one 6-fact chunk collapsed to 1 fact, one "PipePipe" typo for PipeWire; the rest
is entity labeling (drops "user", groups under one project entity).

## Deployed (home-k8s e80f1bc)

The dealignai build on SGLang + DFlash2 replaced the 27B on the 5090: `apps/llm-gateway/sglang-qwen4-5090.yaml`.
With the desktop holding 2.2 GiB it starts at `--mem-fraction-static 0.935` (a fraction of the VRAM free at
startup), 2 concurrent requests, 32K context; at 3.5 GiB held it cannot start. Prompts over 32K fall back to
Strata through LiteLLM `context_window_fallbacks` (checked with a 39.7k-token prompt on `local-coding`).

## Correction: 0.935 OOMs on long prompts (home-k8s a11c959)

With the desktop holding ~1 GiB, 0.935 gives an 84k-token KV pool but leaves ~0.4 GiB free while
serving, and a 10k-token prompt OOMed in the PLE embedding (`_add_ple_embedding`) and killed the
scheduler; one 10k prompt passed, the next crashed. Prefill needs ~0.45 GiB over idle, flat from
10k to 47k tokens. 0.92 gives a 54k pool and passed a 47k needle at 10% and 90% depth, 2x24k
concurrent and a 47k prompt beside short requests, so production now runs `--context-length 49152
--mem-fraction-static 0.92`. KV costs ~14 KB/token (fp8 target + bf16 draft), about 70k tokens per
GiB, so every GiB the desktop gives back is context; the desktop now renders on the iGPU.

## 256K context without DFlash2 (home-k8s e601230, fd0ef50)

Paged experts (`--enable-paged-experts`) would move experts to host RAM, but in this build it needs
the Marlin W4A16 MoE runner and allows only the built-in NEXTN draft, not DFlash2, and it pins all
~18 GB of experts in host RAM. Dropping DFlash2 instead freed enough VRAM with no offload: the draft
weights (1.1 GiB) and its bf16 draft KV go, and KV falls to ~9.6 KB/token (fp8; only 10 of 40
layers are full attention), about 105k tokens per GiB.

The linear-attention state cache sets concurrency. Each request holds 5 state slots (radix
`extra_buffer`), ~34 MB each, about 3.3k tokens of KV pool per slot. Auto-sizing took 46 slots and
left a 167k pool; `--max-mamba-cache-size 8` gave 285k but silently capped
`max_running_requests` at 1 (logged as "capped ... by the mamba state cache"). Production runs 15
slots: 3 requests, 263,808-token pool, `--context-length 262144`, mem 0.92.

Through the gateway: needles at 220k tokens pass at 10% and 90% depth (16 s / 13 s), 2x99k
concurrent both pass in 11 s, and a 198k prompt passes in 14 s. A short request sent during that
prefill waited for it (14 s); the following ones took 0.1 s. Local measurements without spec: decode
~188 tok/s on code and 185 on prose (DFlash2: 604 and 208), 175 tok/s at 198k context, prefill
~18k tok/s, peak 31.8 of 32.6 GB.

## Follow-up: Basalt with the stock model (2026-12-14, home-k8s bf55fdf)

Switched to stock Qwen4 for speed. Basalt 0.7.3 (Blackwell-only fork of Strata) with
`jesdga/Qwen4-35B-A3B-Basalt` `Qwen4-35B-A3B-NVFP4.basalt` (rev fde27ca, sha256 09bc931b...;
NVFP4 experts, DFlash2 + MTP drafters, vision and n-gram table in one 34.4 GB file).
Config: `--kv int8 --max-context 262144 --max-running 8`, DFlash2 (default), vram reserve 3 GiB.

`bench_speed.py` (story, thinking off), tok/s median:

| | SGLang prod (no spec) | Basalt, ple-io ram | Basalt, ple-io direct | Basalt in k8s (direct) |
|---|---|---|---|---|
| decode, 1 stream | 185 | 404 | 397 | 400 |
| aggregate, 8 streams | 1089 | 1324 | 1283 | 1300 |
| prefill, 13k prompt | 18.6k | 39.3k | 38.6k | 38.9k |
| decode after 13k ctx | 175 (at 198k) | 384 | 384 | 393 |

`ple-io direct` reads the n-gram table from NVMe: RSS 24.4 vs 34.6 GiB for ~2% speed, so
production uses it. Load takes ~12 s. VRAM 23.4 GiB in use with the desktop, 9 GiB free.

Quality: MMLU-Pro seeded sample, thinking off, 4096 tokens: 167/210 = 79.5%, 0 truncated, 67 s
(`mmlu_basalt_stock_nothink.jsonl`; uncensored GGUF was 79.0%). Vision 5/5. Tool call returns
`tool_calls`; `chat_template_kwargs.enable_thinking` true/false and `reasoning_effort`
none/minimal/medium/high all behave.

Gotcha: Basalt refuses unknown `Host` headers (DNS-rebinding check) unless an api key is set;
the Service names go in `server.allowed-host` (home-k8s ccd1403).

MacBook Pro M3 Max 64 GB, Splash: abliterated OpenUncensored Q4_K_M on 1.7.6 decoded 79.3
(8 streams 188, prefill 1.34k); stock `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` on 1.8.2 decodes 82.2
(190, 1.36k). Story text gives DFlash2 little to accept; the M3 Max is bandwidth-bound.

## A/B: old production vs new production (2026-12-14)

`ab_sglang_vs_basalt.sh`: one server at a time on the 5090 (k8s Deployment scaled to 0),
blocks alternating SGLang, Basalt x3, each block 2x `bench_speed.py` + 2x `bench_code_long.py`.
A = SGLang `lmsysorg/sglang:qwen4` + dealignai uncensored NVFP4, exact flags from home-k8s
bf55fdf^ (128K, max-running 3, no spec). B = Basalt 0.7.3 + stock pack, production
`basalt_config.json` (256K, 8 slots, DFlash2, ple-io direct). Thinking off on both
(`chat_template_kwargs`). tok/s, median of 6 (range):

| | old (SGLang) | new (Basalt) | |
|---|---|---|---|
| decode, 1 stream (story) | 183.5 (181-186) | 394.5 (388-411) | 2.1x |
| code decode, greedy, 1024 tok | 185.7 (184-188) | 822.9 (772-976) | 4.4x |
| aggregate, 8 streams | 408.7 (377-415) | 1286.9 (1259-1319) | 3.1x |
| prefill, 13k prompt | 17.4k (1.7k-18.4k) | 38.5k (36.4k-39.4k) | 2.2x |
| decode after 13k context | 179.3 (179-182) | 379.4 (182-399) | 2.1x |
| 82.5k-token prompt: prefill | 17.6k (7.8k-18.3k) | 35.0k (34.9k-35.0k) | 2.0x |
| 82.5k-token prompt: time to answer | 4.7 s (4.5-10.6) | 2.4 s (2.4-2.4) | |

0 errors either side; all 12 long-context needles answered correctly; every code run hit 1024
tokens (a production sample read back as coherent code, cut at the cap). The SGLang low ends
(1.7k, 7.8k prefill) are the first requests after its first start (kernel JIT; the compile cache
then persisted). Basalt's decode-after-context had two low runs (253, 182) in round 2, not
explained (story text at temp 0.7 varies draft acceptance; the GPU was otherwise idle). The 8-stream
gap is mostly old production's 3-request cap: uncapped SGLang measured 1089 on 2026-12-05.
Not profiled: SGLang's 183 and Basalt's no-draft 313 (its docs) both sit well under the
5090's bandwidth bound for ~3.8B active params, so the gap is engine overhead plus drafting.
Also differs: the quant (dealignai GPTQ-NVFP4 experts + BF16 rest vs Basalt NVFP4 + int8 dense).
GPU memory in use: 29.9 GB (SGLang) vs 25.4 GB (Basalt).
