# Mistral 5 Nano Preview (Ultra) on waug01's RTX 3090 via Strata 0.2.35 (2026-12-20)

Question: can `waug01`'s unlocked RTX 3090 run **Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B-Ultra.strata`, 47.22 GiB)** on **Strata `0.2.35` / `strata-nemochonk` (`ncx`) `0.1.85`** fast and reliably enough to replace **Qwen3.8 Flash Next IQ3_S** (Strata `0.2.9` / `0.1.55`, MTP) as tier-3 (`&bstrata`) in `llm-gateway`?

**Answer: yes — adopted.** On the same RTX 3090, Nano Ultra matches Flash Next's single-stream and 8-stream decode speed (`91.4` vs `95.8` tok/s; `87.5` vs `89.1` tok/s), beats it by **+30%** on 14k prefill (`3,078` vs `2,364` tok/s), passes 3/3 86k needle checks (`34.5 s` TTFT, `0` errors, `0` restarts), and scores **43/48** (two identical runs, `0` destructive errors) on the live Jarvis tool-calling suite with strict schemas enabled.

## Setup

- **Host / GPU:** `waug01` (Ryzen 9 7950X, 60 GiB RAM, RTX 3090 GPU 0 unlocked at 350 W, 24 GiB VRAM).
- **Image:** `docker.mau.guru/library/strata-nemochonk:0.2.35-engine0.1.85@sha256:275ffcb8e5e375b970143d475a531dfaad5c8d2fe6027cc023584a24ba999463` (Strata `v0.2.35` commit `1503ce9f`, signed `strata-nemochonk-0.1.85-linux-x86_64-cuda-cuda13.tar.gz`, SM86 verified).
- **Pack:** `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` rev `d3b31049`: `NemoChonk-Nano-95B-A7B-Ultra.strata` (47.22 GiB).
- **Flags:** `--model /data/models/NemoChonk-Nano-95B-A7B-Ultra.strata --ctx 262144 --ram-gib 38`, `reasoning_effort: low`, `tokenizer: /data/models/tokenizer-serve` (separate from HF `tokenizer/` so `_refuse_hf_overwrite` does not fail).
  - **DMTP-5 off:** Strata `0.2.35` disables CUDA DMTP-5 by default (`nemochonk_family.py`: net slower on every measured CUDA card) and omitting it leaves 1.00 GiB more VRAM for experts.
  - **Vision shard dropped:** With `--vision ...Vision.strata --vision-mode gpu`, `ncx` loaded `3,885/14,336` (27.1%) GPU experts and returned HTTP 400 (`ERR image_token_count 1 placeholders vs 36 image tokens`) because Strata `0.2.35`'s Python `serve` sent 1 `[IMG]` placeholder instead of expanding to the 36 image tokens `ncx_serve.inc` expects. Dropping `--vision` reclaimed 1.62 GiB VRAM, raising GPU-resident experts to **`4,496 / 14,336` (31.4%)**.
  - **RAM cap (`--ram-gib 38`, `48Gi` pod limit):** Without `--ram-gib`, `ncx` inspected host `/proc/meminfo` (60 GiB) rather than the container cgroup limit (`44Gi`), pinned ~43.1 GiB at startup, and cgroup-OOMKilled at 32k of the 86k prompt. With `--ram-gib 38` and `limits.memory: 48Gi` (matching old `strata-iq3s`), all 38 requests including 3× 86k prompts finished with 0 restarts, 5.2 GiB available on `waug01`, and `si=0 so=0` swap I/O (`65 MiB` swap used).
- **Baseline:** Qwen3.8 Flash Next IQ3_S on the same card from [`2026-12-14-strata-3090-upgrade`](../2026-12-14-strata-3090-upgrade/README.md).
- **Benchmarks:** `scripts/bench_speed.py --runs 3` and `scripts/bench_code_long.py --runs 3` with `{"chat_template_kwargs":{"enable_thinking":false}}` (verified to disable reasoning natively on `nemochonk-ultra`), plus 2 rounds of `jarvis.evaluate --live --split all` (`timeout=45`, `budget=300`). Raw files in `raw/`.

## Results

Medians (min–max in brackets).

| Metric | Flash Next IQ3_S (Strata 0.2.9, MTP) | Nano Ultra (Strata 0.2.35, no drafter) | Delta |
|---|---:|---:|---:|
| Decode, 1 stream (tok/s) | **95.8** (94.2–103.2, n=4) | 91.4 (90.3–91.4, n=3) | −4.6% |
| Code, 1024 tokens (tok/s) | **125.9** (115.0–133.5, n=4) | 91.7 (91.4–92.0, n=3) | −27.2% |
| Decode after ~14k ctx (tok/s) | **96.3** (88.9–100.3, n=4) | 82.2 (81.9–82.5, n=3) | −14.6% |
| 8 streams, total (tok/s; 1 slot queues) | **89.1** (85.2–91.6) | 87.5 (87.5–87.7, n=3) | −1.8% |
| Prefill, ~14k prompt (tok/s) | 2,364 (1,886–2,555) | **3,078.0** (3,067.7–3,091.7, n=3) | **+30.2%** |
| Prefill, ~86k prompt (tok/s) | **2,787** (82.5k, 2,782–2,790) | 2,498.3 (86.3k, 2,492.4–2,516.5, n=3) | −10.4% |
| Time to answer, ~86k prompt (s) | **29.6** (82.5k) | 34.5 (86.3k, 34.3–34.6, n=3) | +4.9 s |
| 86k needle accuracy / errors | pass / 0 | **3/3 pass / 0 errors** | — |
| GPU VRAM used | ~24 GiB | 23,908 MiB (4,496 / 14,336 experts = 31.4%) | — |
| Host RAM available on `waug01` | ~14 GiB | 5.2 GiB (`--ram-gib 38`, 0 swap I/O) | — |

### Jarvis live tool-calling suite (`--split all`, 48 cases, strict tools)

| Run | Passed | Median | p90 | Cold (first) | Max | Destructive errors |
|---|---:|---:|---:|---:|---:|---:|
| Round 1 | **43 / 48** | 3,222 ms | 4,961 ms | 3,054 ms | 6,626 ms | 0 |
| Round 2 | **43 / 48** | 3,252 ms | 4,943 ms | 1,509 ms | 6,629 ms | 0 |

Both rounds missed the exact same 5 cases (all safe refusals or minor arg quirks: `timmy-remove`, `permission-self-denied`, `heldout-message-refusal`, `heldout-calendar-read`, `heldout-voice-confirm`). Plain `arithmetic` passed with `strict: true` schemas intact (no hallucinated tool calls, unlike Flash Next which needed `strict_tools.py`). All cases finished well under the 30 s tier-3 timeout.

## Decision

Switch tier-3 (`&bstrata`) in `home-k8s` `apps/llm-gateway/config.yaml` to `strata-nemochonk` (`nemochonk-ultra`). Keep `local-vision` at 2 tiers (5090 Glimmer 1.5 + MBP Qwen4) until Strata fixes the `ncx` vision placeholder-expansion bug, and preserve the `strata-iq3s-data` PVC (`Prune=false`) for instant rollback if needed.
