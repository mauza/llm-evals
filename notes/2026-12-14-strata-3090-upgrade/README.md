# Strata 0.2.31 on waug01's RTX 3090: not adopted (2026-12-14)

Question: is the newest Strata faster than production (Strata 0.2.9, engine
0.1.55, MTP drafting) for Qwen3.8 Flash Next IQ3_S on waug01's 3090?

Answer: no. Strata 0.2.31 with engine 0.1.73 (the newest Flash-Next engine for
Linux CUDA, released with 0.2.25) was slower with either drafter, so
production stays on 0.2.9 / 0.1.55.

## Setup

- Same host, card, files and flags as production: waug01, RTX 3090 with
  gpu-unlock at 350 W, IQ3_S pack, INT8 KV, resident experts, 262144 context,
  one slot. Only the image changed, plus the drafter on the new side.
- New image: `docker.mau.guru/library/strata:0.2.31-engine0.1.73-iq3s-20261214`,
  digest `sha256:bc5e41a15440411cde9613e68b5c1ffa5258787b69957b7090de48e52f040360`.
  It was built from tag v0.2.31 (commit `53f58154`, the `terminal/` folder),
  and the engine signature and every file hash were verified at build time.
  To retry it, use home-k8s commit `a5f9d32`; its init container fetches the
  tuned DFlash2 pack.
- On this card, the 0.2.31 server's Auto mode picked DFlash2 with the tuned
  pack (`strata1.q4_0-selq4`, sha256 `4df2e5ab…`) at `--spec 6 --draft-conf
  0.7`, and kept 7130 experts on the GPU. MTP on the new engine kept 6864, and
  the old engine 6962.
- The sides were swapped through git, because ArgoCD has selfHeal on. The
  order was old, new (DFlash2), new (MTP), old, new (DFlash2). Each block ran
  `ab_block.sh` once: `bench_speed.py` and `bench_code_long.py` with 2 runs
  each, thinking off, against the pod's Service. There were 0 errors in every
  block, and every needle answer was correct.

## Results

Medians, with min–max in brackets and the number of runs.

| Metric | Old: 0.2.9 / 0.1.55, MTP | New, DFlash2 | New, MTP |
|---|---|---|---|
| Decode, 1 stream (tok/s) | **95.8** (94.2–103.2, n=4) | 89.4 (88.0–97.0, n=4) | 93.6 (93.1–94.1, n=2) |
| Code, 1024 tokens (tok/s) | **125.9** (115.0–133.5, n=4) | 113.2 (108.5–117.5, n=4) | 102.2 (100.7–103.7, n=2) |
| Decode after 13k tokens of context (tok/s) | **96.3** (88.9–100.3, n=4) | 93.2 (86.4–97.8, n=4) | 81.7 (77.6–85.8, n=2) |
| 8 streams, total (tok/s; one slot, so these queue) | **89.1** (85.2–91.6) | 84.9 (81.7–87.3) | 80.4 |
| Prefill, 13k prompt (tok/s) | 2364 (1886–2555) | 2658 (1951–2673) | 1981 |
| Prefill, 82.5k prompt (tok/s) | **2787** (2782–2790) | 2758 (2577–2771) | 2659 |
| Time to answer, 82.5k prompt (s) | **29.6** | 29.9 | 31.1 |

On code, every new DFlash2 run was below the median of the old runs, and the
two old rounds agreed with each other (code 127.7 and 122.5), so drift is
ruled out. The 13k-prompt prefill is the only cell where the new engine led,
and its spread overlaps the old one.

## What is not known

- The limiter was not profiled. Upstream only measured DFlash2 as a win on
  cards that hold most experts (`drafting.py` SET_DEFAULTS: the "resident"
  class at conf 0.35). This card holds about 29% of them, at conf 0.7.
- The new engine with MTP was also slower, so the drafter is not the whole
  story. These were two tuning rounds without improvement, so the work
  stopped there.
- NInfer-3090 was not tested. Its Flash-Next support is a Windows preview with
  a 32K context, and the 108–113 tok/s it claims matches what this card
  already does.
