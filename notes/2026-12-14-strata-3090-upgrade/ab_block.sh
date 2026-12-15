#!/usr/bin/env bash
# One A/B block against the live Strata Deployment on waug01's 3090 (home-k8s
# apps/llm-gateway/strata-iq3s-3090.yaml). The sides are swapped through git
# (ArgoCD selfHeal), so this script only benches whatever is running now:
# bench_speed.py and bench_code_long.py twice each, thinking off, plus the
# running image and GPU state.
#
#   ab_block.sh SIDE OUT_DIR      (SIDE: old | new)
set -euo pipefail
SIDE=$1 OUT=$2
EVALS=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
M=qwen3.8-flash-next-iq3_s
{ date -u +%FT%TZ; k -n llm-gateway get pod -l app=strata-iq3s -o jsonpath='{.items[0].status.containerStatuses[0].imageID}{"\n"}'; } >> "$OUT/$SIDE.log"
cd "$EVALS"
kpf -n llm-gateway svc/strata-iq3s 8080 -- bash -c "
  uv run python scripts/bench_speed.py --base-url \$URL/v1 --model $M --extra '$EXTRA' --runs 2 --out '$OUT/${SIDE}_speed.jsonl' >> '$OUT/$SIDE.log' 2>&1
  uv run python scripts/bench_code_long.py --base-url \$URL/v1 --model $M --extra '$EXTRA' --runs 2 --out '$OUT/${SIDE}_codelong.jsonl' >> '$OUT/$SIDE.log' 2>&1"
ssh waug01 nvidia-smi -i 0 --query-gpu=memory.used,power.draw,clocks.sm,temperature.gpu --format=csv,noheader >> "$OUT/$SIDE.log"
ssh waug01 free -m | sed -n 2p >> "$OUT/$SIDE.log"
