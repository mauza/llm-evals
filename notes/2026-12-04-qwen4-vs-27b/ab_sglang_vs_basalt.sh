#!/usr/bin/env bash
# A/B on the RTX 5090: old production (SGLang + dealignai uncensored NVFP4,
# flags from home-k8s bf55fdf^) vs new production (Basalt 0.7.3 + stock NVFP4
# pack, apps/llm-gateway/basalt_config.json). One server at a time, blocks
# alternate A B A B A B; each block runs bench_speed.py and bench_code_long.py
# twice. Run with the k8s Deployment scaled to 0 (`gpu off`).
#
#   ab_sglang_vs_basalt.sh DEALIGN_DIR BASALT_PACK_DIR OUT_DIR
set -euo pipefail
DEALIGN=$1 PACKDIR=$2 OUT=$3
EVALS=$(cd "$(dirname "$0")/../.." && pwd)
CFG=$HOME/Projects/home-k8s/apps/llm-gateway/basalt_config.json
mkdir -p "$OUT/sglang-cache"

start_a() {
  docker run -d --name ab-sglang --gpus all --shm-size 2g -p 127.0.0.1:18100:8000 \
    -e HOME=/cache/home -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$DEALIGN":/model:ro -v "$OUT/sglang-cache":/cache \
    lmsysorg/sglang:qwen4 python3 -m sglang.launch_server --model-path /model \
    --served-model-name m --host 0.0.0.0 --port 8000 --trust-remote-code \
    --context-length 131072 --max-total-tokens 140000 --mem-fraction-static 0.92 \
    --chunked-prefill-size 2048 --max-running-requests 3 --max-mamba-cache-size 15 \
    --kv-cache-dtype fp8_e4m3 --disable-prefill-cuda-graph --ple-offload-embedding \
    --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
    --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
    --reasoning-parser qwen4 --tool-call-parser qwen4 >/dev/null
  wait-for -t 900 -- curl -sf -o /dev/null localhost:18100/v1/models
}

start_b() {
  sed 's/"alias": "qwen4-35b-a3b"/"alias": "m"/' "$CFG" > "$OUT/basalt_config.json"
  docker run -d --name ab-basalt --gpus all -e HOME=/tmp/home -p 127.0.0.1:18100:8080 \
    -v "$OUT/basalt_config.json":/etc/basalt/basalt_config.json:ro -v "$PACKDIR/models":/data/models:ro \
    docker.mau.guru/library/basalt:0.7.3 serve --config /etc/basalt/basalt_config.json >/dev/null
  wait-for -t 600 -- sh -c "curl -sf localhost:18100/health | grep -q '\"loaded\": *true'"
}

bench() {  # side, extra
  cd "$EVALS"
  uv run python scripts/bench_speed.py --base-url http://localhost:18100/v1 --model m \
    --extra "$2" --runs 2 --out "$OUT/$1_speed.jsonl" >> "$OUT/$1.log" 2>&1
  uv run python scripts/bench_code_long.py --base-url http://localhost:18100/v1 --model m \
    --extra "$2" --runs 2 --out "$OUT/$1_codelong.jsonl" >> "$OUT/$1.log" 2>&1
  nvidia-smi --query-gpu=memory.used,power.draw.average,clocks.sm --format=csv,noheader >> "$OUT/$1.log"
}

for round in 1 2 3; do
  echo "round $round: sglang"; start_a
  bench sglang '{"chat_template_kwargs":{"enable_thinking":false}}'
  docker rm -f ab-sglang >/dev/null
  echo "round $round: basalt"; start_b
  bench basalt '{"chat_template_kwargs":{"enable_thinking":false}}'
  docker rm -f ab-basalt >/dev/null
done
echo done
