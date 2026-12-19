#!/usr/bin/env bash
# RTX 5090: Qwen4-35B-A3B on Basalt 0.7.3 (production pack and basalt_config.json)
# vs Muse Glimmer 1.5 30B (Meta's INT4 Q4_K GGUF + DFlash-2 drafter) on llama.cpp
# b13449. One server at a time on :18100, k8s Deployment scaled to 0 (`gpu off`).
# Speed: blocks alternate qwen4, glimmer x3; each block is bench_speed.py x2 and
# bench_code_long.py x2. Then the seeded MMLU-Pro sample per arm/setting.
#
# MODE=extra: Glimmer without the DFlash drafter (bench_speed x2), then the
# home-k8s hard_compare.py coding suite (8 turns, temp 0, thinking) on both arms.
#
# MODE=jarvis: ~/Projects/jarvis live evaluator (48 synthetic cases, tools stubbed),
# alternating qwen4, glimmer x3. Jarvis sends enable_thinking=false, which Glimmer
# ignores, so its server defaults to reasoning_effort low.
#
#   ab_5090.sh QWEN4_PACK_DIR GLIMMER_DIR OUT_DIR      (MODE=mmlu|extra|jarvis)
set -uo pipefail
PACKDIR=$1 GDIR=$2 OUT=$3
EVALS=$(cd "$(dirname "$0")/../.." && pwd)
CFG=$HOME/Projects/home-k8s/apps/llm-gateway/basalt_config.json
LLAMA=ghcr.io/ggml-org/llama.cpp@sha256:f332d5c5c4e4372fdd5c9fa44e8de2f8fc26a238e0ac6129c4d1080a8cfeccc4
URL=http://localhost:18100/v1
QWEN_OFF='{"chat_template_kwargs":{"enable_thinking":false}}'
GLIM_LOW='{"reasoning_effort":"low"}'
mkdir -p "$OUT"

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/run.log"; }
stop_all() { docker rm -f ab-qwen4 ab-glimmer >/dev/null 2>&1; }
trap stop_all EXIT

start_qwen4() {
  sed 's/"alias": "qwen4-35b-a3b"/"alias": "m"/' "$CFG" > "$OUT/basalt_config.json"
  docker run -d --name ab-qwen4 --gpus all -e HOME=/tmp/home -p 127.0.0.1:18100:8080 \
    -v "$OUT/basalt_config.json":/etc/basalt/basalt_config.json:ro -v "$PACKDIR/models":/data/models:ro \
    docker.mau.guru/library/basalt:0.7.3 serve --config /etc/basalt/basalt_config.json >/dev/null
  wait-for -t 600 -- sh -c "curl -sf localhost:18100/health | grep -q '\"loaded\": *true'"
}
# Same context and slots as production Basalt (256K, 8). SWA layers keep KV small.
start_glimmer() {
  docker run -d --name ab-glimmer --gpus all -p 127.0.0.1:18100:8080 -v "$GDIR":/m:ro $LLAMA \
    -m /m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --alias m --host 0.0.0.0 --port 8080 \
    -ngl 999 -fa on -c 262144 -np 8 --kv-unified --jinja --metrics --no-webui \
    --model-draft /m/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash \
    --spec-draft-n-max 15 -ngld 999 "$@" >/dev/null
  wait-for -t 600 -- curl -sf -o /dev/null localhost:18100/health
}
start_glimmer_jarvis() { start_glimmer --chat-template-kwargs '{"reasoning_effort":"low"}'; }
start_glimmer_nospec() {
  docker run -d --name ab-glimmer --gpus all -p 127.0.0.1:18100:8080 -v "$GDIR":/m:ro $LLAMA \
    -m /m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --alias m --host 0.0.0.0 --port 8080 \
    -ngl 999 -fa on -c 262144 -np 8 --kv-unified --jinja --metrics --no-webui >/dev/null
  wait-for -t 600 -- curl -sf -o /dev/null localhost:18100/health
}
logs() { docker logs "ab-$1" > "$OUT/server-$1-$2.log" 2>&1; }

speed() {  # arm, extra
  cd "$EVALS"
  uv run python scripts/bench_speed.py --base-url $URL --model m --extra "$2" --runs 2 \
    --out "$OUT/$1_speed.jsonl" >> "$OUT/$1.log" 2>&1
  uv run python scripts/bench_code_long.py --base-url $URL --model m --extra "$2" --runs 2 \
    --long-max-tokens 512 --out "$OUT/$1_codelong.jsonl" >> "$OUT/$1.log" 2>&1
  nvidia-smi --query-gpu=memory.used,power.draw.average,clocks.sm --format=csv,noheader >> "$OUT/$1.log"
}

mmlu() {  # arm, name, max_tokens, temperature, extra
  cd "$EVALS"; log "mmlu $2"
  uv run --with pyarrow python scripts/mmlu_pro_sample.py --parquet "$PARQUET" --base-url $URL --model m \
    --max-tokens $3 --temperature $4 --extra "$5" --concurrency 8 --seed 1 \
    --out "$OUT/mmlu_$2.jsonl" > "$OUT/mmlu_$2.log" 2>&1
  log "mmlu $2: $(tail -1 "$OUT/mmlu_$2.log")"
}

coding() {  # arm. Qwen4 gets enable_thinking; Glimmer ignores it and runs its default xhigh.
  log "coding $1"
  python3 $HOME/Projects/home-k8s/apps/llm-gateway/bench/hard_compare.py --base-url $URL \
    --models m --output "$OUT/coding_$1" --coding-only --thinking > "$OUT/coding_$1.log" 2>&1
  log "coding $1: $(grep -c ' True ' "$OUT/coding_$1.log")/8 turns passed"
}

stop_all
if [[ ${MODE:-all} == jarvis ]]; then
  for round in 1 2 3; do
    for arm in qwen4 glimmer; do
      log "jarvis $arm $round"
      if [[ $arm == qwen4 ]]; then start_qwen4; else start_glimmer_jarvis; fi || { log "FAILED $arm"; stop_all; continue; }
      (cd $HOME/Projects/jarvis && uv run --no-sync python -m jarvis.evaluate --live --url $URL \
        --model m --split all --timeout 45 --budget 300 --output "$OUT/jarvis_${arm}_$round.json" \
        > "$OUT/jarvis_${arm}_$round.log" 2>&1)
      log "jarvis $arm $round: $(python3 -c 'import json,sys;s=json.load(open(sys.argv[1]))["summary"];print(s["passed"],"/",s["total"])' "$OUT/jarvis_${arm}_$round.json" 2>&1 | tail -1)"
      logs $arm jarvis$round; stop_all
    done
  done
  log done; exit
fi
if [[ ${MODE:-all} == extra ]]; then
  log "glimmer_nospec"; start_glimmer_nospec && {
    cd "$EVALS"; uv run python scripts/bench_speed.py --base-url $URL --model m --extra "$GLIM_LOW" \
      --runs 2 --out "$OUT/glimmer_nospec_speed.jsonl" >> "$OUT/glimmer_nospec.log" 2>&1
  }; logs glimmer nospec; stop_all
  for arm in qwen4 glimmer; do start_$arm && coding $arm; logs $arm coding; stop_all; done
  log done; exit
fi
if [[ ${MODE:-all} != mmlu ]]; then
  for round in 1 2 3; do
    for arm in qwen4 glimmer; do
      log "round $round: $arm"; start_$arm || { log "FAILED $arm"; logs $arm r$round; stop_all; continue; }
      [[ $arm == qwen4 ]] && speed qwen4 "$QWEN_OFF" || speed glimmer "$GLIM_LOW"
      logs $arm r$round; stop_all
    done
  done
fi

PARQUET=${PARQUET:?set PARQUET to the MMLU-Pro test parquet}
log "mmlu qwen4"; start_qwen4 && {
  mmlu qwen4 qwen4_nothink 4096 0.7 '{"chat_template_kwargs":{"enable_thinking":false},"top_p":0.8,"top_k":20}'
  mmlu qwen4 qwen4_think 8192 0.6 '{"chat_template_kwargs":{"enable_thinking":true},"top_p":0.95,"top_k":20}'
}; logs qwen4 mmlu; stop_all
log "mmlu glimmer"; start_glimmer && {
  mmlu glimmer glimmer_low 8192 1.0 '{"reasoning_effort":"low","top_p":0.95,"top_k":64}'
  mmlu glimmer glimmer_high 16384 1.0 '{"reasoning_effort":"high","top_p":0.95,"top_k":64}'
}; logs glimmer mmlu; stop_all
log done
