#!/usr/bin/env bash
# RTX 5090: Production Qwen4-35B-A3B (k8s Basalt 0.7.3, NVFP4 + DFlash2)
# vs Mistral 5 Nano Preview (Basalt 0.9.0, MXFP4 experts + MXFP8 dense + MTP).
# One server at a time on :18100 (Qwen4 via k8s port-forward; Nano via Docker).
#
# Modes (MODE=...):
#   speed   - 3 alternating rounds x (bench_speed x2 + bench_code_long x2)
#   quality - Nano vision_check, MMLU-Pro (low & high), coding suite, + limiter checks
#   jarvis  - 3 alternating rounds of ~/Projects/jarvis live evaluator (48 cases)
#   all     - speed, then quality, then jarvis
#
#   ab_5090_nano.sh NANO_DIR OUT_DIR
set -uo pipefail
NDIR=${1:?usage: ab_5090_nano.sh NANO_DIR OUT_DIR}
OUT=${2:?usage: ab_5090_nano.sh NANO_DIR OUT_DIR}
EVALS=$(cd "$(dirname "$0")/../.." && pwd)
PARQUET=${PARQUET:-$HOME/models/data/mmlu_pro_test.parquet}
URL=http://localhost:18100/v1
QWEN_OFF='{"chat_template_kwargs":{"enable_thinking":false}}'
NANO_LOW='{"reasoning_effort":"low"}'
PF_PID=""
mkdir -p "$OUT"

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/run.log"; }

stop_pf() {
  if [[ -n ${PF_PID:-} ]]; then
    kill "$PF_PID" >/dev/null 2>&1 || true
    wait "$PF_PID" >/dev/null 2>&1 || true
    PF_PID=""
  fi
}

stop_nano() {
  docker rm -f ab-nano >/dev/null 2>&1 || true
}

cleanup() {
  stop_pf
  stop_nano
}
trap cleanup EXIT

swap_counts() {
  awk '/^pswpin|^pswpout/ {printf "%s=%s ", $1, $2} END {print ""}' /proc/vmstat
}

start_qwen4() {
  stop_pf
  stop_nano
  gpu on >/dev/null 2>&1 || true
  kubectl -n llm-gateway rollout status deploy/basalt-qwen4-35b --timeout=300s >/dev/null 2>&1 || return 1
  kubectl -n llm-gateway port-forward svc/basalt-qwen4-35b 18100:8080 >/tmp/pf-qwen4.log 2>&1 &
  PF_PID=$!
  wait-for -t 60 -- sh -c 'curl -sf localhost:18100/health | grep -q "\"loaded\": *true"'
}

stop_qwen4() {
  stop_pf
  gpu off 3h >/dev/null 2>&1 || true
}

start_nano() {
  stop_pf
  stop_nano
  gpu off 3h >/dev/null 2>&1 || true
  docker run -d --name ab-nano --gpus all \
    --memory 53g --ulimit memlock=-1 --cap-add IPC_LOCK \
    -e HOME=/tmp/home -p 127.0.0.1:18100:8080 \
    -v "$NDIR":/models:ro \
    basalt:0.9.0-local serve /models/Mistral-5-Nano-Preview-MXFP4.basalt \
    --alias m --host 0.0.0.0 --port 8080 --kv int8 \
    --max-context 262144 --max-running 8 --vram-reserve-mib 512 \
    --expert-cache 5200 --vision dynamic "$@" >/dev/null
  wait-for -t 300 -- sh -c 'curl -sf localhost:18100/health | grep -q "\"loaded\": *true"'
}

save_nano_logs() {
  docker logs ab-nano > "$OUT/server-nano-$1.log" 2>&1 || true
  docker exec ab-nano sh -c 'cat /tmp/home/.cache/basalt/*/engine.log 2>/dev/null' > "$OUT/engine-nano-$1.log" 2>&1 || true
}

run_speed() { # arm, model, extra
  local arm=$1 model=$2 extra=$3
  cd "$EVALS"
  echo "--- $(date +%H:%M:%S) $arm pre-swap: $(swap_counts)" >> "$OUT/$arm.log"
  uv run python scripts/bench_speed.py --base-url "$URL" --model "$model" --extra "$extra" --runs 2 \
    --out "$OUT/${arm}_speed.jsonl" >> "$OUT/$arm.log" 2>&1
  uv run python scripts/bench_code_long.py --base-url "$URL" --model "$model" --extra "$extra" --runs 2 \
    --long-max-tokens 512 --out "$OUT/${arm}_codelong.jsonl" >> "$OUT/$arm.log" 2>&1
  nvidia-smi --query-gpu=memory.used,memory.free,power.draw.average,clocks.sm --format=csv,noheader >> "$OUT/$arm.log"
  free -m | awk 'NR==2{printf "ram_used=%sMiB ram_avail=%sMiB ", $3, $7} NR==3{printf "swap_used=%sMiB\n", $3}' >> "$OUT/$arm.log"
  echo "--- $(date +%H:%M:%S) $arm post-swap: $(swap_counts)" >> "$OUT/$arm.log"
}

run_mmlu() { # name, max_tokens, extra
  cd "$EVALS"
  log "mmlu $1"
  uv run --with pyarrow python scripts/mmlu_pro_sample.py --parquet "$PARQUET" \
    --base-url "$URL" --model m --max-tokens "$2" --temperature 1.0 \
    --extra "$3" --concurrency 8 --seed 1 \
    --out "$OUT/mmlu_$1.jsonl" > "$OUT/mmlu_$1.log" 2>&1
  log "mmlu $1: $(tail -2 "$OUT/mmlu_$1.log" | tr '\n' ' ')"
}

MODE=${MODE:-speed}

if [[ $MODE == speed || $MODE == all ]]; then
  for round in 1 2 3; do
    for arm in qwen4 nano; do
      log "speed round $round: $arm"
      if [[ $arm == qwen4 ]]; then
        start_qwen4 || { log "FAILED qwen4 r$round"; continue; }
        run_speed qwen4 qwen4-35b-a3b "$QWEN_OFF"
        stop_qwen4
      else
        start_nano || { log "FAILED nano r$round"; save_nano_logs "r$round"; stop_nano; continue; }
        run_speed nano m "$NANO_LOW"
        save_nano_logs "r$round"
        stop_nano
      fi
    done
  done
  log "speed done"
fi

if [[ $MODE == quality || $MODE == all ]]; then
  log "quality: starting nano"
  start_nano || { log "FAILED nano quality"; save_nano_logs quality; exit 1; }

  log "vision_check nano"
  (cd "$EVALS" && uv run --with pillow python scripts/vision_check.py \
    --base-url "$URL" --model m --out "$OUT/vision_nano.json" > "$OUT/vision_nano.log" 2>&1)
  log "vision_check: $(tail -2 "$OUT/vision_nano.log" | tr '\n' ' ')"

  run_mmlu nano_low 8192 '{"reasoning_effort":"low","top_p":1.0,"min_p":0.005}'
  run_mmlu nano_high 16384 '{"reasoning_effort":"high","top_p":1.0,"min_p":0.005}'

  log "coding nano"
  python3 "$HOME/Projects/home-k8s/apps/llm-gateway/bench/hard_compare.py" \
    --base-url "$URL" --models m --output "$OUT/coding_nano" --coding-only --thinking \
    > "$OUT/coding_nano.log" 2>&1
  log "coding nano: $(grep -c ' True ' "$OUT/coding_nano.log")/8 turns passed"

  save_nano_logs quality
  stop_nano

  log "limiter 1: nano no-drafter (--spec 0)"
  start_nano --spec 0 && {
    cd "$EVALS"
    uv run python scripts/bench_speed.py --base-url "$URL" --model m --extra "$NANO_LOW" --runs 2 \
      --out "$OUT/nano_nospec_speed.jsonl" > "$OUT/nano_nospec.log" 2>&1
    save_nano_logs nospec
  }
  stop_nano

  log "limiter 2: nano 32K ctx / 2 slots / expert-cache 6200 (more GPU-resident experts)"
  stop_pf; stop_nano
  docker run -d --name ab-nano --gpus all \
    --memory 53g --ulimit memlock=-1 --cap-add IPC_LOCK \
    -e HOME=/tmp/home -p 127.0.0.1:18100:8080 \
    -v "$NDIR":/models:ro \
    basalt:0.9.0-local serve /models/Mistral-5-Nano-Preview-MXFP4.basalt \
    --alias m --host 0.0.0.0 --port 8080 --kv int8 \
    --max-context 32768 --max-running 2 --vram-reserve-mib 512 \
    --expert-cache 6200 >/dev/null
  wait-for -t 300 -- sh -c 'curl -sf localhost:18100/health | grep -q "\"loaded\": *true"' && {
    cd "$EVALS"
    uv run python scripts/bench_speed.py --base-url "$URL" --model m --extra "$NANO_LOW" --runs 2 \
      --out "$OUT/nano_compact_speed.jsonl" > "$OUT/nano_compact.log" 2>&1
    save_nano_logs compact
  }
  stop_nano
  log "quality done"
fi

if [[ $MODE == jarvis || $MODE == all ]]; then
  for round in 1 2 3; do
    for arm in qwen4 nano; do
      log "jarvis $arm $round"
      if [[ $arm == qwen4 ]]; then
        start_qwen4 || { log "FAILED jarvis qwen4 $round"; continue; }
        (cd "$HOME/Projects/jarvis" && uv run --no-sync python -m jarvis.evaluate --live \
          --url "$URL" --model qwen4-35b-a3b --split all --timeout 45 --budget 300 \
          --output "$OUT/jarvis_qwen4_$round.json" > "$OUT/jarvis_qwen4_$round.log" 2>&1)
        log "jarvis qwen4 $round: $(python3 -c 'import json,sys;s=json.load(open(sys.argv[1]))["summary"];print(s["passed"],"/",s["total"])' "$OUT/jarvis_qwen4_$round.json" 2>&1 | tail -1)"
        stop_qwen4
      else
        start_nano || { log "FAILED jarvis nano $round"; save_nano_logs "jarvis$round"; stop_nano; continue; }
        (cd "$HOME/Projects/jarvis" && uv run --no-sync python -m jarvis.evaluate --live \
          --url "$URL" --model m --split all --timeout 45 --budget 300 \
          --output "$OUT/jarvis_nano_$round.json" > "$OUT/jarvis_nano_$round.log" 2>&1)
        log "jarvis nano $round: $(python3 -c 'import json,sys;s=json.load(open(sys.argv[1]))["summary"];print(s["passed"],"/",s["total"])' "$OUT/jarvis_nano_$round.json" 2>&1 | tail -1)"
        save_nano_logs "jarvis$round"
        stop_nano
      fi
    done
  done
  log "jarvis done"
fi

log "ALL COMPLETE"
