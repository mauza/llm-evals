#!/bin/zsh
# MacBook Pro M3 Max 64 GB: Qwen4-35B-A3B on Splash (production) vs Mistral 5 Nano
# (NemoChonk-Nano-95B-A7B-Preview) three ways: botdev BG4v3 MLX, llama.cpp IQ2_M,
# llama.cpp Q3_K_M (needs iogpu.wired_limit_mb raised). One server at a time on
# port 8090 (Splash keeps 8000). Speed blocks run ABCD then DCBA; each block is
# bench_speed.py x3 and bench_code_long.py x3. Then a seeded MMLU-Pro sample per arm.
# Restores Splash and the wired limit on exit.
#
#   ab_mbp.sh ROOT OUT      (ROOT holds venv/, scripts/, models/, botdev/, llama.cpp/)
set -u
ROOT=$1 OUT=$2
mkdir -p "$OUT"
PY=$ROOT/venv/bin/python
PLIST=$HOME/Library/LaunchAgents/ai.inco.splash.plist
LLAMA=$ROOT/llama.cpp/build/bin/llama-server
MLX=$ROOT/botdev/runtime/v26.12.4-botdev.7/bin/mlx-serve
NANO_EXTRA='{"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_p":1.0,"min_p":0.005}'
QWEN_EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/run.log"; }
wait_url() {  # url, seconds
  local end=$((SECONDS + $2))
  while ((SECONDS < end)); do curl -sf -o /dev/null "$1" && return 0; /bin/sleep 2; done
  return 1
}
mem() { echo "$1 $(vm_stat | awk '/Swapouts|Pageouts/ {gsub(/\./,"",$2); printf "%s=%s ", $1, $2}') $(sysctl -n vm.swapusage | awk '{print "swap_used=" $6}') $(memory_pressure | tail -1)" >> "$OUT/mem.log"; }

stop_all() {
  launchctl bootout gui/$(id -u) "$PLIST" 2>/dev/null
  pkill -f "llama-server -m" ; pkill -f "bin/mlx-serve serve"
  local end=$((SECONDS + 120))
  while pgrep -f "llama-server -m|bin/mlx-serve serve|splash serve|engine/splash" >/dev/null; do
    ((SECONDS > end)) && { log "WARN: a server did not exit"; break; }
    /bin/sleep 1
  done
  sudo -n sysctl -q iogpu.wired_limit_mb=0
}
restore() { stop_all; launchctl bootstrap gui/$(id -u) "$PLIST"; log "restored Splash, wired limit 0"; }
trap restore EXIT

# start_<arm> sets URL, MODEL, EXTRA and returns once the server answers.
start_qwen4() {
  launchctl bootstrap gui/$(id -u) "$PLIST"
  URL=http://127.0.0.1:8000/v1 MODEL=qwen4-35b-a3b-mbp EXTRA=$QWEN_EXTRA
  wait_url $URL/models 600
}
start_llama() {  # gguf, log name
  nohup $LLAMA -m "$1" --alias m --host 127.0.0.1 --port 8090 -ngl 99 -fa on \
    -c 65536 -np 4 --kv-unified --jinja --metrics --no-webui > "$OUT/server-$2.log" 2>&1 &
  URL=http://127.0.0.1:8090/v1 MODEL=m EXTRA=$NANO_EXTRA
  wait_url http://127.0.0.1:8090/health 900
}
start_iq2m() { start_llama $ROOT/models/iq2m/NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf iq2m; }
start_q3km() {
  sudo -n sysctl -q iogpu.wired_limit_mb=55296
  start_llama $ROOT/models/q3km/NemoChonk-Nano-95B-A7B-Preview-Q3_K_M/NemoChonk-Nano-95B-A7B-Preview-Q3_K_M.gguf q3km
}
start_mlx() {
  nohup $MLX serve --model $ROOT/botdev/models/Mistral-5-Nano-95B-MLX-64GB --host 127.0.0.1 \
    --port 8090 --ctx-size 65536 --max-concurrent 4 --mtp --no-drafter --max-resident-models 1 \
    --skip-mem-preflight > "$OUT/server-mlx.log" 2>&1 &
  URL=http://127.0.0.1:8090/v1 MODEL=Mistral-5-Nano-95B-MLX-64GB EXTRA=$NANO_EXTRA
  wait_url $URL/models 900
}

speed_block() {  # arm
  stop_all
  log "start $1"; start_$1 || { log "FAILED to start $1"; return; }
  mem "$1-before"
  $PY $ROOT/scripts/bench_speed.py --base-url $URL --model $MODEL --extra "$EXTRA" --runs 3 \
    --out "$OUT/$1_speed.jsonl" >> "$OUT/$1.log" 2>&1
  $PY $ROOT/scripts/bench_code_long.py --base-url $URL --model $MODEL --extra "$EXTRA" --runs 3 \
    --long-words 24000 --long-max-tokens 512 --out "$OUT/$1_codelong.jsonl" >> "$OUT/$1.log" 2>&1
  mem "$1-after"
  log "done $1"
}

mmlu() {  # arm, max_tokens, temperature, extra-override
  stop_all
  log "mmlu start $1"; start_$1 || { log "FAILED to start $1"; return; }
  mem "$1-mmlu-before"
  $PY $ROOT/scripts/mmlu_pro_sample.py --parquet $ROOT/data/mmlu_pro_test.parquet --base-url $URL \
    --model $MODEL --extra "$4" --max-tokens $2 --temperature $3 --concurrency 4 --seed 1 \
    --out "$OUT/mmlu_$1.jsonl" >> "$OUT/mmlu_$1.log" 2>&1
  mem "$1-mmlu-after"
  log "mmlu done $1"
}

NANO_MMLU='{"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"low"},"top_p":1.0,"min_p":0.005}'
QWEN_MMLU_OFF='{"chat_template_kwargs":{"enable_thinking":false},"top_p":0.8,"top_k":20}'
QWEN_MMLU_ON='{"chat_template_kwargs":{"enable_thinking":true},"top_p":0.95,"top_k":20}'
# 2026-12-18 run: the speed loop below ran through round 1 plus half of round 2's
# iq2m block, then was stopped to keep only MLX; MMLU was rerun with MODE=mmlu.
if [[ ${MODE:-all} != mmlu ]]; then
  for arm in qwen4 mlx q3km iq2m iq2m q3km mlx qwen4; do speed_block $arm; done
fi
mmlu mlx 8192 1.0 "$NANO_MMLU"
mmlu qwen4 4096 0.7 "$QWEN_MMLU_OFF"
mv "$OUT/mmlu_qwen4.jsonl" "$OUT/mmlu_qwen4_nothink.jsonl"; mv "$OUT/mmlu_qwen4.log" "$OUT/mmlu_qwen4_nothink.log"
mmlu qwen4 8192 0.6 "$QWEN_MMLU_ON"
mv "$OUT/mmlu_qwen4.jsonl" "$OUT/mmlu_qwen4_think.jsonl"; mv "$OUT/mmlu_qwen4.log" "$OUT/mmlu_qwen4_think.log"
log "all done"
