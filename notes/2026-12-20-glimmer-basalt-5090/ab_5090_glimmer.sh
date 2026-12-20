#!/usr/bin/env bash
# RTX 5090: Production Mistral 5 Nano (k8s Basalt 0.9.0, MXFP4 + MTP, expert-cache 5000)
# vs Muse Glimmer 1.5 30B (Basalt 0.10.0, bit-exact NVFP4 + DFlash-2, --kv nvfp4).
# One server at a time on :18100 (Nano via k8s port-forward; Glimmer via Docker).
#
#   ab_5090_glimmer.sh GLIMMER_DIR OUT_DIR
set -uo pipefail
GDIR=${1:?usage: ab_5090_glimmer.sh GLIMMER_DIR OUT_DIR}
OUT=${2:?usage: ab_5090_glimmer.sh GLIMMER_DIR OUT_DIR}
EVALS=$(cd "$(dirname "$0")/../.." && pwd)
PARQUET=${PARQUET:-$HOME/models/data/mmlu_pro_test.parquet}
URL=http://localhost:18100/v1
LOW='{"reasoning_effort":"low"}'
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

stop_glimmer() {
  docker rm -f ab-glimmer >/dev/null 2>&1 || true
}

cleanup() {
  stop_pf
  stop_glimmer
}
trap cleanup EXIT

start_nano() {
  stop_pf
  stop_glimmer
  gpu on >/dev/null 2>&1 || true
  kubectl -n llm-gateway rollout status deploy/basalt-nano --timeout=300s >/dev/null 2>&1 || return 1
  kubectl -n llm-gateway port-forward svc/basalt-nano 18100:8080 >/tmp/pf-nano.log 2>&1 &
  PF_PID=$!
  wait-for -t 60 -- sh -c 'curl -sf localhost:18100/health | grep -q "\"loaded\": *true"'
}

stop_nano() {
  stop_pf
  gpu off 2h >/dev/null 2>&1 || true
}

start_glimmer() {
  stop_pf
  stop_glimmer
  gpu off 2h >/dev/null 2>&1 || true
  docker run -d --name ab-glimmer --gpus all \
    --ulimit memlock=-1 --cap-add IPC_LOCK \
    -e HOME=/tmp/home -p 127.0.0.1:18100:8080 \
    -v "$GDIR":/models:ro \
    basalt:0.10.0-local serve /models/Muse-Glimmer-1.5-30B-NVFP4.basalt \
    --alias m --host 0.0.0.0 --port 8080 --kv nvfp4 \
    --max-context 262144 --max-running 8 --vram-reserve-mib 3072 \
    --vision dynamic "$@" >/dev/null
  wait-for -t 180 -- sh -c 'curl -sf localhost:18100/health | grep -q "\"loaded\": *true"'
}

save_glimmer_logs() {
  docker logs ab-glimmer > "$OUT/server-glimmer-$1.log" 2>&1 || true
  docker exec ab-glimmer sh -c 'cat /tmp/home/.cache/basalt/*/engine.log 2>/dev/null' > "$OUT/engine-glimmer-$1.log" 2>&1 || true
}

run_speed() { # arm, model, extra
  local arm=$1 model=$2 extra=$3
  cd "$EVALS"
  uv run python scripts/bench_speed.py --base-url "$URL" --model "$model" --extra "$extra" --runs 2 \
    --out "$OUT/${arm}_speed.jsonl" >> "$OUT/$arm.log" 2>&1
  uv run python scripts/bench_code_long.py --base-url "$URL" --model "$model" --extra "$extra" --runs 2 \
    --long-max-tokens 512 --out "$OUT/${arm}_codelong.jsonl" >> "$OUT/$arm.log" 2>&1
  nvidia-smi --query-gpu=memory.used,memory.free,power.draw.average,clocks.sm --format=csv,noheader >> "$OUT/$arm.log"
  free -m | awk 'NR==2{printf "ram_used=%sMiB ram_avail=%sMiB ", $3, $7} NR==3{printf "swap_used=%sMiB\n", $3}' >> "$OUT/$arm.log"
}

MODE=${MODE:-all}

if [[ $MODE == speed || $MODE == all ]]; then
  for round in 1 2 3; do
    for arm in nano glimmer; do
      log "speed round $round: $arm"
      if [[ $arm == nano ]]; then
        start_nano || { log "FAILED nano r$round"; continue; }
        run_speed nano mistral-5-nano "$LOW"
        stop_nano
      else
        start_glimmer || { log "FAILED glimmer r$round"; save_glimmer_logs "r$round"; stop_glimmer; continue; }
        run_speed glimmer m "$LOW"
        save_glimmer_logs "r$round"
        stop_glimmer
      fi
    done
  done
  log "speed done"
fi

if [[ $MODE == quality || $MODE == all ]]; then
  log "quality: starting glimmer"
  start_glimmer || { log "FAILED glimmer quality"; save_glimmer_logs quality; exit 1; }

  log "vision_check glimmer (max_tokens=512)"
  (cd "$EVALS" && uv run --with pillow python - "$URL" "$OUT/vision_glimmer.json" <<'PY' > "$OUT/vision_glimmer.log" 2>&1
import base64, io, json, sys
from openai import OpenAI
import scripts.vision_check as vc
url, out_path = sys.argv[1], sys.argv[2]
c = OpenAI(base_url=url, api_key="none", timeout=120)
res = []
for make in (vc.receipt, vc.chart, vc.table, vc.shapes, vc.sign):
    im, q, want = make()
    buf = io.BytesIO(); im.save(buf, "PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = c.chat.completions.create(
        model="m", temperature=0, max_tokens=512,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": q}]}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    got = (r.choices[0].message.content or "").strip()
    ok = want.lower().replace(" ", "") in got.lower().replace(" ", "").replace("$", "")
    res.append({"case": make.__name__, "want": want, "got": got, "pass": ok, "tokens": r.usage.completion_tokens})
    print(f"{make.__name__:8} want={want!r:10} got={got!r} tok={r.usage.completion_tokens} {'PASS' if ok else 'FAIL'}")
print(f"vision {sum(x['pass'] for x in res)}/{len(res)}")
open(out_path, "w").write(json.dumps(res, indent=1))
PY
  )
  log "vision_check: $(tail -2 "$OUT/vision_glimmer.log" | tr '\n' ' ')"

  log "mmlu glimmer_low"
  (cd "$EVALS" && uv run --with pyarrow python scripts/mmlu_pro_sample.py --parquet "$PARQUET" \
    --base-url "$URL" --model m --max-tokens 8192 --temperature 1.0 \
    --extra '{"reasoning_effort":"low","top_p":0.95,"top_k":64}' --concurrency 8 --seed 1 \
    --out "$OUT/mmlu_glimmer_low.jsonl" > "$OUT/mmlu_glimmer_low.log" 2>&1)
  log "mmlu glimmer_low: $(tail -2 "$OUT/mmlu_glimmer_low.log" | tr '\n' ' ')"

  log "coding glimmer"
  python3 "$HOME/Projects/home-k8s/apps/llm-gateway/bench/hard_compare.py" \
    --base-url "$URL" --models m --output "$OUT/coding_glimmer" --coding-only --thinking \
    > "$OUT/coding_glimmer.log" 2>&1
  log "coding glimmer: $(grep -c ' True ' "$OUT/coding_glimmer.log")/8 turns passed"

  save_glimmer_logs quality
  stop_glimmer

  log "limiter: glimmer no-drafter (--spec 0)"
  start_glimmer --spec 0 && {
    cd "$EVALS"
    uv run python scripts/bench_speed.py --base-url "$URL" --model m --extra "$LOW" --runs 2 \
      --out "$OUT/glimmer_nospec_speed.jsonl" > "$OUT/glimmer_nospec.log" 2>&1
    save_glimmer_logs nospec
  }
  stop_glimmer
  log "quality done"
fi

if [[ $MODE == jarvis || $MODE == all ]]; then
  for round in 1 2 3; do
    for arm in nano glimmer; do
      log "jarvis $arm $round"
      if [[ $arm == nano ]]; then
        start_nano || { log "FAILED jarvis nano $round"; continue; }
        (cd "$HOME/Projects/jarvis" && uv run --no-sync python -m jarvis.evaluate --live \
          --url "$URL" --model mistral-5-nano --split all --timeout 45 --budget 300 \
          --output "$OUT/jarvis_nano_$round.json" > "$OUT/jarvis_nano_$round.log" 2>&1)
        log "jarvis nano $round: $(python3 -c 'import json,sys;s=json.load(open(sys.argv[1]))["summary"];print(s["passed"],"/",s["total"])' "$OUT/jarvis_nano_$round.json" 2>&1 | tail -1)"
        stop_nano
      else
        start_glimmer || { log "FAILED jarvis glimmer $round"; save_glimmer_logs "jarvis$round"; stop_glimmer; continue; }
        (cd "$HOME/Projects/jarvis" && uv run --no-sync python -m jarvis.evaluate --live \
          --url "$URL" --model m --split all --timeout 45 --budget 300 \
          --output "$OUT/jarvis_glimmer_$round.json" > "$OUT/jarvis_glimmer_$round.log" 2>&1)
        log "jarvis glimmer $round: $(python3 -c 'import json,sys;s=json.load(open(sys.argv[1]))["summary"];print(s["passed"],"/",s["total"])' "$OUT/jarvis_glimmer_$round.json" 2>&1 | tail -1)"
        save_glimmer_logs "jarvis$round"
        stop_glimmer
      fi
    done
  done
  log "jarvis done"
fi

# Always restore production basalt-nano at the end
gpu on >/dev/null 2>&1 || true
log "ALL COMPLETE"
