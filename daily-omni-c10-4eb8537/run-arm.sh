#!/usr/bin/env bash
set -euo pipefail
arm=$1
root="$ROOT/$arm"
export PYTHONPATH="$root" CUDA_CACHE_PATH="$RUN_DIR/cache/cuda" TRITON_CACHE_DIR="$RUN_DIR/cache/triton" TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/inductor" VLLM_CACHE_ROOT="$RUN_DIR/cache/vllm"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
profile=qwen3_omni_moe.yaml
if [[ $arm == head ]]; then profile=qwen3_omni_moe_mrv2_throughput.yaml; fi
file="$root/vllm_omni/deploy/$profile"
python -c 'import sys,vllm_omni,importlib.metadata as m;print(vllm_omni.__file__,sys.version); print({n:m.version(n) for n in ("vllm","torch","transformers","triton")})' > "$RUN_DIR/environment.txt"
sha256sum "$file" > "$RUN_DIR/profile.sha256"
test -z "$(ss -Hltn "sport = :$PORT")"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,name,memory.used --format=csv > "$RUN_DIR/devices.txt"
date -Is > "$RUN_DIR/start.txt"
for v in $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits); do [[ $v -lt 1024 ]]; done
setsid env PYTHONPATH="$root" vllm serve "$MODEL_PATH" --omni --host 127.0.0.1 --port "$PORT" --served-model-name qwen3-daily \
    --deploy-config "$file" --allowed-local-media-path "$VIDEOS" --enable-prompt-tokens-details \
    --stage-init-timeout 1200 --init-timeout 1500 > "$RUN_DIR/server.log" 2>&1 &
server=$!
vmstat -t 2 > "$RUN_DIR/host.log" &
monitor=$!
cleanup() {
    status=$?
    trap - EXIT
    kill -TERM "$monitor" "$server" 2>/dev/null || true
    for _ in {1..35}; do kill -0 "$server" 2>/dev/null || break; sleep 1; done
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    echo "$status" > "$RUN_DIR/exit-status"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for _ in {1..745}; do
    kill -0 "$server"
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
    sleep 2
done
curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null
date -Is > "$RUN_DIR/ready.txt"
PYTHONPATH="$ROOT/head" timeout --kill-after=15s 22m bash "$ROOT/benchmark.sh" > "$RUN_DIR/bench.log" 2>&1
date -Is > "$RUN_DIR/end.txt"
