#!/usr/bin/env bash
set -euo pipefail
umask 077
export ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
trap 'echo $? > campaign.exit' EXIT
export PATH="/tmp/qwen3-throughput-pr-20261129/.venv/bin:$PATH"
export MODEL_PATH=/tmp/qwen3-single-c64-pengsiv-20261128/26291f793822fb6be9555850f06dfe95f2d7e695
export VIDEOS=/data/models/hub/datasets--liarliar--Daily-Omni/snapshots/bf5a6ee4c829510b7a14869e3104efeafc330b07/Videos
export DAILY_OMNI_SAVE_EVAL_ITEMS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=/data/models/hub CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
export PORT=31898
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+$ ]]
echo "$CUDA_VISIBLE_DEVICES" > allocation.txt
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv > hardware.csv
sha256sum sample.json > sample.sha256
# Warm the local media page cache equally before both starts; the model's own caches start fresh.
for arm in base head; do
    export RUN_DIR="$ROOT/$arm-run"
    mkdir "$RUN_DIR"
    python touch_media.py
    bash run-arm.sh "$arm" > "$RUN_DIR/launch.log" 2>&1
    python verify.py "$arm" > "$RUN_DIR/check.log"
done
