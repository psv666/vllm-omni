#!/usr/bin/env bash
set -euo pipefail
vllm bench serve --omni --host 127.0.0.1 --port "$PORT" \
    --model "$MODEL_PATH" --served-model-name qwen3-daily \
    --dataset-name daily-omni --daily-omni-qa-json "$ROOT/sample.json" --daily-omni-video-dir "$VIDEOS" \
    --daily-omni-input-mode all --daily-omni-pack-mode qwen \
    --backend openai-chat-omni --endpoint /v1/chat/completions \
    --num-prompts 100 --max-concurrency 10 --num-warmups 10 --request-rate inf \
    --no-oversample --disable-shuffle --omni-isolate-prefix-cache --omni-fail-fast-on-timeout \
    --temperature 0 --seed 42 --extra-body '{"modalities":["text"],"seed":42}' \
    --percentile-metrics ttft --metric-percentiles 50,90,95,99 \
    --save-result --save-detailed --result-dir "$RUN_DIR" --result-filename result.json --trust-remote-code
