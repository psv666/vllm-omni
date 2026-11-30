#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the recorded model revision}"
: "${SEED_TTS_ROOT:?Set SEED_TTS_ROOT to the English SeedTTS dataset}"
export SEED_TTS_SIM_EVAL="${SEED_TTS_SIM_EVAL:-1}"
evidence_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${RESULT_DIR:-result}"

vllm bench serve --omni --host "${SERVER_HOST:-127.0.0.1}" --port 29826 \
  --model "$MODEL_PATH" --served-model-name qwen3-baseline \
  --request-rate inf --num-prompts 1088 --max-concurrency 64 --num-warmups 64 \
  --save-result --save-detailed --result-dir "${RESULT_DIR:-result}" \
  --result-filename result.json --trust-remote-code --dataset-name seed-tts \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --temperature 0 --no-oversample --disable-shuffle \
  --omni-isolate-prefix-cache --omni-fail-fast-on-timeout \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration \
  --extra-body '{"modalities":["text","audio"],"seed":42}' \
  --seed-tts-system-prompt "$(cat "$evidence_dir/system-prompt.txt")" \
  --seed-tts-wer-eval \
  --dataset-path "$SEED_TTS_ROOT" --seed-tts-root "$SEED_TTS_ROOT" \
  --seed-tts-locale en
