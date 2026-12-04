# Full Daily-Omni comparison on Ascend

Base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` to head `6c92457be880f33ff6c5f9f5341d436de4969764`.
Model: Qwen3-Omni-30B-A3B-Instruct, unchanged BF16 weights. One API worker, default async Thinker scheduling, each revision's unmodified default NPU YAML. The head includes runtime and graph/cache defaults; this is not an isolated graph or copy-path ablation.

One reservation holds physical NPUs 2, 4 and 6 across both revisions. Thinker TP2 uses the first two cards; Talker and Code2Wav reside on the third. Base then head, one fresh service process each, disk compilation cache reused, device graphs captured anew.

Full Daily-Omni QA: 1,197 requests per revision, 647 x 30s and 550 x 60s, 684 videos. Original ordered inputs, no shuffle or oversampling. SHA-256 `3210a45d42424c7d57c1b40a0b9aa2708fc02fab2364bf01fd7d16e1242e146b`. Ordered video IDs, gold labels, durations and input token counts match between revisions. Full video plus separate WAV, qwen packing, unchanged frame/pixel/audio processing. Text-only output; no TTFP or audio RTF measurement.

The native client is fixed to head for both servers. Two compatibility requests, native readiness probes and ten warmups per revision are excluded from the formal 1,197. Native prefix salts separate readiness/warmups from the formal group. The formal group permits natural reuse; multimodal processor caching follows defaults. The client does not retain cached-token counts, so no hit rate is reported.

Serve from each revision with the pinned runtime:

```bash
python -u -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
  --omni --host 127.0.0.1 --port 19075 \
  --served-model-name qwen3-omni-baseline \
  --stage-init-timeout 1200 --init-timeout 1800 \
  --enable-prompt-tokens-details
```

Native benchmark from the fixed head checkout:

```bash
python -u -m vllm_omni.entrypoints.cli.main bench serve --omni \
  --model "$MODEL" --tokenizer "$MODEL" \
  --served-model-name qwen3-omni-baseline --host 127.0.0.1 --port 19075 \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --dataset-name daily-omni --daily-omni-qa-json "$DAILY_QA" \
  --daily-omni-video-dir "$DAILY_MEDIA" --daily-omni-inline-local-video \
  --daily-omni-input-mode all --daily-omni-pack-mode qwen \
  --num-prompts 1197 --max-concurrency 10 --num-warmups 10 \
  --request-rate inf --seed 42 --temperature 0 --disable-shuffle --no-oversample \
  --extra-body '{"modalities":["text"],"seed":42}' --omni-isolate-prefix-cache \
  --omni-fail-fast-on-timeout --omni-request-timeout-s 900 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --daily-omni-save-eval-items --save-result --save-detailed \
  --result-dir "$RESULT_DIR" --result-filename metrics.json
```

Native MCQ scoring gives base 866/1197 and head 863/1197, no parse failures. Across paired questions, 11 change from correct to incorrect and 8 from incorrect to correct. Twenty-three predicted options change, including four where both predictions are incorrect. The net accuracy delta is -0.2506 percentage points; its cause was not isolated. This is not declared accuracy-equivalent. The 69% reference threshold comes from the repository's full Daily-Omni CUDA C8 case; this is a manual Ascend C10 test.

TTFT mean and p95 are recalculated from all 1,197 finite positive native samples. All requests complete with nonempty text; failures, timeouts and cancellations are zero. The native max_concurrent_requests metric counts overlaps with one-second buckets; the semaphore and connection pool limit actual request concurrency to 10.

HBM is externally sampled with read-only npu-smi, including startup, capture, warmup and inference. Nominal wait between queries is 2 s; actual intervals have median 3.175 s, p95 3.293 s and maximum 4.149 s. There are 1,100 samples and zero sampling errors. Reported peaks and minimum headroom are observed samples, not exact allocator high-water marks. No OOM diagnostic occurs in either server/client log. The conclusion is limited to this workload and concurrency.

All source, default-YAML and dependency pins were checked clean; runtime dependency versions match. Service processes stop and the reservation releases after measurement. Public artifacts contain aggregates and figures; datasets, media and raw local harness remain local.
