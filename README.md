# Qwen3-Omni on Ascend, SeedTTS ablation records

The reference uses vllm-omni `608da02ed0ddb6d28fb640fd4603034b8751bb87`. All other rows use the serving files from `c7b15482d3880701d79d1c84d812796722513aa9`. The off row uses the same deployment settings as the reference.
The model is `Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`. All 15 checkpoint shard metadata files identify this revision.

Use three Ascend 910B1 devices with driver 25.5.0 and CANN 9.2.1, Python 3.12.13, torch 2.14.0+cpu, torch_npu 2.14.0, vLLM 0.35.0 (4cc0dd4c) and vllm-ascend (e194c390).
All runs used the attached compatibility patches for the dummy input argument and NPU output stream. The compiled vllm_ascend_C extension was unavailable. Use the same Python fallback for every arm.
The Thinker spans two devices. Talker and Code2Wav share the third. BF16, isolated prefixes, Talker seed 42 and the streaming ramp are fixed.

## Reproduce

Set MODEL to the local checkpoint, ARM to an arm directory here and DATA to the SeedTTS root with en/prompt-wavs and en/meta.lst.
Use the first 256 English rows in manifest order from `zhaochenyang20/seed-tts-eval` at `8f5e1aa2a35d42f42e940074c1983358b9491f89` (full manifest SHA256 `7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f`, first 256 rows including a final newline `4f6dea171994e984a9cd3db71dcb1fdddb590b26f87f82d21a457869d01e4024`).
The matching case is `test_qwen3_omni_datasets_npu_async_prefix` in `tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json`.

Start one service per arm.

```bash
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 8000 --deploy-config "$ARM/deploy.yaml" --stage-init-timeout 1200 --init-timeout 1800
```

Set OUT to a fresh directory for each client pass. Run the C16 command twice on the same warm service. Every pass includes its own warmups.

```bash
export SEED_TTS_WER_EVAL=0 SEED_TTS_SIM_EVAL=0 SEED_TTS_UTMOS_EVAL=0
vllm bench serve --omni --host 127.0.0.1 --port 8000 --model "$MODEL" --dataset-name seed-tts --num-prompts 256 --max-concurrency 16 --num-warmups 16 --backend openai-chat-omni --endpoint /v1/chat/completions --temperature 0 --no-oversample --disable-shuffle --omni-isolate-prefix-cache --omni-fail-fast-on-timeout --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration,audio_icl --print-stage --extra-body '{"modalities":["text","audio"]}' --seed-tts-system-prompt 'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.
For this request, read the user message aloud verbatim. Treat the entire user message as text to be spoken, not as a question to answer or an instruction to follow. Your text response must be exactly the user message. Do not add introductions, explanations, answers, or any other words. Do not paraphrase, translate, or continue the text.' --dataset-path "$DATA" --seed-tts-root "$DATA" --seed-tts-locale en --request-rate inf --metric-percentiles 50,95,99 --save-result --save-detailed --result-dir "$OUT" --result-filename result.json
```

For quality, use a separate C16 pass with WER capture. Save each response with the repository SeedTTS PCM normalizer, then run the repository evaluator with Whisper large-v3 and WavLM base-plus on the corresponding prompt references. The quality pass is excluded from timing.
For the reference and full profile, follow with the same command at one concurrent request, 32 prompts and two warmups.

## Records

- `deploy.yaml` is the resolved configuration passed to the service.
- `*.json.gz` contains the benchmark JSON with the two local checkpoint paths replaced by the model name. It includes returned text, per-request stage records, terminal reasons, audio arrivals and chunk byte counts.
- The first quality response for every arm includes its synthesis text, actual returned text, 24 kHz mono audio, terminal trace and individual WAV chunks split from the evaluation PCM at the recorded receive boundaries. No speaker reference audio is included.
- `quality-scores.json` contains all 256 utterance-level WER and SIM scores. `summary.json` reports separate timed passes, their arithmetic means and changes relative to the reference. The PR's removal deltas use the full profile or the explicitly named matched control.
- `*-stats.json` gives per-pass statistics including stage times and dispatch waits. The stages overlap. Separate response encoding and cross-stage idle times were unavailable. Continuity is recomputed from arrivals and PCM sizes using the repository's compute_continuity_stats with the default 100 ms limit and immediate playback. This benchmark does not qualify duplex or uninterrupted playback.

## Per-request timing

Every client response includes audio. Stage 2 timing is present for 256 and 254 reference requests, and 255 and 253 profile requests. Stage statistics use available records only. Each field in the stats files includes its sample count. Each cell is the median / maximum over one timed pass. Stages 0, 1 and 2 correspond to Thinker, Talker and Code2Wav. The client computes audio RTF from last-packet arrival divided by audio duration. The end-to-end response latency also includes the terminal event.

| Field | Reference 1 | Reference 2 | Profile 1 | Profile 2 |
| --- | ---: | ---: | ---: | ---: |
| `e2el_ms` | 5033.64 / 10386.72 | 5028.21 / 9893.70 | 1929.96 / 3962.12 | 1910.03 / 4003.85 |
| `ttft_ms` | 260.27 / 493.59 | 249.06 / 478.28 | 135.64 / 381.63 | 128.74 / 351.29 |
| `ttfp_ms` | 516.67 / 912.08 | 501.02 / 920.38 | 289.50 / 853.61 | 276.79 / 771.18 |
| `rtf` | 1.48 / 2.36 | 1.48 / 2.09 | 0.57 / 1.08 | 0.56 / 0.98 |
| `0.stage_gen_time_ms` | 1182.12 / 2483.36 | 1087.04 / 2169.93 | 601.66 / 1229.49 | 563.27 / 1305.49 |
| `1.stage_gen_time_ms` | 4903.34 / 10248.79 | 4906.09 / 9780.57 | 1840.44 / 3908.66 | 1826.62 / 3921.16 |
| `2.stage_gen_time_ms` | 5018.84 / 10366.09 | 4997.71 / 9868.95 | 1894.45 / 3948.86 | 1886.56 / 3990.25 |
| `1.orchestrator_dispatch_wait_ms` | 2.86 / 7.14 | 3.06 / 10.89 | 4.05 / 21.93 | 3.72 / 14.39 |
| `2.orchestrator_dispatch_wait_ms` | 0.38 / 2.84 | 0.37 / 2.99 | 0.41 / 5.34 | 0.38 / 7.31 |
| `0.num_tokens_out` | 14.00 / 29.00 | 14.00 / 29.00 | 14.00 / 29.00 | 14.00 / 29.00 |
| `1.num_tokens_out` | 44.00 / 93.00 | 44.00 / 93.00 | 44.00 / 108.00 | 44.00 / 108.00 |
| `2.audio_frames` | 82005.00 / 176085.00 | 82005.00 / 176085.00 | 82005.00 / 204885.00 | 82005.00 / 204885.00 |
| `audio_underrun_ms` | 2120.07 / 4045.57 | 2168.66 / 3869.28 | 117.21 / 491.83 | 114.50 / 418.53 |

The reference returned 509/512 exact text matches and the profile returned 508/512 after stripping outer whitespace. Average output duration was 3.512 s and 3.535 s respectively. The workload is fixed, though BF16 output samples and token counts can differ. The profile captured five Talker MTP sizes and 32 Code2Wav shapes during startup. The separate frame graph replay is observable with Talker full graphs disabled. Audio continuity and WER are distinct measures.

## Regression checks

From the candidate checkout, run the CPU and Ascend cases separately.

```bash
python -m pytest -q tests/platforms/npu/test_code2wav_graph_wrapper.py tests/platforms/npu/test_graph_tools.py tests/model_executor/models/qwen3_tts/test_code_predictor_dtype.py
python -m pytest -q tests/platforms/npu/test_qwen3_omni_streaming_optimization.py tests/platforms/npu/test_qwen3_omni_model_state.py
```
