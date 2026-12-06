# SeedTTS C64 seeded uniform ablation

Both arms ran candidate `3502835e5fd4df5ab64c8fb6f0baac690624b291` with BF16 Qwen/Qwen3-Omni-30B-A3B-Instruct, snapshot `26291f793822fb6be9555850f06dfe95f2d7e695`. Both ran on physical GPUs 2 and 3 from one scheduler allocation, two NVIDIA L20X with 143771 MiB each. Thinker used the default 0.90 memory target. Stage placement, MPS, graph shapes, decoding, the metric probe and the client were identical. The service was restarted between arms. The enabled arm ran first. The server log confirmed the fused CUDA path in that arm.

Each arm had 64 warmups and 1,088 formal English SeedTTS prompts at concurrency 64. The evaluator scored the generated audio after the client timing window. With one run per arm the comparison provides no estimate of restart-to-restart variability.

| Metric | Disabled | Enabled |
| --- | ---: | ---: |
| Requests/s | 34.34 | 43.95 |
| Mean Talker step, ms | 33.44 | 24.52 |
| Timed Talker steps | 937 | 993 |
| Mean client text TTFT, ms | 75.18 | 108.87 |
| Mean WER, % | 2.721 | 2.683 |
| Mean speaker similarity | 0.82088 | 0.82114 |

The probe recorded CUDA events from Talker runner `execute_model` through `sample_tokens`, including intervening stream waits. A background thread harvested completed events. The two `timed-steps.csv` files retain steps whose host start fell inside the client's formal monotonic timing window. The active batch mix and number of steps can differ between runs.

The [paired outputs](paired-outputs.csv.gz) include generated text and quality scores for all 1,088 utterances. The text matched for 1,087 utterances. Both directories contain the two regular paired audio samples and the pair with different returned text (row 952). Each audio file has a companion transcript. [Full metrics](pair-summary.json) · [Disabled arm](off/) · [Enabled arm](on/)

## Reproduction

Start with two fresh service processes from the candidate on the same GPU pair. Apply [the measurement patch](probe.patch) to the benchmark checkout and put [step_probe.py](step_probe.py) on both processes' Python path. Set `PR11347_STEP_LOG` on the server to the CSV path and `PR11347_WINDOW` on the client to a separate file path for each arm. Set `MODEL_PATH` to the checkpoint above. The enabled arm used automatic deployment selection. Add `--deploy-config off/deploy.yaml` for the disabled arm. The two resolved input YAMLs differ only in `code_predictor_fused_seeded_uniforms`.

```sh
vllm serve "$MODEL_PATH" --omni --host 127.0.0.1 --port 32187 \
  --served-model-name qwen3-baseline --enable-prompt-tokens-details \
  --stage-init-timeout 1200 --init-timeout 1300
```

Run [benchmark.sh](benchmark.sh) with `SEED_TTS_ROOT`, `RESULT_DIR`, `SEED_TTS_WER_SAVE_AUDIO_DIR`, and `SEED_TTS_WER_SAVE_ITEMS=1`. The run used Whisper large-v3 and WavLM-base-plus speaker verification (`SEED_TTS_SIM_EVAL=1`). The script loads the [system prompt](system-prompt.txt) from its own directory.
