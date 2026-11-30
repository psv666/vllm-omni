# Historical Qwen3-Omni deployment comparison

The [whole-PR comparison against upstream](whole-pr-d2db075a/README.md) is the primary report for head `d2db075a46`. The [64→16-token KV-block comparison](final-d2db075a/README.md) is a last-commit ablation. The results below describe an earlier deployment comparison.

One BF16 replica on the same two NVIDIA L20X GPUs (143771 MiB each), physical GPUs 0 and 5. Each configuration has two independent server starts, 64 warmup requests, then the same ordered 1088 English SeedTTS requests at concurrency 64.

![Throughput and audio RTF](performance.png)

| Metric | Baseline | Optimized | ref | Optimized vs baseline |
| --- | ---: | ---: | ---: | ---: |
| Throughput ↑ (req/s) | 34.00 | 42.44 | 42.01 | +24.8% |
| Audio RTF ↓ | 0.524 | 0.419 | 0.417 | -20.0% |
| TTFT ↓ (ms) | 163.16 | 185.83 | 48.95 | +13.9% |
| TPOT ↓ (ms/token) | 27.64 | 28.66 | 17.69 | +3.7% |
| TTFP ↓ (ms, first audio packet) | 438.21 | 433.39 | 899.21 | -1.1% |
| E2E ↓ (ms) | 1860.23 | 1478.23 | 1490.07 | -20.5% |
| WER ↓ (%) | 2.76 | 2.82 | 4.36 | — |
| Speaker similarity ↑ | 0.82085 | 0.82089 | 0.82162 | — |

All 1088 requests in each of the six runs completed and received WER/SIM scores.

![TTFT, TPOT, audio TTFP and request E2E](latency.png)

All latency values are lower-is-better. This profile trades some text latency for higher speech throughput and lower E2E latency. Baseline and optimized use 4→10 codec-frame packets; ref uses 10→10.

The baseline is the **previous optimized 4-to-10-frame deployment**, including 32 codec state slots and text-projection caching. It places Thinker and Code2Wav on the first GPU and Talker on the second, without MPS. The retained throughput profile moves Code2Wav beside Talker, enables private global MPS, and enables fused exact seeded uniforms. These are aggregate deployment gains, not isolated gains for every code change in the PR or a measurement against stock main.

`baseline.yaml` and `optimized.yaml` are the exact recorded configurations. `metrics.json` contains all six aggregate run records, raw result hashes, an ordered-request fingerprint, software versions and the measured source manifest. It excludes raw request text and audio. Measurements used upstream base `43bb649b6`, request-owned codec commit `e0cd7b5e1`, and the retained optimization patch; the submitted inference sources preserve that implementation. Deployment, tests, benchmark variable naming and source comments were cleaned up after measurement; executable inference code is unchanged.

Baseline/optimized software: Python 3.12.13, vLLM 0.34.0, PyTorch 2.14.0+cu130, CUDA 13.0, Transformers 5.22.2, Triton 3.8.0, FlashInfer 0.7.3. Ref: PyTorch 2.14.1, Transformers 5.19.0, Triton 3.8.0, FlashInfer 0.7.2; its snapshot and local patch hashes are recorded in `metrics.json`. Model revision: `26291f793822fb6be9555850f06dfe95f2d7e695`.

To reproduce baseline and optimized, check out the PR branch, use the same local model revision and English SeedTTS dataset, and start one configuration at a time:

```bash
CUDA_VISIBLE_DEVICES=0,5 vllm serve "$MODEL_PATH" --omni \
  --host 127.0.0.1 --port 29826 --served-model-name qwen3-baseline \
  --deploy-config baseline.yaml --enable-prompt-tokens-details \
  --stage-init-timeout 1800 --init-timeout 2000

MODEL_PATH="$MODEL_PATH" SEED_TTS_ROOT="$SEED_TTS_ROOT" \
  RESULT_DIR=baseline-a bash benchmark.sh
```

Repeat after a fresh server start, then do the same with `optimized.yaml`. WER/SIM evaluator assets must be available through the benchmark's standard configuration. The production profile in the PR has equivalent effective CUDA settings to `optimized.yaml`.

Re-render the figure with `python plot.py` after installing matplotlib. Bars are two-run arithmetic means and whiskers are observed min/max, not confidence intervals. Other concurrency levels and other accelerators were not qualified by this comparison.
