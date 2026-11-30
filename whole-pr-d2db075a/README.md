# Whole-PR performance: upstream → PR head

**Upstream baseline:** `43bb649b6b1f51e10118d15d9cdfe21375efe095`, the verified PR merge-base, using its default `qwen3_omni_moe.yaml`. **PR head:** `d2db075a46eefe072e0eccd7ebe8c928b5a50730`, using `qwen3_omni_moe_mrv2_throughput.yaml`. **ref:** the previously measured reference.

| Metric | Upstream baseline | PR head | ref | Head vs upstream |
| --- | ---: | ---: | ---: | ---: |
| Throughput ↑ (req/s) | 25.31 | 45.75 | 42.01 | +80.8% |
| Audio RTF ↓ | 0.70109 | 0.38380 | 0.41655 | -45.3% |
| TTFT ↓ (ms) | 139.75 | 87.06 | 48.95 | -37.7% |
| TPOT ↓ (ms/token) | 9.56 | 11.67 | 17.69 | +22.0% |
| TTFP ↓ (ms, first audio packet) | 851.13 | 315.58 | 899.21 | -62.9% |
| E2E ↓ (ms) | 2487.20 | 1371.45 | 1490.07 | -44.9% |
| Audio RTF P95 ↓ | — | 0.49657 | — | — |
| TTFT P99 ↓ (ms) | 426.61 | 436.61 | 222.72 | +2.3% |
| WER ↓ (%) | 2.498 | 2.767 | 4.355 | — |
| Speaker similarity ↑ | 0.820775 | 0.820924 | 0.821624 | — |

![Whole-PR throughput and audio RTF](performance.png)

![Whole-PR TTFT, TPOT, TTFP and E2E](latency.png)

The main table compares the complete PR against upstream. The [64→16-token KV-block comparison](../final-d2db075a/README.md) is a last-commit ablation and does not define the upstream baseline.

All configurations use one BF16 Qwen3-Omni-30B-A3B-Instruct replica on 2× NVIDIA L20X (143771 MiB each), English SeedTTS C64, 64 warmups and the same ordered 1,088 requests. Baseline uses the arithmetic mean of three retained upstream starts; PR head uses the two later reported starts; ref uses two retained reference starts. These were separate campaigns, not a contemporaneous same-pair A/B. The baseline records used physical GPUs 0 and 2. All baseline requests have complete TTFT/TPOT and WER/SIM coverage; head quality is from one fully scored start and ref quality from two.

The archived upstream deployment was checked against `43bb649b6` and matches its default configuration. The archived baseline patch only changes benchmark-client parsing and diagnostics. The normalized benchmark arguments and ordered request IDs match the retained comparison workload. `metrics.json` records source revisions, individual upstream results and hashes, the contributor-reported head values, and the separate last-commit ablation. Percentile rows average per-start percentiles; unavailable percentiles are marked `—`.

Whole-PR TPOT increases from 9.56 to 11.67 ms/token (+22.0%). The 27.78→11.67 ms/token reduction belongs to the last-commit KV-block ablation. Audio packetization is 4→25 codec frames upstream, 4→10 at PR head and 10→10 for ref.

For reproduction, use the pinned source revision and its corresponding deployment profile. Use the same model revision `26291f793822fb6be9555850f06dfe95f2d7e695` and the [common benchmark script](../benchmark.sh); similarity scoring uses `SEED_TTS_SIM_EVAL=1`.

```bash
# In the upstream checkout at 43bb649b6:
CUDA_VISIBLE_DEVICES=0,2 vllm serve "$MODEL_PATH" --omni \
  --host 127.0.0.1 --port 29826 --served-model-name qwen3-baseline \
  --deploy-config vllm_omni/deploy/qwen3_omni_moe.yaml \
  --stage-init-timeout 1800 --init-timeout 2000 --enable-prompt-tokens-details

# At PR head d2db075a46, use qwen3_omni_moe_mrv2_throughput.yaml instead.
# EVIDENCE_DIR is the directory containing the common benchmark script.
MODEL_PATH="$MODEL_PATH" SEED_TTS_ROOT="$SEED_TTS_ROOT" \
  SEED_TTS_SIM_EVAL=1 RESULT_DIR=result bash "$EVIDENCE_DIR/benchmark.sh"
```
