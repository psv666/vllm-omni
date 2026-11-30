# Last-commit ablation: Thinker KV blocks

This compares two PR revisions to isolate the final 64→16-token KV-block change. For the complete PR against its upstream baseline, use the [whole-PR report](../whole-pr-d2db075a/README.md).

Final source: `d2db075a46eefe072e0eccd7ebe8c928b5a50730`.

Baseline is the first PR revision `57bdb3f6b3`, remeasured with effective 64-token Thinker KV blocks. Optimized is the final profile with 16-token blocks. Both use the same MPS stage placement and 4→10-frame audio packets. Ref retains the previous measured reference and uses 10→10-frame packets.

| Metric | Baseline | Optimized | ref | Optimized vs baseline |
| --- | ---: | ---: | ---: | ---: |
| Throughput ↑ (req/s) | 43.21 | 45.75 | 42.01 | +5.9% |
| Audio RTF ↓ | 0.41142 | 0.38380 | 0.41655 | -6.7% |
| TTFT ↓ (ms) | 173.56 | 87.06 | 48.95 | -49.8% |
| TPOT ↓ (ms/token) | 27.78 | 11.67 | 17.69 | -58.0% |
| TTFP ↓ (ms, first audio packet) | 415.65 | 315.58 | 899.21 | -24.1% |
| E2E ↓ (ms) | 1452.84 | 1371.45 | 1490.07 | -5.6% |
| Audio RTF P95 ↓ | 0.55463 | 0.49657 | — | -10.5% |
| TTFT P99 ↓ (ms) | 427.32 | 436.61 | 222.72 | +2.2% |
| WER ↓ (%) | 2.805 | 2.767 | 4.355 | — |
| Speaker similarity ↑ | 0.820933 | 0.820924 | 0.821624 | — |

![Throughput and audio RTF](performance.png)

![TTFT, TPOT, TTFP and E2E](latency.png)

The contributor reported these new experiment values in the PR description. `metrics.json` records the reported means, available per-start values, revisions and reference provenance. Bars show two-start means; no range is inferred from unavailable raw samples. Percentile rows average each start's percentile.

Each new configuration had two fresh server starts, 64 warmups and the same ordered 1,088 English SeedTTS requests at C64, with one BF16 replica on 2× NVIDIA L20X (143771 MiB each). All four timing runs completed with zero failures. One start per revision received full WER/SIM scoring over all 1,088 requests. The final configuration combines a 16-token deployment-overlay start with an independent committed-profile rerun. Ref is retained from the preceding campaign and was not rerun in this block-size comparison.

With 16-token blocks, 1,073 requests reused 112 prefix tokens instead of 64. Mean Thinker prefill time fell from 106.85 to 41.68 ms. TTFT P99 increased 2.2%; the slowest samples were in the opening 64-request burst.

To reproduce baseline and optimized, check out the corresponding revision, start the profile below, and use the [common benchmark script](../benchmark.sh). Set `EVIDENCE_DIR` to the directory containing that script. Enable similarity scoring through `SEED_TTS_SIM_EVAL=1`.

```bash
CUDA_VISIBLE_DEVICES=0,5 vllm serve "$MODEL_PATH" --omni \
  --host 127.0.0.1 --port 29826 --served-model-name qwen3-baseline \
  --deploy-config vllm_omni/deploy/qwen3_omni_moe_mrv2_throughput.yaml \
  --stage-init-timeout 1800 --init-timeout 2000 \
  --enable-prompt-tokens-details

MODEL_PATH="$MODEL_PATH" SEED_TTS_ROOT="$SEED_TTS_ROOT" \
  SEED_TTS_SIM_EVAL=1 RESULT_DIR=result bash "$EVIDENCE_DIR/benchmark.sh"
```

The [historical deployment comparison](../README.md) retains the earlier 4→10-frame prototype results. Its optimized row describes the first PR revision, not this final profile.

