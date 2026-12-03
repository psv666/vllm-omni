# Qwen3-Omni streaming speech review evidence

This campaign checks the opt-in CUDA throughput profile in [PR #11347](https://github.com/vllm-project/vllm-omni/pull/11347), the choice of continuation packet size, and the review follow-up paths.

## Revisions and protocol

| Role | vLLM-Omni commit | Configuration |
| --- | --- | --- |
| Upstream server | `60210628e2e9d76467db68e53381d69bddff37a1` | Default `qwen3_omni_moe.yaml` |
| Candidate server and common client | `9b4f65b2cb561b76f1ee530ba6fa123313b002fc` | Throughput profile, separate 10- and 25-frame continuation runs |
| Review follow-up diagnostic | `d8ea4d393c5804aa7a80c44a8cc861b4723a69f5` plus observation hooks | Selected 10-frame throughput profile with per-request decoder path recording |

One BF16 Qwen3-Omni-30B-A3B-Instruct replica on the same two NVIDIA L20X GPUs, each with 143,771 MiB. The six benchmark starts used English SeedTTS C64, 64 warmups, and the same ordered 1,088 measured prompts at temperature 0 with request seed 42. Every start had full WER and speaker-similarity coverage. The candidate profiles vary only `codec_chunk_frames`; the first packet has four codec frames in every condition.

The model revision is `26291f793822fb6be9555850f06dfe95f2d7e695`. The runtime used vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, Triton 3.8.0 and FlashInfer 0.7.3.

![Throughput and audio RTF by deployment](performance.png)

![TTFT, TPOT, first audio, and end-to-end latency](latency.png)

| Metric | Upstream 4→25 | Profile 4→25 | Profile 4→10 | 4→10 vs upstream |
| --- | ---: | ---: | ---: | ---: |
| Throughput (req/s) | 25.11 | 45.34 | 43.98 | +75.2% |
| Audio RTF | 0.70743 | 0.38955 | 0.39869 | -43.6% |
| Audio RTF P99 | 1.04135 | 0.62858 | 0.59771 | -42.6% |
| Text TTFT (ms) | 141.30 | 114.79 | 95.08 | -32.7% |
| Text TTFT P99 (ms) | 496.23 | 457.81 | 417.42 | -15.9% |
| Text TPOT (ms/token) | 9.63 | 13.38 | 12.34 | +28.2% |
| First audio (ms) | 882.10 | 355.24 | 337.07 | -61.8% |
| E2E (ms) | 2507.84 | 1382.92 | 1426.66 | -43.1% |
| Audio underrun P99 (ms) | 980.58 | 547.96 | 180.25 | -81.6% |
| Continuity rate (≤100 ms, %) | 3.13 | 4.18 | 95.27 | +92.14 pp |
| WER (%) | 2.480 | 2.777 | 2.653 | +0.17 pp |
| Speaker similarity | 0.82077 | 0.82108 | 0.82092 | — |

![Playback continuity, word error rate, and RTF for each continuation packet size](packet-size.png)

Regenerate the figures from [the run summary](summary.json) with [plot.py](plot.py) and Matplotlib.

Audio continuity uses client read timestamps and simulates playback from the first audio packet with a 100 ms underrun budget. P99 columns average the per-start percentiles. [Run data](runs/) · [Summary and stage data](summary.json) · [Paired quality results](packet-paired-quality.json)

The [audio sample manifest](waveform-evidence/manifest.json) links the same two input utterances across configurations. Each sample contains final generated audio, individual WAV files reconstructed from the received chunks, text, and timestamps. The samples are generated benchmark outputs. The raw result files retain all returned text and audio timing records. The published copies normalize local model and file paths; each run manifest records both hashes.

## Review checks

- The [kernel probe](kernel-measure.json) records two compiled variants for seven and eight live rows in the original kernel and one variant in the runtime-count candidate. Warm device timing is about 2 µs per invocation in both versions. [Native RNG and generator tests](kernel-pytest.log)
- The [codec probe](codec-probe.json) uses the same 144 generated codec frames and real BF16 decoder weights for stateful, forced-overflow and ramp cases. The stateful and forced-overflow paths produce 275,925 samples. Boundary RMS relative to full decode is 0.00168 for the stateful path and 0.01855 for forced overflow. The mixed replay trace counts 120 pageable H2D metadata transfers before the fix and 120 pinned transfers after it, with equal replayed samples.

The selected profile was also run on `d8ea4d393c` with per-request path recording. All 1,088 measured requests matched a decoder path and had complete WER and similarity results. The cohorts can differ in utterance content and length.

| Decoder path | Requests | WER (%) | Speaker similarity |
| --- | ---: | ---: | ---: |
| Incremental throughout | 619 | 2.721 | 0.81973 |
| Windowed fallback throughout | 469 (43.1%) | 2.433 | 0.82275 |

## Reproduce

Start a server from the corresponding source revision and set `DEPLOY_CONFIG` to the run's deployment file. For the 25-frame candidate, keep the recorded YAML next to `qwen3_omni_moe.yaml` so the base config resolves. Serve the pinned checkpoint on an allocated two-GPU pair.

```bash
vllm serve "$MODEL_PATH" --omni --host 127.0.0.1 --port 29826 \
  --served-model-name qwen3-baseline --deploy-config "$DEPLOY_CONFIG" \
  --enable-prompt-tokens-details --stage-init-timeout 1200 --init-timeout 1300
```

Run the common client from `9b4f65b2cb`, with the model and English SeedTTS dataset available locally. Set the scorer model locations if they differ from the benchmark defaults.

```bash
MODEL_PATH="$MODEL_PATH" SEED_TTS_ROOT="$SEED_TTS_ROOT" RESULT_DIR=result \
  SEED_TTS_SIM_EVAL=1 SEED_TTS_WER_SAVE_ITEMS=1 SEED_TTS_WER_SAVE_AUDIO_DIR=result/audio \
  bash benchmark.sh
```
