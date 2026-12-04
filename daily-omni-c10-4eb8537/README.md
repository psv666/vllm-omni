# Daily-Omni text TTFT at concurrency 10

Two NVIDIA L20X GPUs served the same 100 Daily-Omni questions, in the same order, with video and audio inputs and streamed text output. The sample covers all 12 question-type and video-duration strata in proportion to their frequency. Each deployment had one fresh start and 10 warmup requests. Base uses the upstream default at `1aba81a886` and Head uses the throughput profile at `4eb853730c`. Both runs returned 100 text responses. All 100 answer pairs matched exactly. The [paired results](paired-ttft.csv) include both generated answers and their client TTFT for each sampled question.

| Client text TTFT | Base (ms) | Head (ms) | Change |
| --- | --- | --- | --- |
| MEAN | 4733.07 | 4281.43 | -9.5% |
| P50 | 4635.76 | 4322.30 | -6.8% |
| P90 | 5810.75 | 5362.88 | -7.7% |
| P95 | 6311.93 | 5647.02 | -10.5% |
| P99 | 7752.01 | 6083.31 | -21.5% |

| Video duration | Questions | Base mean (ms) | Head mean (ms) |
| --- | --- | --- | --- |
| 30s | 54 | 4535.86 | 3959.95 |
| 60s | 46 | 4964.57 | 4658.81 |

## Workload and clock

Daily-Omni snapshot `bf5a6ee4c829510b7a14869e3104efeafc330b07`, BF16 Qwen3-Omni-30B-A3B-Instruct snapshot `26291f793822fb6be9555850f06dfe95f2d7e695`. Both runs used the same physical L20X pair, software environment and Head benchmark client. The service was restarted between Base and Head. The client used the native Qwen Daily-Omni prompt and separate local video and audio files for each multiple-choice question, temperature 0, seed 42, output limit 256, unlimited offered request rate and a cap of 10 outstanding requests. The benchmark isolated warmup prefix-KV entries from the timed run and retained normal prefix reuse between timed requests. The 10 warmup requests are outside the reported 100. Before each start the selected media files were read into the host page cache.

TTFT is wall time from the client starting a request to observing its first generated text token. Each deployment contributes one run of 100 measurements. The P99 estimate is sensitive to the slowest requests. The comparison includes all differences between the two deployments.

During the measured windows, host CPU idle had a median of 92% in each run and maximum I/O wait was 0% in both.

## Sampling

The 1,197 questions make up six task types and two video durations. The largest-remainder method allocated 100 draws across those 12 strata, proportionally to the number of questions. Seed 42 selected questions without replacement within each stratum and shuffled their combined order once. The 93 distinct videos retain the dataset's natural repeat-video workload.

| Question type | Video duration | Population | Sample |
| --- | --- | --- | --- |
| AV Event Alignment | 30s | 132 | 11 |
| AV Event Alignment | 60s | 106 | 9 |
| Comparative | 30s | 71 | 6 |
| Comparative | 60s | 60 | 5 |
| Context understanding | 30s | 108 | 9 |
| Context understanding | 60s | 85 | 7 |
| Event Sequence | 30s | 154 | 13 |
| Event Sequence | 60s | 152 | 13 |
| Inference | 30s | 90 | 7 |
| Inference | 60s | 64 | 5 |
| Reasoning | 30s | 92 | 8 |
| Reasoning | 60s | 83 | 7 |

## Records

- [Sample indices, seed, source hash and quotas](manifest.json) and [sampling script](select_sample.py).
- [Results and timing provenance](summary.json) and [paired per-question timings](paired-ttft.csv).
- [Benchmark client command](benchmark.sh), [server command](run-arm.sh) and [campaign order and warmup](campaign.sh).
- [Result checks](verify.py), [host media-cache preparation](touch_media.py) and [aggregation](analyze.py).
- [Benchmark design reference](https://github.com/InferMatrixLab/InferRSI/blob/020708f4dbfc8bfee6a1bc930cd954cf5f56203b/src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/SKILL.md).

Both runtimes used Python 3.12.13, vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2 and Triton 3.8.0.
