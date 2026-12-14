# Archived experiments for PR 11121

This preserves earlier PR results for their original revisions. References to the current grid or validation in these excerpts refer to the December 7 runs or the original historical comparison. For the submitted head use the [December 14 matrix](matrix/README.md).

<details>
<summary>Historical one-frame grid selection and automatic launch, December 7</summary>

### One-frame experiments at 4755583

Fixed source **`4755583`**, BF16, FULL_AND_PIECEWISE, prefix cache=true, async Thinker, one API worker. A/B/C then C/B/A, two fresh starts per grid. A=36/11, B=17/11, C=36/7 prefill/decode buckets. C1=20 inputs, C16=320, C32/C64=1088; B covers C1/C16/C32 and C covers C32/C64. **12,240/12,240 timed requests complete**, with excluded warmup and fresh salts. Native profiling is separate; its client timings are excluded.

Round 1 uses physical 1/5/6; the entire second round and matched profiles use 0/1/2. Comparisons pair within each round. Both TP ranks captured the exact requested grids. Interrupted/preflight arms are retained and excluded in full. Two starts per grid do not establish restart stability.

![Paired grid changes](https://raw.githubusercontent.com/psv666/vllm-omni/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/paired-changes.png)

**Selected: prefill 17 / decode 11.** Shrinking prefill saves **21.1 / 24.0 s** startup and about **98–102 MiB/TP rank** in the capture HBM delta. C32 TTFT p95 falls **10.5% / 15.4%**. C1 p95 is **1.3–4.4 ms higher**; C16 changes direction (**+7.1% / −6.3%**). This is a capture-cost and latency tradeoff, not a universal latency win. C32 PIECEWISE padding rises **15.8% → 20.8%**; the denominator excludes eager fallback.

**Decode 7 remains an experiment.** Its TTFT tails are lower in both timed rounds. Complete-response mean is roughly flat in the first pair and better in the second; C64 p95 changes **+2.3% / −6.3%**. The separate FULL-replay NPU interval per actual decode token position is **5.890 → 6.439 ms at C32**, **5.619 → 5.962 ms at C64**. Batch distributions differ, so these are workload-weighted intervals, not a fixed-shape kernel comparison. The extra four buckets are used in **0.12% / 0.28%** of pure-decode replays at C32/C64. Seven buckets save only about **15–20 MiB/TP**, without a consistent complete-response or total-startup gain; retain the finer decode coverage for the default.

![Padding and native replay cost](https://raw.githubusercontent.com/psv666/vllm-omni/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/padding-decode-time.png)

Native timing covers the Thinker FULL replay interval on its current stream, including dependency waits; input preparation, sampling, mixed batches, audio stages and asynchronous post-replay parameter updates are outside it. TP dots are ranks of one profile start. Capture memory is a per-rank before/after HBM-free delta, including native graph pools, not an end-to-end peak.

[Full bucket counts, costs and per-start results](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/summary.json) · [Protocol](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/PROTOCOL.md) · [Offline visual report](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/report.html).

### Final automatic-default acceptance

Candidate **`d0a0cae809be8c088be4b71f3dda6984da709065`**, fresh automatic deployment selection, **no deploy-config or graph/cache/stage overrides**, same BF16 weights/input order/sampling/output budgets. Physical 0,2,7: Thinker TP2, audio stages on the third card. vLLM `62d4bc3c`, Ascend `19c063b5`, CANN 9.2.1, torch 2.10.0+cpu, torch_npu 2.10.0.post7, Python 3.12.13, Transformers 5.19.0. Default async Thinker and both actual capture grids are verified.

**2516/2516 timed requests complete with text, audio, STOP/DONE; no OOM.** Warmup, cache probes and representative streams are outside timing. Latencies start at HTTP send; client RTF is complete response time / generated audio duration, averaged per request.

| Concurrency / samples | Mean TTFT, ms | TTFT p95, ms | Mean TTFP, ms | TTFP p95, ms | Mean client RTF |
|---|---:|---:|---:|---:|---:|
| C1 / 20 | 65.7 | 72.2 | 151.6 | 159.0 | 0.761 |
| C16 / 320 | 114.4 | 244.4 | 399.4 | 693.8 | 1.406 |
| C32 / 1088 | 143.4 | 325.1 | 604.3 | 886.7 | 2.078 |
| C64 / 1088 | 189.7 | 808.2 | 989.9 | 1837.0 | 3.842 |

![Fresh selected-default performance](https://raw.githubusercontent.com/psv666/vllm-omni/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/final-default-performance.png)

This fresh launch validates the selected default's absolute behavior; it is not paired with a new main-branch baseline. Both the final cache miss/hit probe and **five actual received streams** pass integrity checks. Separate A/B/C representative streams at the exact measured source also retain real wire payloads, receipt times, packet PCM and final text/WAVs; STOP/DONE and exact packet-PCM reconstruction pass. Historical four-frame streams are retained separately and are not used to infer current cadence. [Current stream/configuration integrity](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/current-grid-streams.json) · [Final default record](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/final-default.json).

**December 7 one-frame full-corpus quality:** dense reference `4755583` versus the selected default, **1088/1088 outputs WER- and SIM-scored per arm**. Pinned Whisper-large-v3 FP32 and WavLM-base-plus, same official normalization/evaluator; only identical PCM/oracle pairs within this run share scoring. No historical scores are reused.

| Metric | Dense reference | Selected default | Paired candidate − reference, bootstrap 95% interval |
|---|---:|---:|---|
| WER | 3.434% | 3.377% | -0.056 pp [-0.429, +0.256] |
| SIM | 0.82238 | 0.82223 | -0.000153 [-0.000799, +0.000485] |

Both pass **WER ≤ 5%, SIM ≥ 0.75**, with zero unscored outputs. Intervals are conditional on these starts; no relative noninferiority margin was predefined and statistical equivalence is not established.

![Current full-corpus quality](https://raw.githubusercontent.com/psv666/vllm-omni/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/ablation/current-quality.png)

### Regression checks

- Shipped turn/duplex profiles resolve prefix caching to **true/false** in both final engine arguments and structured config. Explicit child NPU graph/cache overrides remain effective. Keeping the inherited NPU=true flag reproduces the duplex failure.
- The production `NPUOmniARModelRunner` cache factory creates two native streams with CUDA disabled in the test. Deleting its NPU factory override fails the eager-mode assertion. The old direct-controller test is removed.
- **777 affected L1 CPU tests pass** at `d0a0cae`, zero failures/errors/skips and zero native-call guard violations. **15 relevant static checks pass**, including mypy-3.10 and the exact pinned markdownlint CLI. This is not a full pre-commit bootstrap or a rerun of the broad host CPU lane.

[CPU/static checks and negative controls](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/summary.json) · [Validation commands and scope](https://github.com/psv666/vllm-omni/blob/6f905e1ae9f0a3b2b8af447cd2f3ff924c649089/ttft-evidence/review-followup-20261207/PROTOCOL.md).

</details>

<details>
<summary>Historical four-frame whole-PR results and earlier directed experiments</summary>

These records retain their exact historical revisions and workloads. They do not validate the current one-frame default or establish restart-stable audio-tail improvement.

The historical whole-PR comparison at **`2e4d25f` → `e939cc3`**, with a **four-frame initial codec chunk**, reduced mean TTFT by **63.2% / 70.3% / 68.9% at C1/C16/C32** in the selected replay. C32 p95 first-audio latency varied across starts:

| Historical pair | Base p95 TTFP | Head p95 TTFP |
|---|---:|---:|
| First pair | 1.446 s | 3.235 s |
| Dec 3 replay | 1.453 s | 1.145 s |
| Dec 4 repeat | 1.594 s | 1.402 s |

These pairs do not establish a consistent audio-tail improvement. The NPU default starts with one codec frame (`[1, 2, 4, 8, 16, 25]`). The December 7 grid experiments and acceptance above use that ramp; the historical percentage reductions do not measure the final rebased head.

## Test Plan

**Measured revisions:** base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` → head `e939cc38aeb89c85880831d9a1cb60b537bc0787`.

**Test-only follow-up:** `6c92457be880f33ff6c5f9f5341d436de4969764` fixes stale benchmark graph-mode assertions. The runtime/deployment trees are byte-identical to the measured head. The selected paired replay below uses the original frozen `e939cc3` runtime.

**Stack:** same three reserved Ascend 910B1 64-GiB cards, BF16 Instruct; Thinker TP2, Talker+Code2Wav on the third card. Python 3.12.13, torch 2.10.0+cpu, torch_npu 2.10.0.post7, Transformers 5.19.0, CANN 9.2.1; vLLM `62d4bc3c`, Ascend `19c063b5`.

Each revision uses its own **unmodified shipped default YAML**, automatic deployment selection and **one API worker**, without graph/cache/stage/scheduler overrides. Default async Thinker scheduling is verified. Base then head, one fresh process each, same disk compilation cache, newly captured device graphs. Identical ordered English SeedTTS inputs: C1=20, C16=320, C32=1088, with excluded warmup and fresh per-phase cache salts. No profiling, server hooks or bulk CPU tests during timing; external read-only CPU/device counters were collected. This whole-PR comparison does not isolate individual contributions or establish restart stability.

```bash
python -u -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
  --omni --host 127.0.0.1 --port 19075 \
  --served-model-name qwen3-omni-baseline \
  --stage-init-timeout 1200 --init-timeout 1800 \
  --enable-prompt-tokens-details
```

[Performance protocol and input hashes](https://github.com/psv666/vllm-omni/blob/986515726da830272b17bc1d9b121b25c8b8249b/ttft-evidence/default-replay-20261203/PROTOCOL.md) · [Earlier quality-evaluation protocol](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/PROTOCOL.md).

## Evidence

![Shipped-default comparison: TTFT, TTFP and client RTF](https://raw.githubusercontent.com/psv666/vllm-omni/986515726da830272b17bc1d9b121b25c8b8249b/ttft-evidence/default-replay-20261203/performance.png)

## Test Result

**Default-profile comparison at `e939cc3`, 2026-12-03 17:08–17:31 UTC+8.** All **2856 timed requests complete** with text, normal SSE termination and nonzero decodable audio. Latencies start at HTTP send; client RTF is complete response duration / generated audio duration, averaged per request.

| Concurrency / samples per revision | Mean TTFT, ms | TTFT p95, ms | Mean TTFP, ms | TTFP p95, ms | Mean client RTF |
|---|---:|---:|---:|---:|---:|
| C1 / 20 | 178.7 → 65.7 (−63.2%) | 184.2 → 71.1 | 433.1 → 325.9 | 451.4 → 332.8 | 0.813 → 0.769 |
| C16 / 320 | 314.4 → 93.5 (−70.3%) | 457.8 → 163.4 | 913.4 → 634.2 | 1197.1 → 810.0 | 1.473 → 1.355 |
| C32 / 1088 | 328.1 → 102.0 (−68.9%) | 517.3 → 168.7 | 1152.9 → 946.8 | 1453.5 → 1144.7 | 2.098 → 2.004 |

C32 request throughput is **4.179 → 4.377 req/s (+4.7%)**; audio throughput is **15.273 → 15.939 audio-seconds/wall-second (+4.4%)**. Startup-to-ready is **237.2 → 273.3 s**, with the same disk compilation cache.

Actual head cache hits: **0/20, 6/320, 12/1088** requests, totaling **0/768/1536 cached tokens**; base reports zero. C1's common prefix is 115 tokens, shorter than a 128-token block. An extra untimed repeated-input control after the timing matrix reports base **0/0**, head **0/128**, with all four text/audio responses complete. No forced-hit primer changes the main workload.

**Full C32 quality — earlier complete pair, same measured revisions; replay outputs were not rescored:** both revisions complete, WER-score and SIM-score **1088/1088** outputs. Pinned Whisper-large-v3 FP32 and WavLM-base-plus, identical repository evaluator and normalization; 2168 unique fresh scorings for 2176 outputs, with eight identical PCM/oracle pairs sharing computation within this run and no historical scores reused.

| Metric | Base | Head | Paired head − base, bootstrap 95% interval |
|---|---:|---:|---|
| WER | 3.696% | 3.417% | −0.279 percentage points [−0.921, +0.239] |
| SIM | 0.82243 | 0.82217 | −0.000258 [−0.001119, +0.000608] |

Both pass **WER ≤ 5%, SIM ≥ 0.75**. These intervals do not establish statistical equivalence; no relative noninferiority margin was predefined. On the same 12 input IDs with actual head cache hits, WER is 1.515% → 2.036% and SIM 0.82546 → 0.82193; this small descriptive subset is included in the full-corpus result.

![Full-corpus quality acceptance](https://raw.githubusercontent.com/psv666/vllm-omni/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/quality.png)

**Correctness / CPU coverage:** Full CPU selection at `e939cc3`: **49,423 selected**, **48,299 passed / 811 failed / 313 pytest-skipped outcomes (including xfail)**, zero unexecuted selected cases and zero final collection errors. Of the 811 failures, **808 same nodes also fail on base**; the three head-only failures are stale `PIECEWISE` assertions in the benchmark contract. Test-only follow-up `6c92457` fixes them; the full module passes **15/15**, with **11 static checks passed**. Original sweep counts are retained separately; the full sweep was not repeated after the test-only fix. Directly changed config/cache modules pass **694 + 3** CPU cases; NPU pipeline CPU modules pass **41** cases. **The full host CPU lane is not green**: unsupported platform/native-op and dependency limitations remain. Per-node failure groups, skip reasons, versions, commands and recovery interventions are linked below.

The earlier `mypy-3.10` dependency scan timed out and is not reported as passing.

The real NPU runner/cache-factory check passes miss, shared-prefix hit, overwrite-before-materialize, 12 staging reuses including four discards, and shutdown against eager BF16 references. Three generic native device-copy pytest cases pass on **910B1** (3.04 s). Their A3 tag does not provide A3 coverage. **CUDA/ROCm/A3 native jobs and maintainer disposition of unavailable coverage remain pending.** GitHub checks on the measured head are green; they do not substitute for these backend lanes.

[Performance aggregates](https://github.com/psv666/vllm-omni/blob/986515726da830272b17bc1d9b121b25c8b8249b/ttft-evidence/default-replay-20261203/summary.json) · [Offline visual report](https://github.com/psv666/vllm-omni/blob/986515726da830272b17bc1d9b121b25c8b8249b/ttft-evidence/default-replay-20261203/report.html) · [Earlier quality/backend records](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/summary.json) · [CPU results and skips](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/cpu-summary.json).

<details>
<summary>Earlier directed duplex configuration comparison</summary>

At `7775c0a`, identical runtime code, one API worker, default async scheduling; original versus new NPU graph/cache settings. ABBA, two starts per group on 3×910B1. Two repeated fixed English/Mandarin speech contents, **160 complete timed responses**, four VAD interruption/continuation probes passed. Explicit V2/session overlay. At that historical revision, the bundled NPU duplex profiles still selected unsupported V1 overrides. Current main consolidates them on V2; this historical table does not measure the current one-frame defaults. This directed test did not perform full audio-quality acceptance.

| Concurrent sessions | Mean TTFT, ms | Mean TTFP, ms | Mean client RTF |
|---|---:|---:|---:|
| 1 | 189.2 → 78.7 (−58.4%) | 464.5 → 366.7 (−21.1%) | 0.899 → 0.848 (−5.7%) |
| 4 | 262.5 → 97.2 (−63.0%) | 653.9 → 461.9 (−29.4%) | 1.054 → 0.944 (−10.5%) |
| 8 | 328.6 → 136.1 (−58.6%) | 806.3 → 579.6 (−28.1%) | 1.214 → 1.077 (−11.3%) |

![Directed duplex configuration comparison](https://raw.githubusercontent.com/psv666/vllm-omni/9b266e85685343a0791e6703417400a1197e9cb7/ttft-evidence/duplex-overview.png)

PCM and output durations differ, including within each configuration. No claim of audio-quality equivalence or isolated graph/cache/runtime gain. Historical Thinker graph-memory estimates: 0.12 → 1.13 GiB per TP card; startup 197 → 252 s, disk cache reused. [Aggregate records](https://github.com/psv666/vllm-omni/blob/9b266e85685343a0791e6703417400a1197e9cb7/ttft-evidence/duplex-config-comparison.json).

</details>

<details>
<summary>Historical non-duplex combination experiments</summary>

These archived runs use Omni `e5f80c9` plus an earlier runtime candidate, and precede later cleanup. The synchronous Thinker override was removed because isolated benefit was not established. They are not current-head validation.

| Historical configuration | C1 TTFT, ms | C16 TTFT, ms | C32 TTFT, ms | Starts |
|---|---:|---:|---:|---:|
| Original benchmark, 1 API worker | 180.6 | 323.4 | 372.1 | 3 |
| Graphs only, no runtime patch, 1 API worker | 67.0 | 114.7 | 137.9 | 1 |
| Graphs + synchronous Thinker + prefix-copy patch, 1 API worker | 65.6 | 83.3 | 90.5 | 1 |
| Full combination, synchronous Thinker, 2 API workers | 62.4 | 83.0 | 89.2 | 3 |

First/last rows are medians of three start-level means. Middle rows have different warmup/phase history; the third also changes scheduling. Adjacent differences do not isolate individual contributions. Historical full-combination quality: 3264 outputs, WER 3.20–3.34%, SIM 0.8223–0.8226, without an equivalence claim. [Archived methodology](https://github.com/psv666/vllm-omni/blob/912cbe0400ac8e810b7a98d6f2a1e904da5f47d4/ttft-evidence/SUMMARY.md) · [Combination records](https://github.com/psv666/vllm-omni/blob/421a7b4cef1a6feb9db82e70540810c30387f3cc/ttft-evidence/staged-combination.json).

</details>

</details>
