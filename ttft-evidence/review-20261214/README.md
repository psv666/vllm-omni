# Qwen3-Omni Ascend review evidence for PR #11121

[December 14 paired comparison and ablations](matrix/README.md) · [Stage, playback, quality and performance tables](matrix/RESULTS.md) · [Actual candidate text](matrix/streams/1D/cold/result.json) · [Generated WAV](matrix/streams/1D/cold/final.wav) · [SSE](matrix/streams/1D/cold/received-sse.jsonl) · [Base recording](matrix/streams/1A/cold/)

The December 14 matrix covers two fresh starts per arm with 342 timed requests per start. All 2,736 timed outputs completed. None met the immediate-playback 100 ms budget. See [raw rows, per-arm YAML, matched quality scores, 40 wire captures and reproduction scripts](matrix/). The aggregate tables keep each start separate. The unmodified 0.35 stack failed on the base before measurement. The matrix protocol records both dependency adjustments.

## Archived comparisons

This supplement makes the per-request measurements and representative outputs behind the earlier tables available for inspection. The recordings are **model-generated** by Qwen/Qwen3-Omni-30B-A3B-Instruct (BF16, Ethan). Original dataset audio, full prompt lists and machine logs are excluded.

- [One-frame selected default, actual text and request](archive/streams/selected/cold/result.json) · [generated WAV](archive/streams/selected/cold/final.wav) · [wire SSE with receive times](archive/streams/selected/cold/received-sse.jsonl)
- [Dense grid](archive/streams/grid/dense/) · [sparse prefill](archive/streams/grid/sparse-prefill/) · [sparse decode](archive/streams/grid/sparse-decode/)
- [Four-frame base](archive/streams/four-frame-base/cold/) · [four-frame head](archive/streams/four-frame-head/cold/)
- [All 18 recordings, continuity results and matching OmniTiming lines](archive/streams.json)

Each capture directory contains the request, exact returned text, decoded packet WAVs, final WAV, wire data and packet metadata. Each stream ended with stop and DONE. All 96 packets reproduce the corresponding final PCM without loss. The helper in vllm_omni/benchmarks/audio_continuity.py models immediate playback at the first audio packet. **0 of 18** integrity captures met the 100 ms underrun budget. The selected default had 542 ms maximum deficit on the cold sample and 1,204–1,369 ms across four overlapping samples. These probes wrote packets during receipt. They are separate from timed blocks and cannot establish a throughput or continuity regression. Stage times overlap. Rounded transfer fields cannot isolate scheduling gaps.

## Which runs can be compared

| Files | Revisions and scope | Timed requests | Quality |
| --- | --- | ---: | --- |
| [One-frame cohorts](archive/groups.json) | Six grid starts at 4755583, followed by a separate automatic launch at d0a0cae | 12,240 + 2,516 | [1,088 pairs](archive/quality.jsonl) from timing-1-dense and final-default at C32 |
| [Historical four-frame cohorts](four-frame/groups.json) | 2e4d25f and e939cc3 in three separate paired runs (first, replay, repeat) | 8,568 | [1,088 pairs](four-frame/quality.jsonl) from the first run only |

Each group label identifies a JSONL file next to groups.json. Rows are in input order within concurrency. Join quality rows by arm, position, input hash and PCM hash. Input hashes identify the SeedTTS English record ID. Returned text hashes and exact-text checks accompany the numeric records. User messages and actual returned text are included in the representative streams. All timing values are seconds except dimensionless client RTF. Quality WER is a fraction. For each grid variant use only the concurrency cells measured in that round. Never pool different starts, ramps, roles or hardware placements into one distribution.

The historical four-frame SSEs are separate two-card correctness probes. The timed pairs used three 910B1 cards. See [four-frame configuration](../review-followup-20261207/streaming-correctness.json), [historical protocol](../default-replay-20261203/PROTOCOL.md), [one-frame protocol](../review-followup-20261207/ablation/PROTOCOL.md) and [quality protocol](../review-followup-20261207/ablation/current-quality.json). The new files supplement the original aggregate-only releases.

## Candidate tests

Candidate c39caa994083cade8fab3a56849ff8ee76c8f64d, comparison base 2b4804e06cab6518579d5a841563ccf7d68b850f. [CPU cases](cpu.json), [device cases](npu.json), [native cache checks](native-cache.json) and [static checks](static.json). The candidate changes tests only relative to 26bd538a. Device tests, cache probe and CPU/static checks all ran at c39caa99.

The 927 selected CPU cases ran with a native-call guard. The device checks ran on one reserved Ascend 910B1. The A3 selector is the repository scheduling label. The run used Python 3.12.13, CANN 9.2.1, vLLM 4cc0dd4c, vLLM-Ascend e194c390, torch 2.14.0+cpu and torch_npu 2.14.0. CUDA, ROCm, A3 and the broad CPU lane were outside this targeted rerun.

From the candidate checkout with the corresponding vLLM and Ascend dependencies and pytest plugins installed, use the following commands. Device commands on this shared host require an NPU reservation.

```bash
python -m pytest -q tests/core/test_prefix_cache_device_copy.py
python -m pytest -q -m 'core_model and cpu' --run-level core_model \
  tests/config/test_config_factory.py tests/platforms/npu/test_npu_prefix_cache_wiring.py \
  tests/platforms/npu/test_qwen3_omni_model_state.py tests/platforms/npu/test_npu_moe_comm_context.py \
  tests/core/test_prefix_cache_runner_mixin.py tests/core/test_prefix_cache_device_copy.py \
  tests/worker_v2/test_prefix_cache.py tests/benchmarks/test_qwen3_dataset_contract.py \
  tests/model_executor/stage_input_processors/test_qwen3_omni_chunk_ramp.py \
  tests/model_executor/stage_input_processors/test_qwen3_omni_first_token_handoff.py \
  tests/model_executor/models/qwen3_omni/test_qwen3_omni_codec_stream.py
npu status
npu run --wait 5m --gpus 1 --timeout 7m -n "PR11121 snapshot tests" -- \
  python -m pytest -q tests/platforms/npu/test_npu_device_copy.py \
  -m 'core_model and npu and A3 and omni' --run-level core_model
```

## Offline verification

From this evidence checkout, run `python3 ttft-evidence/review-20261214/verify.py` with Python 3.10 or later. The standard-library verifier checks file hashes, per-block TTFT means, quality joins and means, SSE text and termination, decoded PCM, packet timestamps, continuity and request IDs against stage traces. It never contacts the server or uses an accelerator.

The [standalone native check](check_cache.py) uses the clean product checkout for the implementation and the existing fake scheduler fixtures. From that checkout, set EVIDENCE to the absolute path of this directory and run the following with the same dependencies. A separate cache-result.json is written next to the script.

```bash
npu status
npu run --wait 5m --gpus 1 --timeout 7m -n "PR11121 BF16 cache check" -- \
  env REVIEW_SOURCE="$PWD" PYTHONPATH="$PWD:$PYTHONPATH" python "$EVIDENCE/check_cache.py"
```
