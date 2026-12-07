# Consolidated Qwen3-Omni configuration and NPU factory regression checks

Candidate `d0a0cae809be8c088be4b71f3dda6984da709065`, target `5d98274eec3b46f88468e5a7a0fba641966f71dc`, comparison merge base `e5383afbf37454bf3122c3096ea46c27c2dfcdfe`.

The shipped turn and duplex profiles must resolve Thinker prefix caching to true and false respectively on NPU. The platform section must not overwrite the duplex opt-out. Explicit child NPU overrides remain effective. The factory regression calls the production `NPUOmniARModelRunner` used by the worker, uses simple backend test doubles, disables CUDA availability and requires two NPU streams. Removing the platform factory must fail that test.

The affected L1 CPU selection completed in **27.741 seconds**: **777 passed**, no failures, errors or skipped outcomes. A host guard denied native NPU initialization during these CPU tests. Optional Ascend Python dependencies are required for runner imports; the factory case skips without `vllm_ascend`. This is CPU mock/contract coverage, not device execution.

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_TARGET_DEVICE=cpu VLLM_OMNI_TARGET_DEVICE=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo
python -m pytest -q \
  tests/config/test_config_factory.py \
  tests/platforms/npu/test_npu_prefix_cache_wiring.py \
  tests/platforms/npu/test_qwen3_omni_model_state.py \
  tests/platforms/npu/test_npu_moe_comm_context.py \
  tests/core/test_prefix_cache_runner_mixin.py \
  tests/core/test_prefix_cache_device_copy.py \
  tests/benchmarks/test_qwen3_dataset_contract.py \
  -m 'core_model and cpu' --run-level=core_model
```

For a CI-style invocation, use the same modules and marks with `pytest -sv`; the CI-level and hardware marks are the repository's standard L1 CPU selection. The local host additionally loaded its native-call guard. This command does not request or allocate an NPU.

Relevant pre-commit hooks pass, including mypy-3.10. The markdownlint pre-commit Node environment download timed out; the exact pinned markdownlint-cli2 0.23.2 was run directly with Node 24 against all changed documents and reported zero issues. The unrelated actionlint environment could not build with the host Go1.17, and no workflow files are in this PR diff.

The broad host CPU sweep and native CUDA/ROCm/A3 coverage were not rerun. The density ablations, native profiles and automatic selected-default inference have completed; the separate current-ramp quality acceptance has completed. Regression checks do not establish performance benefit. Raw dataset/audio and the full local harness remain private.

## Actual received streaming supplement

A separately labelled correctness run at historical base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` and head `e939cc38aeb89c85880831d9a1cb60b537bc0787` retained real SSE wire payloads and receipt timestamps, individual normalized PCM packets, final text and final WAVs. One short English input was sent cold, then repeated four times concurrently, with identical request content, sampling and output budgets. Both revisions produced five complete responses, four packets each, with STOP and DONE; concatenating each response's actual packet PCM reproduced its saved final WAV exactly. Base cached tokens were 0/0/0/0/0; head was 0/128/128/128/128.

Both sides used the same reserved physical 1/6 cards, BF16 and Thinker TP2. For this representative correctness check, audio stages were colocated on relative device 1. Identical explicit memory budgets were .58/.17/.12 for Thinker/Talker/Code2Wav and Thinker/Talker context capacities were 8192; these inputs and complete outputs fit without clipping. Original per-revision cache/graph values and four-frame codec start were retained; effective engine values are recorded in streaming-correctness.json.

This is not a rerun of the historical three-card performance or quality experiment. Its client receipt timestamps do not support comparative latency claims or establish the historical table's packet cadence. It also does not validate the current one-frame ramp. Raw prompts, SSE payloads, transcripts and audio stay local; this attachment publishes configuration identity, integrity hashes, packet/frame counts and completion checks only.

The final candidate reduces only the prefill grid from 36 to 17 buckets, with decode retained at 11. Factory/test Python is unchanged from the refreshed 38800c2 check; its losing-override negative control remains applicable. Full current-ramp quality and native acceptance are reported separately in ablation/.
