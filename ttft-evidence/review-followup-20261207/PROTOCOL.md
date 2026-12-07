# Consolidated Qwen3-Omni configuration and NPU factory regression checks

Candidate `e2555c27cee88134480d59758f193b662bc5ebe6`, target / merge base `e5383afbf37454bf3122c3096ea46c27c2dfcdfe`.

The shipped turn and duplex profiles must resolve Thinker prefix caching to true and false respectively on NPU. The platform section must not overwrite the duplex opt-out. Explicit child NPU overrides remain effective. The factory regression calls the production `NPUOmniARModelRunner` used by the worker, mocks the backend, disables CUDA availability and requires two NPU streams. Removing the platform factory must fail that test.

The affected L1 CPU selection completed: **777 passed**, no failures, errors or skipped outcomes. A host guard denied native NPU initialization during these CPU tests. Optional Ascend Python dependencies are required for runner imports; the factory case skips without `vllm_ascend`. This is CPU mock/contract coverage, not device execution.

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

Relevant pre-commit hooks pass, including mypy-3.10. The markdownlint pre-commit Node environment download timed out; the exact pinned markdownlint-cli2 0.23.2 was run directly with Node 24 against both changed documents and reported zero issues. The unrelated actionlint environment could not build with the host Go1.17, and no workflow files are in this PR diff.

The broad host CPU sweep and native CUDA/ROCm/A3 coverage were not rerun. The requested density ablations and final current-ramp quality acceptance remain pending shared-machine capacity; no isolated density benefit is asserted by these regression checks. Raw dataset/audio and the full local harness remain private.
