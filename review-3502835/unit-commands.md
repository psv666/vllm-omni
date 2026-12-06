# Unit-test commands and environment

Candidate `3502835e5fd4df5ab64c8fb6f0baac690624b291` includes upstream target `6793dedca04686cc093ba21f1c5f362df0ba08c9`. The CPU and CUDA environment used Linux x86-64, Python 3.12.13, vLLM 0.34.0, torch 2.14.0, Transformers 5.22.2, Triton 3.8.0 and pytest 9.1.0. The CPU suite used pytest-xdist 3.8.0 and execnet 2.1.2. Each run imported the source from its own checkout and used offline Hugging Face assets.

## CPU

```sh
python -m pytest -q tests/ -m 'core_model and cpu' -n 4 --dist loadgroup --junitxml=full-final.xml -ra

python -m pytest -q -ra \
  tests/config/test_omni_config.py tests/config/test_config_factory.py \
  tests/model_executor/models/qwen3_omni \
  tests/model_executor/stage_input_processors/test_qwen3_omni_chunk_ramp.py \
  tests/benchmarks/patch/test_patch.py \
  tests/model_executor/models/personaplex/test_mimi_cudagraph.py \
  -m 'not cuda and not npu' --junitxml=focused.xml
```

The focused set includes a kernel-format weight reload through vLLM's real in-place loader, default CUDA deployment resolution, ordinary and incremental capture failure injection, a zero-context continuation, and a usage-only SSE attempt followed by a successful retry.

The first full run and the focused run hid CUDA devices. The second full run had one scheduler-assigned NVIDIA L20X with 143771 MiB visible, plus hyperpyyaml 1.2.3, mistune 3.4.0, opencc-python-reimplemented 0.1.7, pyloudnorm 0.2.0, pytest-shard 0.1.2 and ruamel-yaml 0.19.1. Both full runs used `OMP_NUM_THREADS=2`.

```sh
python -m pytest -q tests/ -m 'core_model and cpu' -n 4 --dist loadgroup --junitxml=cpu-with-cuda.xml -ra
```

For each environment, the target revision reran files containing failures or errors. The comparison matches pytest node IDs, including parametrization, or the module for a collection error. Candidate-only failures were rerun separately. The per-node CSV files retain each outcome and the first diagnostic line. The JSON summary also lists modules that failed collection.

## CUDA

```sh
python -m pytest -q -ra tests/worker_v2/test_seeded_mtp_uniforms_cuda.py --junitxml=cuda.xml
```

The H100 readiness test starts the production model with no deployment or context-length override and reads the model card from the live API. The Ready pipeline already schedules its module in the two-H100 Qwen3-Omni job.

```sh
python -m pytest -v tests/e2e/online_serving/test_qwen3_omni.py::test_default_cuda_serves_full_thinker_context --run-level core_model
```

The two benchmark servers reported a 65,536-token context on L20X. The two-H100 80 GB command awaits hardware validation. ROCm hardware was unavailable for this revision.

## Ascend CI unit subset

The Qwen-related unit command from the Ascend Ready Platforms job ran in the A3 image `quay.io/ascend/vllm-omni:v0.34.0-a3` (`sha256:7e8df844b0227d26fc38a1a57bb7c03e3f984c5fa6c442ed5b426104bfd28cd4`). It selected CPU-marked tests in an aarch64 container with vLLM 0.34.0+empty, torch 2.10.0+cpu, torch-npu 2.10.0.post7, Transformers 5.19.0 and pytest 8.4.2. The source archive was prepared at `0bb771b850`; every source and test file consumed by this shard is identical at the candidate. No NPU compute devices were passed to this CPU unit shard.

```sh
python -m pytest -o addopts= -q -ra \
  tests/platforms/npu/test_qwen3_omni_model_state.py \
  tests/platforms/npu/test_npu_generation_v2.py \
  tests/platforms/npu/test_code2wav_graph_wrapper.py \
  -m 'core_model and cpu' --run-level core_model --junitxml=npu.xml
```
