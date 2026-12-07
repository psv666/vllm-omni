# Qwen3-Omni review fixes

Revised commit `c0e9e8ceabf1e1d8be182e9727846c5b1e9dfcc1`. The earlier PR commit was `06903663b85e65cadaabd8bb370dca74e8d0e438`. The full CPU comparisons reuse the [target runs](../review-0690366/) at merge base `5652e9b0fc94d62315d604cf812d77dfa4c8a7a4`, with the same Python environment, four workers, offline model cache, and CUDA visibility for each pair. The PR was reviewed against upstream `e5383afbf37454bf3122c3096ea46c27c2dfcdfe`.

| Run | Passed | Failed | Errors | Skipped | Expected failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous head, regressions](red.csv.gz) | 2 | 4 | 0 | 0 | 0 |
| [Revised head, regressions](green.csv.gz) | 6 | 0 | 0 | 0 | 0 |
| [Revised head, affected CPU units](focused.csv.gz) | 2,448 | 0 | 0 | 2 | 0 |
| [Revised head, full CPU (CUDA hidden)](cpuhead.csv.gz) | 49,491 | 420 | 155 | 331 | 2 |
| [Target, full CPU (CUDA hidden)](cpubase.csv.gz) | 49,449 | 423 | 155 | 331 | 2 |
| [Revised head, isolated CPU rerun (CUDA hidden)](cpuretry.csv.gz) | 1 | 0 | 0 | 0 | 0 |
| [Revised head, full CPU (one L20X visible)](fullfinal.csv.gz) | 49,952 | 209 | 29 | 206 | 2 |
| [Target, full CPU (one L20X visible)](fullbase.csv.gz) | 49,914 | 208 | 29 | 206 | 2 |
| [Revised head, isolated CPU rerun (one L20X visible)](retry.csv.gz) | 1 | 0 | 0 | 0 | 0 |
| [Revised head, CUDA RNG on L20X](rngfinal.csv.gz) | 21 | 0 | 0 | 0 | 0 |
| [Revised head, L4 marker on L20X](gpu-L4.csv.gz) | 2,025 | 0 | 0 | 13 | 0 |
| [Revised head, H100 marker on L20X](gpu-H100.csv.gz) | 163 | 0 | 0 | 7 | 0 |
| [Default-deployment Ready test on two L20X](ready.csv.gz) | 1 | 0 | 0 | 0 | 0 |
| [Revised head, Ascend Ready Qwen CPU selection](npu.csv.gz) | 41 | 0 | 0 | 0 | 0 |

Revised head, full CPU (CUDA hidden) had 574 failed or errored nodes in common with the target and 1 additional failed or errored nodes. [Isolated rerun](cpuretry.csv.gz): 1 passed.

Revised head, full CPU (one L20X visible) had 237 failed or errored nodes in common with the target and 1 additional failed or errored nodes. [Isolated rerun](retry.csv.gz): 1 passed.

## Four regressions

The previous commit failed four of the six focused cases with the revised tests applied. The kernel reload and producer packet-size controls passed before and after the fix.

- The same Thinker row returned a cached projection of four after the worker zeroed the Talker projection weights. The revised reset clears the cache, and the repeated lookup agrees with direct projection.
- A top-level 16 MiB cache budget resolved to 300 MiB on CUDA. The revised overlay resolves to 16 MiB and honors the CUDA-level `[1, 25]` ramp, direct first frame and zero state slots.
- The producer emitted 25-frame packets with a null initial width, while constructing the stateful decoder raised `TypeError`. Both now use a steady width of 25.
- A scheduler admitting only one row captured 12 incremental graph shapes from the old settings. The revised test records just the first four-frame and subsequent 25-frame shapes for one row. The shape test runs real warmup planning with CUDA capture primitives replaced on CPU.

## Commands and environments

x86-64, Python 3.12.13, vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, pytest 9.1.0. The CUDA unit selections also had the repository’s pinned `step-audio2==1.0.0` and matching OpenTelemetry FastAPI instrumentation 0.66b2. Hardware-specific markers describe the selected tests. The local device reports NVIDIA L20X, 143771 MiB. CSVs list each node and its skip or failure reason. Optional dependencies such as Ray and offline fixtures accounted for some target-suite failures; the [machine-readable summary](results.json) includes collection diagnostics.

```sh
python -m pytest -q -ra tests/ -m 'core_model and cpu' -n 4 --dist loadgroup
python -m pytest -q -ra tests/config/test_config_factory.py tests/config/test_omni_config.py \
    tests/model_executor/models/qwen3_omni \
    tests/model_executor/stage_input_processors/test_qwen3_omni_first_token_handoff.py \
    tests/model_executor/stage_input_processors/test_qwen3_omni_chunk_ramp.py \
    tests/benchmarks/patch/test_patch.py tests/benchmarks/metrics/test_metrics.py \
    -m 'not cuda and not npu' -n 4 --dist loadgroup
python -m pytest -q -ra tests/worker_v2/test_seeded_mtp_uniforms_cuda.py
for marker in L4 H100; do
    python -m pytest -q -ra tests/engine tests/model_executor tests/worker_v2 tests/worker \
        -m "core_model and cuda and $marker" --run-level core_model --continue-on-collection-errors
done
python -m pytest -q -ra 'tests/e2e/online_serving/test_qwen3_omni.py::test_default_cuda_serves_full_thinker_context[production]' --run-level core_model
```

The focused suite skipped a fixture requiring a Hugging Face config and a backend without cache-salt support. [Applicable pre-commit hooks](hooks.log) and `python -m mkdocs build --strict` passed. The following Qwen CPU selection ran on aarch64 in `quay.io/ascend/vllm-omni:v0.34.0-a3`, with vLLM 0.34.0, PyTorch 2.10.0+cpu, torch-npu 2.10.0.post7 and pytest 8.4.2.

```sh
python -m pytest -o addopts= -q -ra tests/platforms/npu/test_qwen3_omni_model_state.py \
    tests/platforms/npu/test_npu_generation_forward_context.py \
    tests/platforms/npu/test_code2wav_graph_wrapper.py -m 'core_model and cpu' --run-level core_model
```

The upstream two-H100 80 GB Ready result awaits a maintainer-triggered job. No new end-to-end throughput or TTFT comparison was recorded for these review fixes.
