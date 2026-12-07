# Qwen3-Omni review validation

Candidate `06903663b85e65cadaabd8bb370dca74e8d0e438`, target and merge base `5652e9b0fc94d62315d604cf812d77dfa4c8a7a4`. The full CPU runs select `core_model and cpu` from the entire tests directory. The table records CUDA visibility for each run. L20X devices report 143771 MiB. The per-test CSVs include all recorded outcomes with the first diagnostic line or skip reason. The counts include collection errors.

| Run | Passed | Failed | Errors | Skipped | Expected failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Candidate, one L20X visible](fullfinal.csv.gz) | 49,948 | 208 | 29 | 206 | 2 |
| [Target, one L20X visible](fullbase.csv.gz) | 49,914 | 208 | 29 | 206 | 2 |
| [Candidate, CUDA hidden](cpuhead.csv.gz) | 49,485 | 423 | 155 | 329 | 2 |
| [Target, CUDA hidden](cpubase.csv.gz) | 49,449 | 423 | 155 | 331 | 2 |
| [Focused CPU](focused.csv.gz) | 2,443 | 0 | 0 | 2 | 0 |
| [CUDA RNG](rngfinal.csv.gz) | 21 | 0 | 0 | 0 | 0 |
| [gpu-L4 unit selection on L20X](gpu-L4.csv.gz) | 2,004 | 4 | 0 | 31 | 0 |
| [gpu-H100 unit selection on L20X](gpu-H100.csv.gz) | 163 | 0 | 0 | 8 | 0 |
| [Ascend Qwen CPU subset](npu.csv.gz) | 41 | 0 | 0 | 0 | 0 |

**One L20X visible.** 237 candidate nodes failed or errored. 237 also failed or errored on the target.

**CUDA hidden.** 578 candidate nodes failed or errored. 574 also failed or errored on the target. [2 candidate-only node(s) passed in isolation](cpuretry.csv.gz). Candidate-only results: `tests/model_executor/models/minicpmo_4_5/test_minicpmo_duplex_sampling.py::test_thinker_decode_reuses_deferred_samples_without_device_ledger_reads[cuda]` (skipped), `tests/model_executor/models/minicpmo_4_5/test_minicpmo_duplex_sampling.py::test_thinker_histories_and_rng_follow_requests_across_reorder_and_slot_reuse[cuda]` (skipped). All four passed on both revisions with one L20X visible. The two isolated skips report CUDA required.

**CUDA L4 selection on L20X.** 4 failures or errors. 4 also failed or errored in the [target rerun](base-L4.csv.gz).

The four L4 failures in MiniCPM-o 4.5 required the optional `cosyvoice2` module. After installing the repository-pinned `step-audio2==1.0.0`, the [supplemental cosy-final run](cosy-final.csv.gz) recorded 4 passed. It used the original marker and the four failing node IDs.

The four L4 failures in MiniCPM-o 4.5 required the optional `cosyvoice2` module. After installing the repository-pinned `step-audio2==1.0.0`, the [supplemental cosy-base run](cosy-base.csv.gz) recorded 4 passed. It used the original marker and the four failing node IDs.

The [supplemental tracing-final run](tracing-final.csv.gz) ran `python -m pytest -q -ra tests/engine/test_tracing.py -m 'core_model and cpu'` with CUDA hidden and the instrumentation dependency installed. Results: 37 passed.

The [supplemental tracing-base run](tracing-base.csv.gz) ran `python -m pytest -q -ra tests/engine/test_tracing.py -m 'core_model and cpu'` with CUDA hidden and the instrumentation dependency installed. Results: 37 passed.

## Commands and environments

The x86-64 runs used Python 3.12.13, vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, Triton 3.8.0, pytest 9.1.0 and pytest-xdist 3.8.0. Hugging Face ran offline. Each full CPU run used the same test dependencies and four workers. Case matching preserves pytest parameters and compares collection errors by module.

```sh
python -m pytest -q -ra tests/ -m 'core_model and cpu' -n 4 --dist loadgroup
python -m pytest -q -ra tests/config/test_config_factory.py tests/config/test_omni_config.py \
    tests/model_executor/models/qwen3_omni \
    tests/model_executor/stage_input_processors/test_qwen3_omni_first_token_handoff.py \
    tests/model_executor/stage_input_processors/test_qwen3_omni_chunk_ramp.py \
    tests/benchmarks/patch/test_patch.py tests/benchmarks/metrics/test_metrics.py \
    -m 'not cuda and not npu' -n 4 --dist loadgroup
python -m pytest -q -ra tests/worker_v2/test_seeded_mtp_uniforms_cuda.py
for sku in L4 H100; do
    python -m pytest -q -ra --continue-on-collection-errors tests/engine/ tests/model_executor/ tests/worker_v2/ tests/worker/ \
        -m "core_model and cuda and $sku" --run-level core_model
done
```

The CUDA shard runs used an additional isolated install of the FastAPI OpenTelemetry instrumentation (0.66b2). The two SKU markers select the repository’s CUDA unit cases. Physical L4 and H100 devices were unavailable for this local campaign. The targeted CPU subset skipped a pipeline fixture requiring a Hugging Face config and a backend without `cache_salt` support. All applicable [pre-commit hooks](hooks.log) passed. The [summary JSON](results.json) includes individual collection failures. ROCm, MUSA and XPU runtime jobs require their respective hardware and software stacks. The CPU config tests exercised their deployment resolution.

The Ascend Ready Qwen CPU unit selection ran in `quay.io/ascend/vllm-omni:v0.34.0-a3` (image ID `sha256:7e8df844b0227d26fc38a1a57bb7c03e3f984c5fa6c442ed5b426104bfd28cd4`) on aarch64 with vLLM 0.34.0+empty, PyTorch 2.10.0+cpu, torch-npu 2.10.0.post7 and pytest 8.4.2. This job exercises CPU code.

```sh
python -m pytest -o addopts= -q -ra tests/platforms/npu/test_qwen3_omni_model_state.py \
    tests/platforms/npu/test_npu_generation_forward_context.py \
    tests/platforms/npu/test_code2wav_graph_wrapper.py -m 'core_model and cpu' --run-level core_model
```

## Default startup

The default server advertised 65,536 tokens with two NVIDIA L20X GPUs. [Model card](model-card.json). A [text and audio request](smoke-request.json) returned text and a 1-channel WAV with 10,965 frames at 24,000 Hz. [Response summary](smoke.json) · [Audio](smoke.wav).

The Ready job includes `tests/e2e/online_serving/test_qwen3_omni.py::test_default_cuda_serves_full_thinker_context` for two 80 GB H100s. Its hardware result is pending.

## Regression evidence

- Warming a Talker projection, updating only the Thinker embedding through vLLM's in-place loader and repeating the same token reproduced a stale projection at `9090c58776` with weight transfer disabled. The new test covers both ordinary stage-local reloads and producers configured for weight transfer.
- The codec test warms slot history and Snake activation buffers, reloads a kernel-format parameter, and compares the next request's waveform with an independent decoder initialized with the updated weights.
- The benchmark test exports `[null, null, 0.4]` for three requests in order: successful text only, failed with a provisional timing, successful with a 0.4-second first audio packet. Existing aggregate tests exercise explicit zero timings in duplex.

## CPU cost of the revised cache key

The median sampled decode handoff took 8.83 µs on the reviewed commit `3502835e5f` and 16.16 µs on `06903663b8` (+7.32 µs per row using unrounded medians). The measured function covers payload construction for one 2,048-element BF16 CPU embedding with projection caching enabled. The measurement ends before IPC and Talker execution. No end-to-end performance run was repeated on the revised commit.

Both revisions used the same candidate-side fixture and 256 deterministic inputs. Four fresh Python processes ran in reviewed/candidate/candidate/reviewed order, pinned to CPU 61 on an Intel Xeon Platinum 8480C. Each process discarded two warmup blocks, then recorded ten blocks of 3,072 handoffs. The figures compare the medians of the 20 block means on each revision. With the test environment above, run the following command from each revision in the recorded order. Set `FIXTURE` to the candidate’s `tests/model_executor/stage_input_processors/test_qwen3_omni_first_token_handoff.py` and `BENCH` to the [harness](handoff-bench.py). [Raw timings](handoff-times.jsonl).

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$PWD" taskset -c 61 python "$BENCH" "$FIXTURE"
```
