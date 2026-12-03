# Default-profile acceptance protocol

Compare base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` and head `e939cc38aeb89c85880831d9a1cb60b537bc0787` on the same held three Ascend 910B1 64-GiB cards, BF16 Instruct, one API worker. Each revision uses its own unmodified shipped `vllm_omni/deploy/qwen3_omni_moe.yaml`, selected automatically. Run base first, then head, one fresh server process per revision. Reuse the same disk compilation cache; device graphs are captured anew. This pair measures the whole PR and does not isolate individual contributions or estimate restart variability.

## Launch

Use the same Python/dependency environment with the selected revision first on `PYTHONPATH`. Common settings: `OMP_NUM_THREADS=8`, `VLLM_OMNI_TARGET_DEVICE=npu`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HF_HUB_OFFLINE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`, the same `VLLM_CACHE_ROOT`, and a short task-local `TMPDIR`. Run all device work under a `npu run --gpus 3` reservation. Do not overwrite the visibility variable supplied by the reservation.

```bash
python -u -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
  --omni --host 127.0.0.1 --port 19075 \
  --served-model-name qwen3-omni-baseline \
  --stage-init-timeout 1200 --init-timeout 1800 \
  --enable-prompt-tokens-details
```

No deployment, stage, scheduler, graph, cache or API-worker-count override. Record the API listener owner and verify a single API process. Verify BF16 and the async Thinker scheduler from server logs, and save after-capture device memory.

## Workload

English SeedTTS, closed-loop load in order C1, C16, C32. Both revisions receive the identical ordered rows. Exclude max(8, C) warmup requests per phase, using the same samples and a salt distinct from timing. Each timed phase uses a fresh salt shared by both revisions, allowing natural reuse of the common system prefix without a forced-hit primer. Verify at least one real miss per phase and no cached tokens on base. Record actual head hits, including a valid zero-hit phase; the natural corpus is not forced to reuse a full cache block. Save actual per-request cached-token usage and aggregate hit fractions.

| Concurrency | Timed requests per revision | Input-file SHA-256 |
|---|---:|---|
| 1 | 20 | `4b16507e80b09cb432957948b7641eae251159ffb54f3587298132a6db496db7` |
| 16 | 320 | `180f062bbf484f59b2ce6964940bcf48455f1729311db9f949643ed7615c4c08` |
| 32 | 1088 | `f2dcd6388882d5a5d61235bda81bd31d268354817f9e909936a50e4c0ab5dae2` |

Total timed requests: 2856. Warmup is excluded. Same system prompt and text, text+audio modalities, WAV, Ethan voice, temperature 0, seed 42, max_tokens 2048. Require first text/audio, normal stop, SSE DONE and nonzero decodable mono PCM. Artifact serialization happens after the timed block. Raw prompts/audio are retained locally and not attached publicly.

- TTFT: HTTP send to first nonempty text.
- TTFP: HTTP send to first nonempty audio packet.
- Client RTF: full response duration / generated audio duration, averaged per request; lower is better.
- Request throughput: successful requests / timed-block wall time.
- Audio throughput: sum of generated audio seconds / timed-block wall time; higher is better. It is not the mean client RTF's reciprocal under concurrency.
- Report mean/p95 TTFT and TTFP, mean client RTF, both throughput measures, completed/failed counts and actual cache usage.

No bulk CPU tests, profiling or per-request server hooks run during the inference timing windows. After C32 timing ends, an additional untimed exact-input pair (C1 row6, actual prompt length148) records real miss/hit behavior at the128-token block size. This control does not change the timed corpus.

Two incomplete attempts were retained and excluded: one availability probe rejected TIME_WAIT before any head start; one incorrectly required natural cache hits after head C1 had completed. Both harness issues were fixed before the final complete pair.

## Quality

Score all 1088 timed C32 outputs for each revision. Use the same evaluator source and pinned checkpoints, FP32 mono audio resampled to 16 kHz using SciPy FFT resampling. English Whisper-large-v3 transcription, repository official punctuation/case normalization and WER, and cosine similarity between normalized mean WavLM-base-plus embeddings. Existing task gates: mean WER <= 0.05 and mean SIM >= 0.75. Report completed, WER-scored and SIM-scored counts separately.

Checkpoint revisions:

- `openai/whisper-large-v3`: `06f233fe06e710322aca913c1bc4249a0d71fce1`.
- `microsoft/wavlm-base-plus`: `4c66d4806a428f2e922ccfa1a962776e232d487b`.

Execute the local scoring dispatcher with `python run_quality.py --workers 3`; it starts `python score_quality.py --shard N --shards 3` for relative devices 0/1/2. Set `SEED_TTS_EVAL_DEVICE` and `SEED_TTS_SIM_DEVICE` to each worker's relative NPU, both model-path variables to the pinned local checkpoints, and `SEED_TTS_UTMOS_EVAL=0`. The workers call these public repository functions:

```python
hypothesis = evaluator._transcribe_en_f32_16k(waveform)
wer, _, _ = evaluator.process_one_official(hypothesis, target_text, "en")
reference = evaluator._wavlm_mean_embedding_f32_16k(reference_waveform)
predicted = evaluator._wavlm_mean_embedding_f32_16k(waveform)
sim = float(numpy.dot(reference, predicted))
```

Score fresh outputs only. Identical PCM/sample-rate, target/reference content and oracle identities may share computation within this run; older scores are not reused. Reject empty ASR or invalid embeddings. Pair by input ID and report head-minus-base means and 20,000-resample percentile bootstrap 95% intervals with seed 42. These are corpus intervals; no relative noninferiority margin or equivalence claim is introduced.

The full local client/scorer harness and raw datasets/audio are not public attachments. The commands and metric contract above describe the executed local harness; evaluator implementation is in `vllm_omni/benchmarks/data_modules/seed_tts_eval.py` at the measured head.

## CPU and backend validation

Run the complete file-disjoint `pytest -sv tests/ -m 'core_model and cpu' --run-level=core_model` selection, retaining collection errors and all outcomes. No historical V1-failure deselection. The host-only validation guard blocks native NPU work; it is not device-kernel coverage. Recover interrupted modules in fresh processes and check that every selected node has a result. Compare failures on clean base and head in the same final CPU-only environment, with short task-local temporary paths and `GLOO_SOCKET_IFNAME=lo`. An incomplete failure-audit attempt using automatic interface selection is retained separately: a same-test fresh-process probe took 123.21 seconds total versus 29.28 seconds with loopback (8.01 seconds inside pytest). This CPU transport change happens after the NPU performance/quality windows. Report skips, remaining collection errors, instrumentation/cleanup interventions and unavailable hardware explicitly.

Run actual prefix-cache miss/hit, buffer overwrite/reuse, discard and shutdown checks against the eager reference under reservation, through the real NPU runner's cache factory. Run the three generic `tests/platforms/npu/test_npu_device_copy.py` cases on 910B1. Their A3 pipeline tag does not make this an A3 result. CUDA/ROCm/A3 hardware jobs and their maintainer disposition remain separate coverage items.
