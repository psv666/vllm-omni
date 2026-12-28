# Qwen3-Omni residual prediction measurements for PR 13096

The serving comparison and the diagnostic ablation answer separate questions. The first measures the unmodified servers. The second isolates the sampler and projection changes and records the actual predictor outputs. Keep the timing populations separate.

## Recompute

Use Python 3.10 or later. The verification commands use the standard library.

```sh
python verify.py
python paired.py
# With the separate generated speech directory available
python verify.py ../media
```

The per-request JSON files use seconds. The ID is the one-based position in the fixed test order. The text-match flag compares the returned text with the stripped target. The SHA-256 digest covers the decoded 24 kHz, mono, signed 16-bit PCM bytes. Files omit prompt text, speaker names, request IDs and reference audio. The replay client reconstructs the order from hashes of dataset keys in a local SeedTTS English installation with 1,088 records. The original selection used seed 1221 and eight examples per length quartile. The four disjoint warmups are listed separately.

- `serving` contains the three 32-request rounds on GPUs 4 and 5 and the earlier two 1,088-request rounds per load on GPUs 5 and 6. High-load files retain measured arrays and summary fields, with start times relative to the first request. Their source digests refer to the original benchmark JSON files. S-ref is the anonymized single-request reference only.
- `profile-035` contains earlier kernel-only Chrome traces on vLLM 0.35.0 from revision `85cfe66c2827bf84fafb3ec887dbc5c4b3d4de75` before and after the earlier patch. Host records, extra arguments and absolute timestamps were removed. The 63 spans per trace run from the start of the first short-KV attention kernel to the end of the 15th residual sample. The raw input file hashes and intervals in microseconds are in the accompanying JSON. These older measurements have a different scope from the CUDA events below.
- `microbench.py` and `microbench.txt` cover isolated sampler timings on vLLM 0.35.0. `boundary.py` compares fixed inputs replayed at exactly 4 and 5 rows on vLLM 0.36.0. Set W to the parent of the two checkouts named base and pr.
- Any accompanying WAV files are generated outputs of Qwen/Qwen3-Omni-30B-A3B-Instruct, snapshot `26291f793822fb6be9555850f06dfe95f2d7e695`. Use them to check output quality alongside the original dataset. The first round supplies the C1 WER sample. C4 and C5 each have their own ASR measurements. WER is the arithmetic mean of per-utterance WER using the SeedTTS English evaluator and Whisper large-v3. The verifier checks PCM digests and aggregates the recorded WERs. It does not run Whisper.

## Reproduce the four deployments

The base is `41a7bb9b387121555e34ec764d1bdcc6474eab35` and the measured implementation is `4e1dea1c9bae5fd08215d8a90dcc2365e36d18a3`. Use four clean checkouts with the same environment. For sampler-only restore just `vllm_omni/model_executor/models/common/fused_sampling.py` from the implementation onto the base. For layout-only restore just the sibling `qwen3_code_predictor.py`. Apply the same diagnostic patch to all four checkouts. Use separate compiler caches per variant and run sequentially on two reserved NVIDIA L20X GPUs. Use the accompanying CUDA deployment with MPS on both cards, vLLM 0.36.0, FlashInfer 0.7.6.post1, PyTorch 2.14.0+cu130 and Triton 3.8.0.

From each checkout set BUNDLE to this directory, RUN to a fresh shared local directory and SEED_TTS_ROOT to the directory containing en/meta.lst. Use the same marker path on the client and the server. The marker must be absent at startup.

```sh
git apply "$BUNDLE/measure.patch"
export OMNI_CAPTURE_FILE="$RUN/capture"
export PYTHONPATH="$PWD:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --host 127.0.0.1 --port 29828 \
  --deploy-config "$BUNDLE/deploy.yaml" --stage-init-timeout 1200 --init-timeout 2400 --log-stats
```

With the service ready, run the following in a separate shell. Set TAG to base, sampler, head or layout. Each invocation creates a new client session. The client writes raw local records containing the prompt and generated WAV files, so keep the local outputs private.

```sh
export OMNI_CAPTURE_FILE="$RUN/capture"
for mode in first second third; do python "$BUNDLE/client.py" "$TAG" 29828 "$mode"; done
touch "$OMNI_CAPTURE_FILE"
for mode in trace c4 c5; do python "$BUNDLE/client.py" "$TAG" 29828 "$mode"; done
mv "$OMNI_CAPTURE_FILE" "$RUN/disabled"
python "$BUNDLE/client.py" "$TAG" 29828 flush
```

C1 uses four warmups then 32 timed requests per round. RTF divides time to last audio by generated duration for each utterance before averaging. Throughput divides the number of requests or generated seconds by summed E2E. The instrumented service always checks for the marker. Only the separate trace, C4 and C5 phases record CUDA events and clone the graph-owned result after the end event. The flush request writes the buffered calls. Match each active row by its request ID and exclude the concurrency warmups. Call time includes the packed MTP call, including sampling preparation. Use only the single-request trace for per-frame latency. Multi-row times are batch-call intervals. Client concurrency, active rows and CUDA Graph size may differ.

The first code in each returned row is the Talker code. Compare the next 15 residual codes on aligned frames. The paired summary counts unmatched tail frames separately. The completeness check compares emitted PCM length with valid codec frames, in addition to text, finish reason and packet lengths. A full stop and correct text alone cannot establish audio quality.

## Speech verification

Use `python recheck_wer.py ../media` in a configured CUDA evaluator environment with SeedTTS available at SEED_TTS_ROOT and Whisper large-v3 cached. The original ASR environment used vLLM 0.35.0. The evaluator module was byte-identical to the module on the measured implementation (SHA-256 `55f291ef5aa2b989c4443d05c09073b32c6404c7dd9fa697af34bfab9c98b9b5`). The script reports any per-utterance differences without printing transcripts.

For the diagnostic check, `paired.py` stops at the first codec EOS (2150). Async scheduling can issue one additional call. Neither EOS nor a post-EOS call counts as an emitted audio frame. Under this configuration a four-frame first chunk contains 7,125 samples. Each additional frame contributes 1,920 samples. The script checks the corresponding formula of 1,920 × emitted frames − 555 for each WAV against the recorded packet durations. Use the separate PCM check in `verify.py` for the WAV contents.

## Cache control and same-input sampling

The ablation directory uses the four variant-specific compiler cache roots from the first pass. The base already had cached graphs at startup. The other three received separate cache directories. To control for compilation state, repeat the four deployments using the same prewarmed cache roots for VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR, allowing ordinary framework cache keys and checks. Run `python paired.py shared` to read this second pass.

The extra shared/shadow pass applies `shadow.patch` to a clean base checkout in place of measure.patch. It invokes both samplers on the very same logits and uniform tensor at every residual step. Only the original sampler drives subsequent steps. In each recorded row the first 16 entries are the original returned frame, the next 15 are a copy of the original residual samples, and the last 15 are the new sampler's selections. Run `python shadow.py`. Its consistency check requires the copied baseline samples to equal the actual returned codes. This pass adds extra work to each frame. It is excluded from the speed and ASR comparisons.

## Per-utterance results

`details.csv` pairs each variant with Base within the same pass and load. Run `python details.py > check.csv` to regenerate it. WER columns are fractions. The frame index starts at 1, the Talker codebook is 0 and the residual codebooks are 1 through 15. Mismatches count only overlapping frames. Inspect frame counts for unequal tails. The original uninstrumented serving run has no recorded codes. Rows 25, 27, 28 and 31 refer to the four C1 pairs with different durations there. C1 diagnostics use the event trace after checking PCM identity with the first timed round. The two concurrent loads use the recorded C4 and C5 runs directly.

To inspect an output use `media/<pass>/<variant>/<mode>/<id>.wav`, where mode is first, c4 or c5 and the ID uses two digits. For example, compare `media/serving/base/first/25.wav` with `media/serving/head/first/25.wav`. The paired table covers the vLLM-Omni variants. The serving reference's own JSON and generated speech are in the S-ref subdirectories.

For the diagnostic runs, `verify.py` reports all calls including the stop token and any extra step. `paired.py` reports the per-frame median on emitted C1 frames only, and prints a final JSON object with the per-run and paired summaries. `python shadow.py` examines only active, emitted rows. All diagnostic patches are offline measurement tools for these specific experiments. Do not use them in a production service.

`python distribution.py` reports median and maximum C1 latency after warmup, the per-frame predictor distribution and the original concurrent playback checks. The intermediate pipeline stages overlap. Client timestamps and the predictor event span do not break down each stage or handoff. `SEED_TTS_ROOT=... python outputs.py ../media` verifies actual returned text digests against the matching local synthesis texts and checks packet boundaries. Add a new output directory as the last argument to extract the matched texts and the individual signed 16-bit PCM chunks. Arrival times and durations for the chunks are in the request's packets array, in seconds.

`python stages.py` reads the server's C1 OmniTiming records in stage-ms.json. All values use milliseconds. Total, engine, preprocessing and stage durations were printed to the nearest 10 ms. Stage 0 is Thinker, 1 is Talker and 2 is Code2Wav. These intervals overlap. A missing stage is absent from the server summary and excluded from that stage's distribution. Transfers were printed to two decimal places in ms. Values printed as zero do not bound scheduling delays. The unmodified serial runs have 108 ordered summaries each, matched by request order after removing four warmups per round. For the diagnostic runs, the client request ID also matched each summary. Client E2E includes HTTP and response handling.

`python pcm.py ../media` compares the first-round C1 PCM of each shared-cache variant with the matching Base output. It requires identical sample counts and reports the peak absolute difference, the RMS of the difference in signed 16-bit units and the ratio of Base signal energy to difference energy in dB. These waveform diagnostics do not measure perceptual quality.
