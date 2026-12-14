# Qwen3-Omni on Ascend 910B1, December 14

This is a controlled text-in, text-and-audio-out **turn** experiment. There are no voice-input, duplex, long-form playback or cross-platform performance claims. All product sources are clean. The runtime dependencies below have two local compatibility edits. Treat results as specific to that stack.

## Fixed settings

Three reserved 64 GiB Ascend 910B1 devices per server, TP2 Thinker and colocated Talker and Code2Wav on the third card. One API worker, default async Thinker, BF16 Qwen/Qwen3-Omni-30B-A3B-Instruct and one-frame ramp 1,2,4,8,16,25. Shared disk compilation cache, fresh process per launch. Startup includes health polling. Cold compiler effects can vary by launch and are excluded from client measurements.

| Arm | Runtime | Shipped turn configuration or controlled override |
|---|---|---|
| A | 2b4804e06cab6518579d5a841563ccf7d68b850f | Automatic base, PIECEWISE and prefix cache off |
| D | c39caa994083cade8fab3a56849ff8ee76c8f64d | Automatic candidate, FULL_AND_PIECEWISE 17/11, prefix cache on, native snapshot path |
| B | A | Candidate YAML with NPU Thinker prefix caching explicitly disabled |
| C | A | Candidate YAML, prefix caching on with the base copy implementation |

Launch order was 1A, 1D, 1B, 1C, 2C, 2B, 2D, 2A in one three-device reservation. A/D is the shipped-default comparison. A/B changes the graph settings, B/C adds the cache and C/D changes the copy implementation while holding YAML constant. These are complete serving runs. They do not time individual copy kernels. Prefix hits only occur naturally within timed blocks. Fixed shape equality is not assumed. Use groups.json and the YAML files for exact settings, order and startup times.

## Reproduction

Use Python 3.12.13, CANN 9.2.1, torch 2.14.0+cpu and torch_npu 2.14.0 with vLLM 0.35.0 at 4cc0dd4cb95e7cbe783e2532778520cfda95b914 and vLLM-Ascend at e194c39056b861bfc2a9b0a98b288cc726c0b534. The latter used A2 build metadata and the Python fallback without the vllm_ascend_C extension. For Triton compilation we used [the CANN bisheng wrapper](client/compiler.sh) as g++ with C++20 to satisfy the PyTorch headers. OMP_NUM_THREADS=8 and PYTORCH_NPU_ALLOC_CONF=expandable_segments:True.

Before the timed runs, unmodified 0.34 failed at the diffusion KVCacheLayerConfig import. With 0.35, the plugin passed an unsupported optional dummy-batch argument. After correcting that, the first base request failed at OmniAsyncOutput when torch_npu rejected recording on an external stream. These starts are excluded. To reproduce the evaluated dependencies, apply [the dummy-batch diff](client/ascend.patch.txt) to vLLM-Ascend and [the output stream diff](client/vllm.patch.txt) to vLLM, in isolated checkouts on **both** sides. The second diff selects a torch_npu-managed stream for the worker output D2H path. This path is separate from the PR's prefix-cache factory. These runs cannot establish unpatched stack compatibility.

Set MODEL to the same local checkpoint, EVIDENCE to this matrix directory and ARM to the label (e.g. 1A). Activate the corresponding product checkout. On a host managed by canhazgpu run the following server under a reservation. Use the same three devices throughout each comparison.

```bash
npu status
config=()
case "$ARM" in
  *B|*C) config=(--deploy-config "$EVIDENCE/$ARM.yaml") ;;
esac
npu run --gpus 3 --wait 5m --timeout 30m -n "Qwen3-Omni server" -- \
  python -u -m vllm_omni.entrypoints.cli.main serve "$MODEL" --omni \
    --host 127.0.0.1 --port 19121 --served-model-name qwen3-omni-baseline \
    --stage-init-timeout 1200 --init-timeout 1800 --enable-prompt-tokens-details "${config[@]}"
```

Once /health returns 200, run the following CPU client with aiohttp and soundfile. Supply the original English SeedTTS evaluation list of 1,088 entries. The [driver](client/replay_client.py) recreates the input subsets and calls the [timing client](client/bench.py) and [capture client](client/capture_sse.py). The rows reconstructed from meta.lst matched all four local manifests exactly. The script writes outputs separately in a fresh subdirectory.

```bash
cd "$EVIDENCE/client"
python replay_client.py "$SEED_EN/meta.lst" "out-$ARM"
```

## Reading the results

For C1, C16, C32, C64 in order, run 4, 16, 32, 64 warmups then 6, 48, 96, 192 timed requests per block. Each block takes the first N ordered inputs with distinct warmup and timed salts. Blocks overlap in input identity. Do not treat the 342 rows as unique utterances or use requests as independent process restarts. Identical sampling settings include Ethan, seed 42, temperature 0 and 2048 max tokens.

Each row in an arm JSONL corresponds to one timed response. Receipt times in seconds start at the client call. TTFT is the first non-empty text delta. TTFP is the first non-empty audio packet. E2E runs to stream end. RTF divides E2E by generated duration. Consecutive delta gaps are measured on the wire and can include multiple tokens. Audio is 24 kHz mono PCM16. Continuity uses the repository helper with playback from the first packet and a 100 ms maximum underrun. Writes happen after each timing block. The separate six-request cache probes repeat input 7 using a fresh salt. The five stream integrity captures per arm follow all timed blocks and write packets during capture.

OmniTiming is joined by the returned request ID. Stage 0/1/2 are Thinker, Talker and Code2Wav generation times and may overlap. The server rounds those values to 0.01 s. Transfer values are milliseconds. A rounded zero does not determine scheduler idle time. Individual server encoding, postprocessing, kernel stalls and inter-stage idle time were not separately instrumented. Output lengths are measured per response. The results cannot establish an isolated first-token mechanism or stable audio-tail improvements.

Run `python3 summarize.py` to recompute means, p50, p95 and p100 from the timed JSONL with the standard library. This checks input pairing, terminal events, receipt order, generated duration, underrun and quality joins. The evidence root's verify.py also reconstructs the separate stream captures.

## Quality scoring

All timed PCM hashes were rechecked against the local WAVs. Quality evaluation uses the candidate's [SeedTTS evaluator](https://github.com/psv666/vllm-omni/blob/c39caa994083cade8fab3a56849ff8ee76c8f64d/vllm_omni/benchmarks/data_modules/seed_tts_eval.py) which is byte-identical on the comparison base and the prior full-corpus launch. It runs separately from inference. The pinned evaluator models are openai/whisper-large-v3 at 06f233fe06e710322aca913c1bc4249a0d71fce1 for English WER and microsoft/wavlm-base-plus at 4c66d4806a428f2e922ccfa1a962776e232d487b for speaker similarity.

The scorer averages channels and resamples to 16 kHz FP32 using scipy.signal.resample. It uses the evaluator's English transcription and official normalization against the target utterance, and the dot product of WavLM embeddings against the reference clip. The join uses launch, concurrency, position, input hash and PCM hash. Only rows identical in PCM, truth, reference audio and evaluator content are eligible for scoring reuse. See [protocol](quality-protocol.json) and [per-request scores](quality.jsonl). Quality is descriptive by block. The previous full-corpus targets of WER ≤ 5% and SIM ≥ 0.75 are contextual references. These small overlapping slices cannot establish equivalence or a full-corpus pass.

In [RESULTS.md](RESULTS.md) each row represents one concurrency in a single launch. Exact-text counts include punctuation. In [groups.json](groups.json), the two TP capture reports are server log deltas in GiB for graph capture, not peak memory. The baseline reports configured decode sizes while its mode is PIECEWISE. Only the FULL_AND_PIECEWISE groups use the 11 full decode buckets.

The separate scoring run used torch 2.10.0+cpu, torch_npu 2.10.0.post7 and the earlier quality environment. There were 2,623 distinct scoring jobs for 2,736 outputs. [paired.py](paired.py) reports [exploratory C64 differences](paired.json) across 192 paired inputs per round. The percentile interval uses 10,000 resamples of input pairs with replacement, seed 42, sorted ranks 250 and 9,750. These are conditional on the measured starts, without multiple-comparison correction. They cannot account for restart effects. The second pair shows higher candidate WER with both interval endpoints above zero. Use Python 3.12 for exact bootstrap replication.
