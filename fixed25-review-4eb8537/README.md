# Qwen3-Omni fixed 4→25 Code2Wav validation

The CUDA throughput overlay pins the 4-frame first packet, 25-frame continuation schedule, and 32 Code2Wav slots, including when the parent deployment enables a ramp and direct Talker first audio.

## C64 decoder paths and audio quality

One BF16 Qwen3-Omni-30B-A3B-Instruct replica on two NVIDIA L20X GPUs. English SeedTTS, concurrency 64, 64 warmups, 1,088 ordered timed requests, temperature 0 and seed 42. Whisper large-v3 scored per-utterance WER, and WavLM scored speaker similarity. Server and benchmark client used commit 4eb853730c with diagnostic counters and request IDs added for this run.

| Request path | Requests | Share | Mean WER (%) | Mean SIM | Playback underrun P99 (ms) |
| --- | --- | --- | --- | --- | --- |
| Stateful throughout | 610 | 56.1% | 2.922 | 0.82206 | 540.46 |
| Windowed throughout | 478 | 43.9% | 2.551 | 0.81904 | 472.81 |
| All timed requests | 1088 | 100.0% | 2.759 | 0.82073 | 528.86 |

The server counted stateful and windowed chunks per request. Each of the 1,088 timed utterances matched exactly one completion record. The cohort means describe the utterances assigned to each path in this single start; the two groups contain different utterances.

Playback starts at the first audio packet. At each subsequent arrival, the client computes elapsed wall time minus the duration of all preceding PCM. Each request contributes its largest positive deficit, or zero. The table reports the 99th percentile across requests.

## Long-sequence waveform checks

The isolated decoder loaded the checkpoint's BF16 Code2Wav weights. Three seeded synthetic codec sequences span multiple attention windows; the 517-frame case ends in a partial packet. Each sequence was decoded in full, with a slot, and with all 32 slots occupied on admission. Occupiers were released after the first packet. Path counters verified where every subsequent chunk ran. The reference and both streamed outputs have identical sample counts in each case. Errors are absolute waveform-amplitude differences against the full decode. Boundary RMS pools the 256 samples on each side of every internal packet boundary; maximum absolute error reports the largest difference in those windows.

| Codec frames | Request path | Full samples | Stream samples | Boundary RMS | Boundary max abs. | Whole-wave RMS |
| --- | --- | --- | --- | --- | --- | --- |
| 304 | Admitted | 583,125 | 583,125 | 0.001631 | 0.015625 | 0.001465 |
| 304 | Forced overflow | 583,125 | 583,125 | 0.013436 | 0.170654 | 0.012019 |
| 517 | Admitted | 992,085 | 992,085 | 0.001120 | 0.014648 | 0.001425 |
| 517 | Forced overflow | 992,085 | 992,085 | 0.013718 | 0.197266 | 0.012364 |
| 804 | Admitted | 1,543,125 | 1,543,125 | 0.000995 | 0.007202 | 0.001377 |
| 804 | Forced overflow | 1,543,125 | 1,543,125 | 0.012906 | 0.176758 | 0.012975 |

Forced overflow increased boundary RMS on all three sequences. These waveform checks quantify numerical error. No listening test was performed.

## Reproduction and evidence

The inherited-ramp regression failed on the merge with upstream main before the overlay pins and passed afterward. The test constructs Code2Wav and checks its actual 4/25/32 stream plus the effective Talker setting. The three CPU test files had 664 passes and one skip. The skip covers generic pipeline resolution without an HF config. Applicable pre-commit hooks passed.

- [PR source at 4eb853730c](https://github.com/psv666/vllm-omni/commit/4eb853730c80f5d0b8e24e6cd323295adc7506b7), merged with upstream main `1aba81a886`.
- Model snapshot `26291f793822fb6be9555850f06dfe95f2d7e695`, vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, Triton 3.8.0, FlashInfer 0.7.3.
- [C64 cohort summary](cohorts.json), [one row per timed utterance](requests.jsonl.gz), [cohort calculation](cohorts.py), [playback calculation](summarize.py), [diagnostic-only source changes](diagnostic.patch), [benchmark command](benchmark.sh), [system prompt](system-prompt.txt).
- [Per-boundary waveform measurements and path counters](waveform.json), [standalone CUDA probe](codec-probe25.py). Set `MODEL_PATH` to the local checkpoint directory before running the probe.
- [Matched-quality and reference-parity measurement guidance](https://github.com/InferMatrixLab/InferRSI/blob/d5f2f88c53c67edc999de825d283abc58740b22f/src/inferrsi/knowledge/data/skill_library/playbooks/measurement/inference-benchmark-design/SKILL.md).
