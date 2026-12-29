# Qwen3-Omni speech benchmarks for [PR 13096](https://github.com/vllm-project/vllm-omni/pull/13096)

- [Repeated cold starts, compiler controls and fixed-input replays](evidence/README.md) with [paired scores](evidence/pairs.csv) and [generated audio](audio)
- [Reproduction steps and field definitions](bundle/README.md)
- [Per-utterance changes relative to Base](bundle/details.csv)
- [Request metrics and packet timings](bundle/serving) for the original comparison including C1, C32 and C64
- [Independent cache directories](bundle/ablation) and [shared prewarmed cache directories](bundle/shared) for the diagnostic runs
- [Generated WAV files](media) for first-round C1 and concurrent audio checks
- [Earlier kernel traces](bundle/profile-035) and [fixed-input boundary results](bundle/boundary.txt)

Download this branch as a ZIP or clone it with a single branch. After extraction run these checks from the root. The first two verify the downloaded files. The Python checks recompute reported metrics, validate generated PCM, compare codes and check the two samplers on identical inputs.

```sh
(cd bundle && sha256sum -c SHA256SUMS)
(cd media && sha256sum -c SHA256SUMS)
python bundle/verify.py media
python bundle/paired.py
python bundle/paired.py shared
python bundle/shadow.py
python bundle/details.py > check.csv
cmp check.csv bundle/details.csv
```

The speech files are generated model outputs using the English SeedTTS evaluation set. No input recordings are included. All reference-server results are identified as S-ref. Source code and diagnostic patches follow the project license. This branch is separate from the change under review.

For the original C1 stage summaries run `python bundle/stages.py`. For the high-load playback checks use `python bundle/distribution.py`. To quantify C1 waveform differences in the shared-cache pass use `python bundle/pcm.py media`.
