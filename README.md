# Qwen3-Omni streaming on Ascend A3

These records cover the full benchmark against vLLM-Omni `4bf204870361fbeea2f49d9a5816e4c7d77fed5f` and the corresponding performance prototype. The review branch trims disabled prototype alternatives. Its head smoke run is reported in the PR.

- Device and runtime. 3 × Ascend910_9392 inference chips, CANN 9.3.0, torch-npu 2.10.0.post7 and vLLM 0.34.0. Thinker TP2 and co-located Talker and Code2Wav.
- Inputs. `zhaochenyang20/seed-tts-eval` English snapshot `8f5e1aa2a35d42f42e940074c1983358b9491f89`. Qwen3-Omni-30B-A3B-Instruct BF16 snapshot `26291f793822fb6be9555850f06dfe95f2d7e695`, seed 42, identical input order and 4→25-frame chunking.
- Benchmark records. Each JSON file preserves raw timing, stage output and score records. Local model and output paths are replaced with public IDs or basenames. Local paths aside, the metrics are unmodified. `final-*` denotes the performance prototype.
- Sample. [The paired sample](paired-sample.json) binds the same public SeedTTS item to both actual returned texts, generated 24 kHz PCM outputs and the three stages' terminal traces. [Baseline audio](base-generated.wav) and [prototype audio](prototype-generated.wav) are AI-generated outputs from the benchmark.
- Stage observations. [C32 stage timing](c32-stage-timing.json) aggregates observed fields from the request traces. Stage intervals may overlap. Separate response-encoding and cross-stage idle intervals were not measured.
