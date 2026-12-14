# Qwen3-Omni default CUDA deployment at C64

Base `442dfd8a3b32e060bb7e944906ffd942cf1a419a` and PR `bdae957e40898f986436c414115334164199b8c4`. Base, F1, F2 and the ablations used GPUs 4 and 5. F3 used GPUs 6 and 7 on the same host. All launches ran on two NVIDIA L20X GPUs with MPS, BF16, MRv2 and vLLM 0.35.0 (g4cc0dd4cb). Each client warmed up 64 requests and measured 1,088 English Seed-TTS requests. The two clients for each launch ran sequentially on the same server. The server loaded Qwen/Qwen3-Omni-30B-A3B-Instruct at revision 26291f793822fb6be9555850f06dfe95f2d7e695.

[Device memory and Thinker KV capacity](memory.json) · [Quality](quality.json) · [Single stream](example/stats.json) · [Audio](example/output.wav)

Memory was sampled every 150 ms from before launch through shutdown, including any separate quality evaluation. Unconstrained peaks are total device usage. The F3 rerun used unrestricted memory and the same default deployment. Each launch served two serial clients. Pressure runs measured the increase from a separate allocation held on each device. Each device had 80,550 MiB free before launch. The stage fractions in those runs were scaled by 79.17 / 139.81. The pressure CSVs show free memory and incremental usage by device. This approximates H100 80 GB memory pressure on L20X. It does not test H100 kernels.

Each JSON records packet arrival times and byte counts for all requests. Continuous means playback starting at the first packet incurs at most 100 ms of accumulated deficit at any point. Stage time means use each stage's reported requests. The intervals overlap.

| Client | req/s | ICL ms | RTF | First audio ms | Continuous |
| --- | ---: | ---: | ---: | ---: | ---: |
| [base-80-base80-first](pressure/base-80-base80-first.json) | 44.24 | 489.04 | 0.3972 | 353.56 | 5.0% |
| [base-80-base80-repeat](pressure/base-80-base80-repeat.json) | 43.95 | 489.02 | 0.4021 | 365.81 | 2.8% |
| [default-80-shared80-first](pressure/default-80-shared80-first.json) | 60.31 | 323.54 | 0.2955 | 327.11 | 44.1% |
| [default-80-shared80-repeat](pressure/default-80-shared80-repeat.json) | 59.33 | 318.05 | 0.3015 | 354.14 | 41.3% |
| [decoder-on-gpu1-80-sep80-first](pressure/decoder-on-gpu1-80-sep80-first.json) | 59.36 | 369.90 | 0.2963 | 242.24 | 15.7% |
| [decoder-on-gpu1-80-sep80-repeat](pressure/decoder-on-gpu1-80-sep80-repeat.json) | 63.22 | 352.28 | 0.2772 | 215.15 | 18.1% |
| [base-S1-first](comparison/base-S1-first.json) | 42.76 | 519.36 | 0.4130 | 339.40 | 2.8% |
| [base-S1-repeat](comparison/base-S1-repeat.json) | 42.77 | 514.46 | 0.4123 | 349.99 | 4.3% |
| [default-F1-first](comparison/default-F1-first.json) | 52.52 | 379.83 | 0.3410 | 365.36 | 19.8% |
| [default-F1-repeat](comparison/default-F1-repeat.json) | 55.54 | 380.02 | 0.3185 | 297.68 | 16.6% |
| [slots32-alt1-first](ablation/slots32-alt1-first.json) | 55.91 | 361.46 | 0.3181 | 327.53 | 22.6% |
| [slots32-alt1-repeat](ablation/slots32-alt1-repeat.json) | 55.96 | 362.30 | 0.3177 | 325.27 | 24.8% |
| [slots32-alt2-first](ablation/slots32-alt2-first.json) | 41.29 | 507.13 | 0.4292 | 412.40 | 7.4% |
| [slots32-alt2-repeat](ablation/slots32-alt2-repeat.json) | 37.49 | 566.65 | 0.4754 | 440.06 | 3.8% |
| [default-F2-first](comparison/default-F2-first.json) | 39.38 | 547.40 | 0.4509 | 403.03 | 4.5% |
| [default-F2-repeat](comparison/default-F2-repeat.json) | 54.56 | 394.72 | 0.3250 | 287.49 | 13.9% |
| [base-S2-first](comparison/base-S2-first.json) | 41.77 | 535.61 | 0.4209 | 339.42 | 2.2% |
| [base-S2-repeat](comparison/base-S2-repeat.json) | 41.25 | 549.23 | 0.4256 | 326.79 | 2.4% |
| [default-80-second80-first](pressure/default-80-second80-first.json) | 57.77 | 355.69 | 0.3089 | 307.29 | 19.9% |
| [default-80-second80-repeat](pressure/default-80-second80-repeat.json) | 61.51 | 307.52 | 0.2904 | 338.29 | 44.9% |
| [base-80-base802-first](pressure/base-80-base802-first.json) | 45.43 | 492.42 | 0.3874 | 312.12 | 2.7% |
| [base-80-base802-repeat](pressure/base-80-base802-repeat.json) | 45.66 | 486.37 | 0.3844 | 317.10 | 4.3% |
| [standard-graphs-graphs-first](ablation/standard-graphs-graphs-first.json) | 51.94 | 318.02 | 0.3505 | 513.84 | 52.3% |
| [standard-graphs-graphs-repeat](ablation/standard-graphs-graphs-repeat.json) | 50.70 | 331.76 | 0.3509 | 500.37 | 54.5% |
| [decoder-on-gpu1-placement-first](ablation/decoder-on-gpu1-placement-first.json) | 57.10 | 381.38 | 0.3083 | 258.96 | 13.3% |
| [decoder-on-gpu1-placement-repeat](ablation/decoder-on-gpu1-placement-repeat.json) | 58.12 | 374.13 | 0.3028 | 255.58 | 13.2% |
| [compact-off-compactoff-first](ablation/compact-off-compactoff-first.json) | 46.14 | 490.47 | 0.3839 | 291.78 | 2.8% |
| [compact-off-compactoff-repeat](ablation/compact-off-compactoff-repeat.json) | 48.52 | 463.24 | 0.3637 | 283.64 | 4.0% |
| [atomic-off-atomicoff-first](ablation/atomic-off-atomicoff-first.json) | 44.77 | 468.59 | 0.3964 | 383.33 | 12.7% |
| [atomic-off-atomicoff-repeat](ablation/atomic-off-atomicoff-repeat.json) | 49.28 | 419.87 | 0.3620 | 358.17 | 12.0% |
| [inline-off-inlineoff-first](ablation/inline-off-inlineoff-first.json) | 57.73 | 311.87 | 0.3101 | 397.14 | 46.3% |
| [inline-off-inlineoff-repeat](ablation/inline-off-inlineoff-repeat.json) | 58.85 | 284.13 | 0.3033 | 432.86 | 60.9% |
| [default-F3-first](comparison/default-F3-first.json) | 57.90 | 351.89 | 0.3084 | 314.25 | 26.4% |
| [default-F3-repeat](comparison/default-F3-repeat.json) | 61.30 | 340.06 | 0.2881 | 272.88 | 27.2% |
