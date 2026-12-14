# Qwen3-Omni streaming speech at C64

Server `e19d7a5d509aa83e1c8d7e7eb7265cfeaab36844` and base `2b4804e06cab6518579d5a841563ccf7d68b850f`. Two NVIDIA L20X GPUs per block, BF16, MRv2, MPS, vLLM 0.35.0 (g4cc0dd4cb), PyTorch 2.14.0+cu130. Each run used 64 warmups followed by 1,088 English Seed-TTS requests. The server used Qwen/Qwen3-Omni-30B-A3B-Instruct at revision 26291f793822fb6be9555850f06dfe95f2d7e695.

Each JSON includes timing and PCM byte counts for all requests. Continuous means the maximum playback deficit from the first packet was at most 100 ms. The stage metrics are per-request means reported by the service. Stages overlap. A repeat client shares the first client's server.

[Single stream audio](example/output.wav) · [Packets](example) · [Input, output, packet timing and PCM checksum](example/stats.json)

| Run | req/s | ICL ms | First audio ms | Continuous |
| --- | ---: | ---: | ---: | ---: |
| [default-D1](comparison/default-D1.json) | 45.44 | 488.60 | 316.46 | 3.8% |
| [default-D2](comparison/default-D2.json) | 45.60 | 483.57 | 324.07 | 4.6% |
| [profile-P1](comparison/profile-P1.json) | 63.34 | 316.12 | 293.12 | 46.6% |
| [profile-P2](comparison/profile-P2.json) | 62.45 | 309.23 | 319.21 | 46.8% |
| [base-S1](comparison/base-S1.json) | 43.97 | 510.05 | 319.33 | 2.8% |
| [base-S2](comparison/base-S2.json) | 45.14 | 494.98 | 314.44 | 2.8% |
| [profile-A1](ablation/profile-A1.json) | 62.93 | 323.22 | 286.02 | 34.6% |
| [profile-A2](ablation/profile-A2.json) | 58.77 | 344.73 | 307.43 | 26.6% |
| [talker_compact_frames-C](ablation/talker_compact_frames-C.json) | 55.43 | 396.90 | 263.98 | 5.1% |
| [talker_compact_frames-C-repeat](ablation/talker_compact_frames-C-repeat.json) | 53.84 | 413.90 | 262.23 | 5.1% |
| [graphs-G](ablation/graphs-G.json) | 49.25 | 335.86 | 535.82 | 29.4% |
| [graphs-G-repeat](ablation/graphs-G-repeat.json) | 55.67 | 312.62 | 438.27 | 49.0% |
| [atomic_chunk_shm-H](ablation/atomic_chunk_shm-H.json) | 50.03 | 362.17 | 461.87 | 22.6% |
| [atomic_chunk_shm-H-repeat](ablation/atomic_chunk_shm-H-repeat.json) | 59.39 | 344.65 | 301.27 | 27.6% |
| [placement-L](ablation/placement-L.json) | 60.84 | 358.58 | 240.96 | 20.4% |
| [placement-L-repeat](ablation/placement-L-repeat.json) | 54.66 | 405.18 | 255.81 | 16.8% |
| [slots-N](ablation/slots-N.json) | 55.67 | 385.20 | 284.49 | 14.8% |
| [slots-N-repeat](ablation/slots-N-repeat.json) | 62.51 | 323.89 | 294.00 | 40.6% |
| [inline_short_text-T](ablation/inline_short_text-T.json) | 57.17 | 328.12 | 373.09 | 49.3% |
| [inline_short_text-T-repeat](ablation/inline_short_text-T-repeat.json) | 52.37 | 392.60 | 338.20 | 22.2% |
| [layout_only-Y](ablation/layout_only-Y.json) | 50.22 | 451.02 | 268.82 | 3.4% |
| [layout_only-Y-repeat](ablation/layout_only-Y-repeat.json) | 49.79 | 453.03 | 274.17 | 3.2% |
