# Qwen3-Omni streaming speech at C64

Server `abe085a1e87bd3a06996cfd62c61569e1390ecfd` and base `442dfd8a3b32e060bb7e944906ffd942cf1a419a`. Two NVIDIA L20X GPUs per block, BF16, MRv2, MPS, vLLM 0.35.0 (g4cc0dd4cb), PyTorch 2.14.0+cu130. Each run used 64 warmups followed by 1,088 English Seed-TTS requests. The server used Qwen/Qwen3-Omni-30B-A3B-Instruct at revision 26291f793822fb6be9555850f06dfe95f2d7e695.

Each JSON includes timing and PCM byte counts for all requests. Continuous means the maximum playback deficit from the first packet was at most 100 ms. The stage metrics are per-request means reported by the service. Stages overlap. A repeat client shares the first client's server.

[Single stream audio](example/output.wav) · [Packets](example) · [Input, output, packet timing and PCM checksum](example/stats.json)

| Run | req/s | ICL ms | First audio ms | Continuous |
| --- | ---: | ---: | ---: | ---: |
| [final-F1](comparison/final-F1.json) | 60.40 | 319.86 | 333.03 | 43.8% |
| [final-F2](comparison/final-F2.json) | 56.86 | 365.93 | 299.22 | 22.8% |
| [base-S1](comparison/base-S1.json) | 44.58 | 497.10 | 325.08 | 3.1% |
| [base-S2](comparison/base-S2.json) | 41.24 | 537.16 | 357.09 | 2.1% |
| [final-A](ablation/final-A.json) | 61.15 | 319.83 | 320.45 | 39.9% |
| [graphs-B](ablation/graphs-B.json) | 53.37 | 334.19 | 441.04 | 49.8% |
| [graphs-B-repeat](ablation/graphs-B-repeat.json) | 55.14 | 306.62 | 473.32 | 58.8% |
| [placement-C](ablation/placement-C.json) | 54.51 | 407.36 | 257.00 | 4.9% |
| [placement-C-repeat](ablation/placement-C-repeat.json) | 56.30 | 387.06 | 262.96 | 10.7% |
| [slots-D](ablation/slots-D.json) | 61.44 | 329.40 | 294.03 | 35.8% |
| [slots-D-repeat](ablation/slots-D-repeat.json) | 64.11 | 318.09 | 276.48 | 44.1% |
| [atomic_chunk_shm-E](ablation/atomic_chunk_shm-E.json) | 55.33 | 375.47 | 315.15 | 12.8% |
| [atomic_chunk_shm-E-repeat](ablation/atomic_chunk_shm-E-repeat.json) | 58.70 | 347.12 | 309.55 | 26.7% |
| [inline_short_text-F](ablation/inline_short_text-F.json) | 56.63 | 363.43 | 312.95 | 27.2% |
| [inline_short_text-F-repeat](ablation/inline_short_text-F-repeat.json) | 52.04 | 401.53 | 328.43 | 14.0% |
| [talker_compact_frames-G](ablation/talker_compact_frames-G.json) | 49.09 | 458.49 | 275.61 | 2.5% |
| [talker_compact_frames-G-repeat](ablation/talker_compact_frames-G-repeat.json) | 48.26 | 471.36 | 275.18 | 2.2% |
| [layout_only-H](ablation/layout_only-H.json) | 47.91 | 468.10 | 292.44 | 3.3% |
| [layout_only-H-repeat](ablation/layout_only-H-repeat.json) | 49.99 | 449.18 | 274.20 | 4.9% |
| [final-I](ablation/final-I.json) | 59.44 | 318.07 | 351.30 | 37.9% |
