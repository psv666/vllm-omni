# Qwen3-Omni streaming speech at C64

Server `254233b348a65f8813af1569fc61ee3d274db668` and base `2b4804e06cab6518579d5a841563ccf7d68b850f`. Two NVIDIA L20X GPUs per block, BF16, MRv2, MPS, vLLM 0.35.0 (g4cc0dd4cb), PyTorch 2.14.0+cu130. Each run used 64 warmups followed by 1,088 English Seed-TTS requests. The server used Qwen/Qwen3-Omni-30B-A3B-Instruct at revision 26291f793822fb6be9555850f06dfe95f2d7e695.

Each JSON includes timing and PCM byte counts for all requests. Continuous means the maximum playback deficit from the first packet was at most 100 ms. The stage metrics are per-request means reported by the service. Stages overlap. A repeat client shares the first client's server.

[Single stream audio](example/output.wav) · [Packets](example) · [Input, output, packet timing and PCM checksum](example/stats.json)

| Run | req/s | ICL ms | First audio ms | Continuous |
| --- | ---: | ---: | ---: | ---: |
| [final-F1](comparison/final-F1.json) | 61.15 | 334.62 | 291.15 | 35.2% |
| [final-F2](comparison/final-F2.json) | 62.69 | 315.89 | 306.28 | 42.6% |
| [base-S1](comparison/base-S1.json) | 40.28 | 558.34 | 345.27 | 2.4% |
| [base-S2](comparison/base-S2.json) | 43.62 | 505.91 | 339.68 | 3.4% |
