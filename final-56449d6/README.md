# Qwen3-Omni SeedTTS C64

| Group | Source | Deployment | Measured starts |
| --- | --- | --- | ---: |
| Base | vLLM-Omni `60210628e2` | Upstream default, 4→25 codec frames | 2 |
| Head | vLLM-Omni `56449d6375` | Opt-in throughput profile, 4→25 codec frames | 2 |
| Ref | Historical reference | 10→10 codec frames | 2 |

Each group uses one BF16 Qwen3-Omni-30B-A3B-Instruct replica on two NVIDIA L20X devices, 64 warmups and 1,088 English SeedTTS requests at concurrency 64. Base used physical GPUs 0 and 1. Head used GPUs 0 and 3. The groups were collected in separate campaigns. Head and Base use the same per-client-read audio timestamp convention. Base uses the benchmark client at `9b4f65b2cb`, and Head uses the client at `d8ea4d393c`.

The Head runs used the `d8ea4d393c` source snapshot with both deployment YAMLs byte-identical to the delivered configuration. All other runtime files match `56449d6375`. Both starts completed 1,088 timed requests and received full WER and similarity scores. The charts and table average the two starts per group and use the reported historical aggregate for Ref.

[Comparison table](comparison.md) · [Metrics and result hashes](metrics.json) · [Base run data and benchmark command](../review-20261203/) · [Historical Ref](../whole-pr-d2db075a/)

![Throughput and RTF by group](performance.png)

![Latency by group](latency.png)
