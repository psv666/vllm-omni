# Qwen3-Omni SeedTTS C64

| Group | Source | Deployment | Measured starts |
| --- | --- | --- | ---: |
| Base | vLLM-Omni `60210628e2` | Upstream default, 4→25 codec frames | 2 |
| Head | vLLM-Omni `56449d6375` | Opt-in throughput profile, 4→25 codec frames | 2 |
| Ref | Historical reference | 10→10 codec frames | 2 |

Each group uses one BF16 Qwen3-Omni-30B-A3B-Instruct replica on two NVIDIA L20X GPUs, 64 warmups and 1,088 ordered English SeedTTS requests per start at concurrency 64. Base and Head ran in separate campaigns and share the client-read audio timestamp convention. Base used benchmark client `9b4f65b2cb`. Head used the exact final runtime files and deployment configuration.

Head averages two independent restarts on the same scheduler-assigned GPU pair. Before each restart the host averaged at least 85% CPU idle over six samples and at most 2% I/O wait. The per-start metrics record CPU idle, I/O wait, CPU quota throttling and GPU clock observations during the formal benchmark window. The earlier 25-frame campaign remains archived. Its slower second start was excluded from the reported Head, which comes from the new dedicated retest.

[Comparison](comparison.md) · [Metrics, telemetry summary and hashes](metrics.json) · [Head run data](runs/) · [Base run data and benchmark command](../review-20261203/) · [Historical Ref](../whole-pr-d2db075a/) · [Earlier 25-frame campaign](../final-56449d6/)

The 4→25 audio artifacts correspond to the same final configuration and were collected in a separate representative capture. [Base audio and transcripts](../review-20261203/waveform-evidence/manifest.json) · [Head audio and transcripts](../final-56449d6/head-samples/manifest.json)

![Throughput and RTF by group](performance.png)

![Latency by group](latency.png)
