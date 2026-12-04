# Qwen3-Omni shipped-default replay — 2026-12-03

Base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` → head `e939cc38aeb89c85880831d9a1cb60b537bc0787`. Same held 3×Ascend 910B1 64-GiB cards, BF16, one API worker and default async Thinker scheduling. Each revision uses its own unmodified shipped YAML. One fresh process per revision, base then head; identical ordered English SeedTTS inputs with excluded warmup.

**Mean/p95 TTFT, mean/p95 TTFP and mean client RTF improve at C1, C16 and C32 in this pair.** This measures the whole PR, without isolating contributions or establishing restart stability.

![TTFT, TTFP and client RTF](performance.png)

| Concurrency / samples per revision | Mean TTFT, ms | TTFT p95, ms | Mean TTFP, ms | TTFP p95, ms | Mean client RTF |
|---|---:|---:|---:|---:|---:|
| C1 / 20 | 178.7 → 65.7 (−63.2%) | 184.2 → 71.1 | 433.1 → 325.9 | 451.4 → 332.8 | 0.813 → 0.769 |
| C16 / 320 | 314.4 → 93.5 (−70.3%) | 457.8 → 163.4 | 913.4 → 634.2 | 1197.1 → 810.0 | 1.473 → 1.355 |
| C32 / 1088 | 328.1 → 102.0 (−68.9%) | 517.3 → 168.7 | 1152.9 → 946.8 | 1453.5 → 1144.7 | 2.098 → 2.004 |

All 2856 timed text/audio responses complete, with normal stop/SSE DONE and nonzero decodable audio. C32 request throughput: 4.179→4.377 req/s; audio throughput: 15.273→15.939 audio-seconds/wall-second. Startup-to-ready: 237.2→273.3 s with the same disk compilation cache and newly captured device graphs.

An earlier complete pair observed C32 tail/audio regression; it was not reproduced in this replay. Its cause remains unconfirmed. [Earlier record](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/README.md).

Quality was not rescored on the replay outputs. The [earlier full quality acceptance](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/README.md#full-quality) uses the same source revisions: WER 3.696%→3.417%, SIM 0.82243→0.82217; both pass the existing WER≤5%, SIM≥0.75 gates. These scores belong to that earlier pair. CPU/backend validation also remains the separately reported earlier evidence.

## Files

- [Protocol, input hashes, launch and measurement boundaries](PROTOCOL.md).
- [Aggregate JSON](summary.json), [performance CSV](performance.csv).
- [Offline visual report](report.html), [exportable SVG](performance.svg).
- [Attachment checksums](MANIFEST.json).

Only aggregate statistics, figures and methodology are attached. Raw inputs/audio, per-request records, host/process information and local harnesses remain local.
