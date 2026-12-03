# Qwen3-Omni default-profile acceptance — 2026-12-03

Base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` → head `e939cc38aeb89c85880831d9a1cb60b537bc0787`. Same held three Ascend 910B1 64-GiB cards, BF16, one API worker, automatic selection of each revision's unmodified shipped default YAML. One complete fresh-process pair, base then head, with the same disk compilation cache. English SeedTTS C1/C16/C32: 20/320/1088 identical ordered inputs per revision.

**Quality gates pass; broad performance acceptance remains open.** Mean TTFT improves at all three tested concurrencies, but C32 TTFT p95, mean/p95 TTFP, client RTF and throughput regress. These observations do not establish restart stability or isolate individual changes.

![Mean TTFT/TTFP/RTF with p95 latency dots](performance.png)

| Concurrency | Mean TTFT, ms | TTFT p95, ms | Mean TTFP, ms | TTFP p95, ms | Mean client RTF |
|---|---:|---:|---:|---:|---:|
| C1 | 179.8 → 65.9 (-63.4%) | 199.2 → 69.5 (-65.1%) | 443.5 → 329.9 (-25.6%) | 467.4 → 350.5 (-25.0%) | 0.853 → 0.780 (-8.5%) |
| C16 | 316.3 → 118.5 (-62.5%) | 465.4 → 299.4 (-35.7%) | 951.1 → 666.6 (-29.9%) | 1184.3 → 1045.1 (-11.8%) | 1.526 → 1.362 (-10.7%) |
| C32 | 320.0 → 211.0 (-34.1%) | 482.5 → 653.2 (+35.4%) | 1160.3 → 1359.8 (+17.2%) | 1445.7 → 3235.1 (+123.8%) | 2.120 → 2.207 (+4.1%) |

All 2856 timed requests complete with text and nonzero decodable audio. C32 mean first-text-to-first-audio time rises 840.36 → 1148.83 ms; this client-side interval cannot separate remaining Thinker work, transfer, downstream scheduling and audio computation. No root cause is established. Startup-to-ready 237.3 → 273.3 s; compilation disk cache reused, device graphs newly captured.

Actual head cache hits: 0/20, 6/320, 12/1088 requests; cached tokens 0/768/1536. Base reports zero. C1 common prefix 115 tokens is below the 128-token block. Extra untimed repeated-input control after all timing: base 0/0, head 0/128 cached tokens; all four text/audio responses complete.

## Full quality

Each revision: 1088 completed, 1088 WER-scored and 1088 SIM-scored outputs. Base WER 3.696%, SIM 0.82243; head WER 3.417%, SIM 0.82217. Both pass existing WER ≤ 5% and SIM ≥ 0.75 gates. All scores are fresh, with 8 identical PCM/oracle pairs sharing computation within this run only.

![Full-corpus quality and existing gates](quality.png)

Paired head − base bootstrap 95% intervals: WER −0.279 percentage points [−0.921, +0.239], SIM −0.000258 [−0.001119, +0.000608]. No relative noninferiority margin was predefined; these intervals do not prove statistical equivalence. The 12 actual-hit head inputs are included in the full corpus and separately summarized in the JSON.

## CPU and backend validation

Final file-sharded CPU collection: 49423 selected, 0 unexecuted selected, 0 remaining collection errors. Final observed outcomes: {"passed": 48299, "failed": 811, "skipped": 313}. Failure classification: {"also_failed_on_base": 808, "base_pass_head_fail": 3, "base_not_executed": 0}. This is not a green native CUDA/ROCm CPU CI lane. [Detailed counts, skip reasons and interventions](cpu-summary.json).

The paired audit found three head-only failures from stale assertions that all stages use PIECEWISE. Test-only follow-up `6c92457be880f33ff6c5f9f5341d436de4969764` expects FULL_AND_PIECEWISE for Thinker and preserves the complete stage-config equality check. The full module passes 15/15 tests and 11 applicable static checks pass. Production/config trees are identical to the measured e939cc3; neither the whole CPU sweep nor the NPU matrix was repeated for this test-only change. Original counts and follow-up verification remain separate in the JSON.

Native NPU prefix-cache miss/hit, overwritten source buffers, 12 staging reuses including 4 discards and shutdown match eager BF16 references. Three real device-copy pytest cases pass on 910B1 in 3.04 s. CUDA/ROCm/A3 hardware coverage and maintainer disposition remain pending; an A3 tag does not turn this into an A3 run.

## Files

- [Offline visual report](report.html): download and open locally; inline SVGs, no external resource dependencies.
- [Executed protocol, pins, commands and input hashes](PROTOCOL.md).
- [Performance/quality aggregates](summary.json), [performance CSV](performance.csv), [CPU validation](cpu-summary.json).
- Exportable [performance SVG](performance.svg) and [quality SVG](quality.svg).

Two incomplete client-harness attempts are retained locally and excluded from the final comparison; causes are documented in the protocol. No raw dataset rows, audio, per-request records or full local harness are included here.
