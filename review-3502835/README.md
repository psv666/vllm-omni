# PR 11347 review validation

Candidate `3502835e5fd4df5ab64c8fb6f0baac690624b291` incorporates target `6793dedca04686cc093ba21f1c5f362df0ba08c9`.

## Complete core_model CPU unit runs

| Environment and per-node results | Passed | Failed | Errors | Skipped | Xfailed | Also failed or errored on target | Passed on candidate rerun |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CUDA hidden](full-final.csv.gz) | 49,389 | 478 | 163 | 329 | 2 | 637 | 4 |
| [One L20X visible](cpu-with-cuda.csv.gz) | 49,956 | 217 | 29 | 206 | 2 | 246 | 0 |

Both runs selected the repository's `core_model and cpu` marker expression across `tests/`. The target reran the affected files or nodes in each environment. Matching uses the same pytest node ID. A shared failure establishes that the target also failed that node in this environment. The CSV files record the first diagnostic for each failed, errored or skipped case. [Collection errors and counts](suite-summary.json) · [Commands, environments and selection](unit-commands.md)

With one L20X visible, 101 failures and 26 setup errors reported a missing offline Hugging Face snapshot. Another 63 failures reported an invalid repository ID for the configured MammothModa2 checkpoint path. Skipped cases include retired V1 contracts, absent optional packages and unavailable devices. [Module-level skip reasons](collection-skips.json)

| Additional checks | Outcome |
| --- | --- |
| [Focused CPU regressions](focused.csv.gz) | 2,380 passed, 6 skipped, 70 deselected by marker. Skips covered a Hugging Face config fixture, a backend without cache salt support, and four PersonaPlex V1-only cases. |
| [CUDA seeded MTP uniforms](cuda.csv.gz) | 21 passed on L20X. |
| [Qwen-related Ascend Ready unit subset](npu.csv.gz) | 41 passed in the A3 image. The selected tests run on CPU. |
| [Pre-commit hooks](hooks.log) | All applicable hooks passed. |
| Two-H100 80 GB default startup | Test included in the existing Ready job. Hardware validation pending. |

The [paired SeedTTS experiment](seedtts/) records the 65,536-token model card for both L20X starts, Talker timing, client throughput and TTFT, quality metrics and sample waveforms. No ROCm or NPU device inference was exercised in this campaign.
