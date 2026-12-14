# Qwen3-Omni on Ascend A3

The synthetic random-mm requests ask for text only. Each result JSON includes the returned text, per-request timings and stage metrics. Model and tokenizer paths are replaced with the public model ID. No generated audio was requested. See summary.json for the exact revisions and environment overrides. Timing arrays in the summary give mean, median and maximum in milliseconds.

Use Qwen/Qwen3-Omni-30B-A3B-Instruct revision 26291f793822fb6be9555850f06dfe95f2d7e695 as a local snapshot in config.json. Run each column with a fresh server on the same three A3 devices, bundled deployment, Thinker TP2 BF16. The benchmark uses seed 0 and two warmups followed by 100 measured requests at 1 request/s.

- vLLM 0.35.0+empty, vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c
- torch 2.13.0+cpu, torch-npu 2.13.0.post1, CANN 9.3.0.P253
- Driver 25.5.0

Run from the indicated checkout with the matching environment settings and a fresh result directory per column.

    python3 -m pytest -s -v -m npu tests/dfx/perf/scripts/run_benchmark.py --test-config-file /path/to/config.json
