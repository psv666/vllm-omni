# Complete shipped-default replay protocol

Executed on 2026-12-03, 17:08–17:31 UTC+8. Base `2e4d25fb7ed24d9f9e1779351bbc548fcc4683ad` then head `e939cc38aeb89c85880831d9a1cb60b537bc0787`, each with one fresh service process on the same held physical NPU IDs 3/6/7. Thinker TP2 uses the first two cards; Talker and Code2Wav share the third. Ascend 910B1 64 GiB, BF16 Qwen3-Omni-30B-A3B-Instruct.

## Source and stack

- vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; vLLM-Ascend `19c063b5471f90e158e163d27c2e0cc54af1700e`.
- Python 3.12.13; torch 2.10.0+cpu; torch_npu 2.10.0.post7; Transformers 5.19.0; CANN 9.2.1.
- Base default YAML SHA-256 `a39f9ed8194acd83c24a1970feebdc8055e91830a0d7ad33db55784805c91f17`; head `e559f78ee6b1f58102c3b96880e04a779da9218022783dbf1f448a262b5706a6`.
- Current PR follow-up `6c92457be880f33ff6c5f9f5341d436de4969764` differs from measured head only in test assertions; runtime and deployment trees are unchanged.

Use canonical frozen source paths and the same Python dependency environment, `OMP_NUM_THREADS=8`, offline model loading and `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`. Reuse the same compilation disk cache; capture device graphs anew. Each revision selects its own **unmodified shipped default YAML automatically**, with **one API worker** and verified default async Thinker scheduling. No stage, scheduler, graph or cache override.

## Launch

Run the entire pair under one `npu run --gpu-ids 3,6,7 --timeout 40m -n "Qwen3-Omni default replay" -- <paired-driver>` reservation. Use the visibility supplied by the reservation.

```bash
python -u -m vllm_omni.entrypoints.cli.main serve "$MODEL" \
  --omni --host 127.0.0.1 --port 19075 \
  --served-model-name qwen3-omni-baseline \
  --stage-init-timeout 1200 --init-timeout 1800 \
  --enable-prompt-tokens-details
```

## Inputs and timing

Closed-loop load, in order C1→C16→C32 within each process. Identical ordered rows on both revisions; max(8,C) warmup requests excluded, with warmup/timing salts separated. Timed phases have fresh salts shared by both revisions. Natural cache reuse; no forced-hit primer.

| Concurrency | Timed samples per revision | Input-file SHA-256 |
|---|---:|---|
| 1 | 20 | `4b16507e80b09cb432957948b7641eae251159ffb54f3587298132a6db496db7` |
| 16 | 320 | `180f062bbf484f59b2ce6964940bcf48455f1729311db9f949643ed7615c4c08` |
| 32 | 1088 | `f2dcd6388882d5a5d61235bda81bd31d268354817f9e909936a50e4c0ab5dae2` |

Total: 2856 timed requests, 112 excluded warmups, four extra untimed cache-smoke responses. English SeedTTS text+audio, Ethan voice, WAV, temperature 0, seed 42, max_tokens 2048. Require normal stop, SSE DONE, nonempty text and nonzero decodable mono audio. Write JSON/WAV artifacts after each timing block.

- TTFT: HTTP send to first nonempty text.
- TTFP: HTTP send to first nonempty audio packet.
- Client RTF: complete response duration / generated audio duration, averaged per request; lower is better.
- Throughput: completed requests or total generated audio seconds / timed-block wall time; higher is better. Audio throughput is not the mean RTF's reciprocal under concurrency.

Actual head hit counts: 0/20, 6/320, 12/1088; cached tokens 0/768/1536. Base reports zero. After the matrix, a separate repeated-input control observes base 0/0 versus head 0/128 cached tokens. It does not alter the main corpus.

No native profiler, per-request server hooks or bulk CPU tests during timing. External read-only process CPU counters (~1s) and device utilization (~15s) were collected from the end of base C32 through head. These are diagnostic observations, not per-request stage attribution.

## Evidence boundaries

One complete fresh-process pair is the selected performance result. No outlier trimming, pooling of other starts or statistical stability claim. An earlier complete C32 pair had worse tail/audio performance; that observation is retained in the [earlier archive](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/README.md) and was not reproduced here. This replay aligns source, configuration, physical placement, inputs and base→head sequence; it does not reconstruct all earlier aborted attempts or the shared machine's full external history. No causal fix is claimed.

No quality rescoring or CPU/backend test rerun in this performance replay. Quality and correctness references in the PR are explicitly from the [earlier same-source acceptance](https://github.com/psv666/vllm-omni/blob/14d7106a2640d806cae32fb3a65d408b116c7c59/ttft-evidence/acceptance-20261203/PROTOCOL.md). The original client-harness issues and incomplete attempts belong to that earlier protocol, not this completed pair. Public files contain aggregate results only.
