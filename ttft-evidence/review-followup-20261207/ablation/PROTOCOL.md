# Qwen3-Omni NPU capture-grid comparison

## Comparison

The experiment isolates Thinker graph-bucket density at source `47555830b38185551bd1abaad1a2fe8048fd103f`. All arms use BF16, FULL_AND_PIECEWISE, prefix caching, default asynchronous Thinker scheduling, one API worker and the current codec ramp `[1, 2, 4, 8, 16, 25]`. Model, sampling and complete output budgets are unchanged. The exact prefill/decode arrays and configuration hashes are in summary.json.

- A: 36 prefill buckets, 11 decode buckets.
- B: 17 prefill buckets, the same 11 decode buckets; same prefill maximum of 4608 tokens.
- C: the same 36 prefill buckets, 7 decode buckets `[1, 2, 4, 8, 16, 32, 64]`; same decode maximum of 64 requests.

The order is A/B/C, then C/B/A, with a fresh process and fresh device-graph captures each time. Hardware is fixed within each round. The first round uses physical 1/5/6; after those cards became unavailable, the entire second round moved before collecting a valid second-round result. Exact devices and the cohort of every accepted trial are recorded in summary.json. Comparisons pair configurations within a round. Two starts per grid do not establish restart stability.

## Inputs and measurements

Identical ordered English SeedTTS inputs are used by all compared configurations. C1 uses 20 inputs, C16 uses 320, C32 and C64 each use all 1088 inputs. B is tested at C1/C16/C32; C at C32/C64; A covers their union. Input/order hashes are retained in the aggregates. Each concurrency phase has an excluded warmup and fresh cache salt. No forced-hit primer changes the timed workload.

TTFT and TTFP run from HTTP send to first nonempty text and first nonempty audio respectively. Complete response time ends after normal stream completion; client RTF is complete response time divided by generated audio duration, averaged over requests. Every accepted request must return text, nonzero decodable audio, STOP and DONE. The client retains received audio in memory and writes per-request JSON/WAVs only after the timed block.

A startup-only observer samples per-rank graph capture duration and native allocated/reserved/free memory before and after the final capture. It synchronizes only during startup, equally for all arms. These are capture deltas, not an end-to-end HBM peak. Total startup also includes loading, compilation, warmup and readiness. Disk compilation cache is available throughout; some AOT artifacts may be reused and new cache keys may be compiled, so startup is not described as uniformly cache-hit.

Separate fresh-process profiles send the same full input phases and collect selected buckets, successful PIECEWISE forward counts, actual/padded tokens and native FULL-replay NPU event intervals. Instrumented client timings are excluded from the performance comparison. PIECEWISE counts are model forwards, not every internal compiled kernel replay. Padding fractions exclude eager fallback and divide padding tokens by padded tokens in these forwards. Pure decode means one scheduled token per active request after its prompt has been computed; speculation is disabled.

Native decode time is the NPU current-stream interval around FULL replay divided by actual pure-decode token positions. It includes waits on replay dependencies, excludes input preparation, sampling, mixed batches, audio stages and asynchronous parameter updates queued after replay. TP rank dots are ranks of one profile start, not independent process repeats.

## Environment and exclusions

Three officially reserved Ascend 910B1 64-GiB cards per matched round: Thinker TP2, Talker and Code2Wav on the third card. Python 3.12.13; torch 2.10.0+cpu; torch_npu 2.10.0.post7; Transformers 5.19.0; NumPy 1.26.4; CANN 9.2.1. vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`, vllm-ascend `19c063b5471f90e158e163d27c2e0cc54af1700e`. Exact launch/dependency snapshots remain local.

Read-only device/process sampling checks the reserved cards every ten seconds. Starts affected by external device occupancy, insufficient startup memory or preflight failures are retained locally and excluded in their entirety. No partially completed failed arm is included. Earlier controller fixes and whole-round hardware amendments are recorded; model/server/client and measurement observers remain fixed across accepted timing arms. No profiling or bulk CPU tests run during timed comparisons.

Historical four-frame performance and quality tables are separate experiments. They do not validate the current one-frame ramp. Final selected defaults need their own automatic deployment launch, completion/cache checks and separately reported full-corpus WER/SIM acceptance. No equivalence or relative noninferiority margin is inferred after seeing results. Raw datasets, prompts, SSE/audio and the full local harness remain local; public artifacts contain only aggregates, protocol and figures.

## Final selected-default acceptance

Candidate `d0a0cae809be8c088be4b71f3dda6984da709065` selects 17 prefill buckets and retains 11 decode buckets. A separate automatic deployment launch, without a deploy-config or graph/cache/stage overrides, completed C1/C16/C32/C64 (20/320/1088/1088 requests) on physical 0,2,7. All 2516 timed requests completed text/audio with STOP/DONE, no OOM. Separate cold/hit and five actual received-stream checks passed; both TP grids matched the committed default. This is an independent absolute validation, not a new paired main-versus-head comparison.

Full current-ramp quality compares the dense reference outputs with selected-default outputs, 1088 per arm. Whisper-large-v3 FP32 and WavLM-base-plus use pinned local weights and the final evaluator source hash. All outputs are scored; only content/oracle-identical computation within this run can be shared. The initial scoring attempt stopped before producing any valid score because a normalization dependency was absent. Restoring the previously accepted quality dependency environment (zhon 2.1.1, jiwer 4.0.0) passed normalization preflight and rescored the unchanged inference outputs. No evaluator rule, model precision or inference output was changed to obtain a score. Actual scoring devices/versions are included in current-quality.json.
