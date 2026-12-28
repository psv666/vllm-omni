# CUDA regression checks

The tests used the tree of `3ccdcd4fcc8181b052084073abf430c4fcf241d2` on one NVIDIA L20X with vLLM 0.36.0. The short-KV test file has SHA-256 `bbf71cd980c7dbeeccd671b3ed7c15c79f4eb02eb065fd3f660a3397123d25d9`. Pytest ran on the committed test-only follow-up. Production code matches `4e1dea1c9bae5fd08215d8a90dcc2365e36d18a3`.

```sh
python -m pytest -q -o addopts='' --run-level core_model \
  tests/model_executor/models/common/test_short_kv_attention.py \
  tests/model_executor/models/common/test_fused_sampling.py \
  tests/model_executor/models/qwen3_tts/test_cached_code_predictor.py \
  -m 'core_model and cuda and L4'
```

100 passed, 2 warnings in 16.92s. The editable package advertised older vLLM-Omni version metadata and PyTorch warned about TorchScript deprecation. The test intercepts compilation and the warmup callback, checks both layers before warmup, captures the actual enabled projection at one and two positions, loads replacement weights and replays the graph.

Before removing one comment, a separate negative control kept the original contiguous weight layout. With `-k layout_before_warmup`, the enabled BF16 case failed on stride (64, 1) instead of (1, 64), and the four disabled cases passed. This control is excluded from the submitted code.
