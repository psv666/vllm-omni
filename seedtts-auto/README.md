# Automatic Qwen3-Omni NPU graph plan

These files document the cold-start functional check of the [automatic capture plan](https://github.com/psv666/vllm-omni/commit/450c1b1e6caf9c76d67acff4573ec3b4683c9a59) on three Ascend 910B1 devices for PR #11746. Historical speed measurements in [seedtts-mixed](../seedtts-mixed) used an earlier, fixed set of shapes.

## Environment and reproduction

Use Qwen/Qwen3-Omni-30B-A3B-Instruct BF16, model revision 26291f793822fb6be9555850f06dfe95f2d7e695, Thinker TP2, Talker and Code2Wav on the third device, Talker seed 42. The [parent directory](../README.md) describes the shared compatibility patches, Python fallback, dataset and environment. Use CANN 9.2.1, vLLM 0.35.0, torch_npu 2.14.0 and vllm-ascend e194c390. Start with an empty compile cache from the checkout above.

```bash
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 8000 \
  --deploy-config vllm_omni/deploy/qwen3_omni_moe_npu_optimized.yaml \
  --stage-init-timeout 1200 --init-timeout 1800
```

Use the client at 450c1b1e, matching the server. The c16-client and c64-client JSON files give the argument vectors with dataset and model paths, output folders and port normalized. Set DATA to the English SeedTTS root with the first 512 manifest rows. Run C16 then C64 on the same server, no warmups, one request per concurrency slot. The small request counts and startup effects make this a functionality check only.

- captured.json lists the actual startup shapes. deploy.yaml is the profile inheriting qwen3_omni_moe.yaml at the serving commit.
- The compressed client JSON files contain the per-request text, audio sizes and arrival times, stage records and terminal metrics. Local checkpoint paths are replaced with the model ID.
- sample/ contains a separate streaming request on the same server using the first English synthesis text, its response events, audio chunks and complete WAV. The events omit base64 audio data, which is supplied in the WAV files. Arrival times are relative to reading the response headers. The additional sample is outside the 80-request benchmark records.
- waveform.json contains the exploratory synthetic waveform comparison from d8ff4a4057dea1ada41ca480e346162c0087d14e, before the upstream merge. The decoder and NPU graph wrapper files were unchanged in the merge. This used one 910B1, actual BF16 Code2Wav weights and synthetic codes (seed 812). Each row records batch size, maximum window, request length, PCM sample count, grouped vs ungrouped cosine, mean absolute error, reference mean absolute amplitude and maximum absolute error. Four rows fell below the exploratory 0.999 threshold. These are separate from the English speech samples.
- offline-windows.json records window lengths for the separate historical expanded-prefill diagnostic trace (the mixed rows of [trace.csv](../seedtts-mixed/trace.csv)). Each array is one batch. To reproduce, set the NPU wrapper's targets to each plan in turn and call plan_streaming_groups(lengths, max(lengths)) per batch. Count returned groups and sum the smallest covering rows times frames for each group. The 70-frame replay penalty affects grouping only. No latency is inferred from this offline calculation.

## Waveform diagnostic

The two arms share the same BF16 decoder, packed upsamplers and warmed automatic padded replay wrapper. Use waveform-inputs.json for the window lengths after shuffling. Generate the 158 trace batches first and the five extra batches second. For each batch draw uniform random integer codes in [0, codebook_size) on the NPU with dimensions (rows, 16, longest window). Zero each tail after its window. Pass each window length times 16 as its flat code count to chunked_decode_streaming. The left context is half the window rounded down through 31 frames and the window minus 25 thereafter.

Evaluate the five extra batches first, then the trace batches, matching waveform.json row order. Compare the normal grouping result with the same call forcing plan_streaming_groups to return the entire batch in original order at the maximum window. Compute cosine similarity on each pair of flattened float32 waveforms. The four outliers have windows of 1, 1, 7 and 3 frames. This comparison isolates grouping under padded replay. It does not establish speech quality or equivalence to the exact default.
