# Qwen3-Omni duplex speech on Ascend A3

I sent the [same 16 kHz recording](https://github.com/vllm-project/vllm-omni/blob/365582b9ed6c9d845befa8289b7b1a04a1142d7a/tests/assets/minicpmo_4_5/text_stream_number_16k.wav) to two fresh servers running [365582b9e](https://github.com/vllm-project/vllm-omni/commit/365582b9ed6c9d845befa8289b7b1a04a1142d7a). The recording says “The secret number is seven.” The [instructions](request.json) ask the model to repeat the number in a short English sentence without giving it the answer.

| Launch setting | Thinker TP0 and TP1 | Reply | Text and trace |
|---|---|---|---|
| Unset | [AIV on both](default/hccl.txt) | [WAV](default/answer.wav) | [Transcript](default/answer.txt) · [Final response](default/response.done.json) · [Events](default/events.jsonl) |
| `AI_CPU` | [AIV off on both](pinned/hccl.txt) | [WAV](pinned/answer.wav) | [Transcript](pinned/answer.txt) · [Final response](pinned/response.done.json) · [Events](pinned/events.jsonl) |

Both servers returned “The secret number is seven.” in the transcript. In both recordings the last word “seven” is clear, but the middle of the sentence sounds garbled. Whisper large-v3 transcribed the input correctly and heard “The secret tells Mother Ten and Bream seven.” in both replies. The two PCM payloads match byte for byte. This one pair shows the same speech defect under both modes. It does not establish speech quality across prompts.

Each connection returned one completed response with reason `stop`, `end_of_turn=true` and `response.output_audio.done`. The client closed the session and received `session.closed`. The test used a manual end of input. It did not exercise automatic turn detection or interruption.

## Reproduction

Use the model revision and versions in [runtime.json](runtime.json) and the bundled `qwen3_omni_duplex.yaml` profile. Each server used a separate group of three A3 devices on one host, with Thinker TP2, PIECEWISE graphs, eager mode off and default sampling settings. The first server started with `HCCL_OP_EXPANSION_MODE` unset. The second started with `HCCL_OP_EXPANSION_MODE=AI_CPU`. The two launches used different ports and the same network interface. The separate audio warmup option was unset for both.

```sh
python3 -m vllm_omni.entrypoints.cli.main serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --host 127.0.0.1 --port "$PORT" --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml \
  --stage-init-timeout 1200 --init-timeout 1300
```

Connect to the WebSocket path in [request.json](request.json), send the session update, then stream 200 ms chunks of mono PCM16 at the input rate. Commit once with the recorded final flag. The event logs omit the input payload and refer to output audio chunks by index. The files in each `chunks/` directory are the received PCM16 bytes in order. Joining them reproduces the WAV payload exactly, with 55,125 samples at 24 kHz, or 2.296875 seconds. Session identifiers have been replaced with per-run labels. The HCCL excerpts match each native process ID to its Thinker rank.

The independent transcription used [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) in FP32 with greedy English transcription after resampling each response to 16 kHz. The server-provided transcript and independent recognition are separate observations.

