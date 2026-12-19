# Qwen3-Omni on Ascend 910B1, streaming graph ablations

These are the records for [PR #11746](https://github.com/vllm-project/vllm-omni/pull/11746). See [arms.json](arms.json) for serving commits, patches, mean performance and quality. The [parent directory](../README.md) has the model and dataset revisions, shared compatibility patches and baseline client command. Use Qwen/Qwen3-Omni-30B-A3B-Instruct BF16, three 910B1s, Thinker TP2 and the two speech stages on the third device. CANN 9.2.1, vLLM 0.35.0, vllm-ascend e194c390, torch_npu 2.14.0, Python fallback for vllm_ascend_C, isolated prefixes and Talker seed 42 apply to all arms.

## Runs

- [decode64](decode64) is the baseline at 9ae4449a. [prefill384](prefill384) extends mixed graph coverage. [grouped](grouped) also groups decoder windows. The CSV labels are base, mixed and mixed-group respectively. Apply the listed patches to each commit with git apply to reproduce the measured prototype. The PR subsequently moved the same planning algorithm into the NPU graph wrapper.
- [early-upstream](early-upstream), [early-decode16](early-decode16) and [early-decode64](early-decode64) form a separate earlier C64 experiment on another allocation. Compare within that set. The two decode64 runs used different devices and times.
- Use each directory's resolved deploy.yaml. Use the SeedTTS client from 608da02e with the first 512 English rows in manifest order and no shuffle. Run twice at C64 with 512 prompts and 64 warmups per pass, then twice at C16 with 256 prompts and 16 warmups per pass for the new arms. Each set of runs used a separate server per arm. Use the same warmup counts for separate 128-response quality measurements. WER and SIM use Whisper large-v3 and WavLM. The paired bootstrap uses matched utterance IDs, 5,000 resamples of 128 differences with replacement and random seed 20261219.

## Files

Each load includes the two timed result files and the separate quality result as compressed client JSON. The model ID replaces local checkpoint paths. Records contain actual text, request lengths, TTFT, first audio, stage metrics, response timing, chunk arrival times and byte counts. Stage metrics can be missing even when audio is complete. Stage times overlap. Read quality-scores.json for individual WER and similarity. WER in arms.json is a fraction, while summary.csv reports percent.

The first quality response in each sample directory includes its exact synthesis text, returned text, PCM digest, stage metrics, terminal timing, [complete WAV](grouped/c64/sample/output.wav) and individual chunks reconstructed from the received PCM using recorded byte counts. All WAVs are mono 24 kHz signed 16-bit. Concatenating chunk PCM reproduces the complete PCM byte for byte. Compare [baseline](decode64/c64/sample), [expanded prefill](prefill384/c64/sample) and [grouped](grouped/c64/sample).

The CSV files cover the new comparison. Rounds are averaged with equal weight. Immediate playback allows up to 100 ms of cumulative audio deficit after the first packet. The suffix of continuous_with_ denotes additional initial buffering in ms. Trace counts come from separate instrumented runs. The after_frames column estimates replay work for those same recorded windows.
