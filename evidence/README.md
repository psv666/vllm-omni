# Repeated SeedTTS quality checks for PR 13096

This directory extends the [original measurements](../bundle/README.md). All launches used the same pair of NVIDIA L20X GPUs, the same model snapshot, vLLM 0.36.0, the original sampling settings, MPS on both devices, asynchronous chunks and Thinker prefix caching. The data cover 32 fixed English prompts at seed 42. Generation uses the BF16 model. WER uses Whisper large-v3 and the same English SeedTTS evaluator as the original comparison. WER is a mean of utterance scores. A repeated utterance is not an independent new prompt.

## Verify the data

From this directory run these commands with Python 3.10 or later. The optional audio argument checks WAV format, sample count and PCM SHA-256. Omit it for a metrics-only check.

```sh
python analyze.py ../audio
python crossover.py ../audio
python replay_results.py
```

Each run has seven sets of 32 records in records.json. First, second and third are the C1 rounds. Trace is the separate C1 run with predictor recording. Each C1 trace had the same PCM as that launch's first round. C4, C5 and C32 used up to that many HTTP clients, with C32 a single burst. ASR evaluated first, c4, c5 and c32. Repeated identical PCM could reuse its ASR transcript. The two GPUs evaluated disjoint launches after serving stopped. A row's WER is a fraction. Summary values use percent and differences use percentage points. Calls in calls.json.gz contain active prompt IDs, graph row counts, CUDA event durations in ms and 16 returned codes per active row. The verifier stops at codec EOS 2150 and checks frame counts against packet durations, allowing for 555 trimmed samples.

## Cold starts

Use the [original deployment](../bundle/deploy.yaml) and [measurement hook](../bundle/measure.patch) with Base `41a7bb9b387121555e34ec764d1bdcc6474eab35` and the measured production Head `4e1dea1c9bae5fd08215d8a90dcc2365e36d18a3`. PR Head `3ccdcd4fcc8181b052084073abf430c4fcf241d2` differs only by a test. The ten launches ran sequentially in the order Base/Head, Head/Base, Head/Base, Base/Head, Base/Head. Each used three new empty roots for VLLM_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR. The runtime placed predictor artifacts in the Talker subdirectory of the vLLM cache. Other driver and FlashInfer caches followed the host defaults. Every cold launch saved two new AOT backbone compilations and loaded none. R1 through R5 are paired by adjacent launch order. The percentage-point differences use Head minus Base. Within-version summaries use all ten unordered startup pairs per version. These pairs share launches, so they are descriptive.

Use the original server invocation. Use this directory's client in place of the original client. Keep the marker absent through first, second and third. Enable it for trace, c4, c5 and c32 in that order. Disable it and run flush. All phases except trace and flush use four serial warmups each. The C32 measurements study quality only.

## Layout and compiler controls

The current controls run Base with its original sampler. For the original projection apply probe.patch to Base in a scratch checkout. For the transposed projection apply probe-layout.patch to a second Base checkout. These diagnostic patches differ only at the projection preparation. Set PROBE_OUT to a new private directory, run `python targets.py TAG` with the client tag, and give the server the same PROBE_OUT. The patches capture local inputs, uniforms, K/V, weights and logits during a separate run. Keep the local files private. No raw inputs, model tensors, original speaker IDs or reference recordings are distributed.

- The a0 and b0 runs used separate copies of the same warmed cache with the original and transposed projections. The a1 and b1 runs tested replacing the on-disk multi-row tuning record in otherwise warm copies. The FX graph retained the previous live selection. Those runs are repeat controls at the original setting.
- The c0/c1 and d0/d1 pairs rebuilt predictor graphs for the original and transposed projections respectively. Index 0 uses XBLOCK 8 and index 1 uses XBLOCK 1 for the same multi-row normalization and rotary embedding kernel. a2 separately changes the single-row tuning record. The last run is compared with a0. deployment.json records the on-disk values and, on diagnostic launches, live launcher values from the compiled modules. Check the live values before attributing an effect to a tuning change.
- The configuration identifiers are prefixes of the local Inductor .best_config filenames in this environment. The multi-row candidate is aa95351c and the single-row candidate is 5f1edb8c. These identifiers depend on software and hardware. Use cache_control.py to copy a trusted local Talker Inductor directory into a new destination without the serialized FX and AOTAutograd graphs. Optionally supply the matching .best_config path from a second local compilation with a different selected XBLOCK. Leave the other entries intact. Only use trusted local caches.
- For the compiled replay use the a0 capture and set W to the parent of the base and pr checkouts. Use the Base checkout on PYTHONPATH. Run `python fixed.py "$PROBE_OUT" result.json` with TORCHINDUCTOR_CACHE_DIR pointing to the test copy. Each comparison uses identical inputs, row index, sampling uniforms and projection values. The direct replay seeds the exact history for the target codebook. The prefix replay starts at codebook 1, feeding the captured input sequence and recomputing history through the target step. It does not let a different token change the next input. In addition to the newly recorded rows, the replay puts the target row at the original diagnostic graph sizes and slots for prompts 5, 7 and 14. Other slots use rows from the new capture. The original run did not record hidden states.

The control runs and fixed replay diagnose selected positions. Their durations include measurement overhead. They are excluded from performance comparisons. The study does not cover other devices, other prompts, new seeds or subjective listening quality.

## Reading the paired controls

The names c0 and d0 use multi-row XBLOCK 8. The names c1 and d1 use XBLOCK 1. The c runs use the original layout and the d runs use the transposed layout. In records and CSV files, trace means C1 and the lower-case c4, c5 and c32 are client concurrency. They do not specify the padded graph shape. Each code position is indexed by a one-based frame and a zero-based codebook. Slot 0 is the first active row. The rows field is the graph size.

The offline files use scenario 0 for the original settings, a for changing only the multi-row selection from 8 to 1, and 5 for changing only the single-row selection from 1 to 8. The resulting winner-scores.csv reports both pre-filter logits and post-filter Gumbel scores. An empty score denotes a filtered token. The recorded candidate IDs are selected for diagnosis. The winner and margin use the full vocabulary. In every replay the original and optimized samplers received the same logits and uniforms and their selected IDs were checked for equality. Live tensors are private. Use the reproduction steps above to generate a new local set.

To check ASR on the new WAVs, use the original evaluator environment with the same SeedTTS English files and the new recheck_wer.py. From this directory run `python recheck_wer.py ../audio`. Public per-request files include digests and text match indicators. They omit reference recordings, transcripts and original keys.

## Checking the remaining C4 difference

With XBLOCK 8, the C4 controls differed in one utterance score. Prompt 5 reached frame 13, codebook 7 with a four-row graph for the original projection (c0) and a single-row graph for the transposed projection (d0). The original projection also reached that step with a single-row graph during its serial trace. The [comparison](shape.json) shows identical predictor inputs up to that step and identical sampling uniforms. The two single-row calls matched in prior K/V and every logit. The four-row call differed in 1,032 logits and selected token 790 instead of 1309. The same difference occurred within the original projection. The serving runs leave request scheduling free to change graph sizes.

Run `python check_shape.py PATH_TO_C0_CAPTURE PATH_TO_D0_CAPTURE` with the two new private capture directories to compare these positions on a new run. The selected graph sizes may differ.

The [saved tuning choices](original-tuning.json) are from the compiler directories left by the original separate pass. Base and Both used different directories. Only the Base directory was reused during the shared pass. These are on-disk entries. The original launches did not log the active kernel settings. The subsequent diagnostic runs logged them separately.
