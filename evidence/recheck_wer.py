"""Run with the SeedTTS English evaluator, local data and generated media."""

import hashlib
import json
import os
import statistics
import sys
import wave
from pathlib import Path

from vllm_omni.benchmarks.data_modules import seed_tts_eval as ev


def main():
    root = Path(__file__).resolve().parent
    media = Path(sys.argv[1])
    lines = (Path(os.environ["SEED_TTS_ROOT"]) / "en/meta.lst").read_text().splitlines()
    targets = {
        hashlib.sha256(line.split("|")[0].encode()).hexdigest(): line.split("|")[-1].strip() for line in lines
    }
    order = json.loads((root.parent / "bundle" / "order.json").read_text())["samples"]
    cache = {}
    for data in sorted(media.glob("*/*")):
        if not data.is_dir():
            continue
        rows = json.loads((root / data.parent.name / "records.json").read_text())[data.name]
        scores = []
        for meta, row in zip(order, rows, strict=True):
            assert row["id"] == meta["id"]
            with wave.open(str(data / f"{row['id']:02}.wav")) as w:
                pcm = w.readframes(w.getnframes())
            digest = hashlib.sha256(pcm).hexdigest()
            assert digest == row["sha"]
            if digest not in cache:
                cache[digest] = ev._transcribe_en_f32_16k(ev._pcm_s16le_to_f32_16k(pcm, 24000, 1))
            truth = targets[meta["dataset_key_sha256"]]
            scores.append(ev.process_one_official(cache[digest], truth, "en")[0])
        print(
            data.relative_to(media),
            "mean utterance WER",
            statistics.mean(scores),
            "changed rows",
            [r["id"] for s, r in zip(scores, rows) if s != r["wer"]],
        )


if __name__ == "__main__":
    main()
