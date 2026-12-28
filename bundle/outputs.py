"""Extract PCM chunks and check returned text against local SeedTTS English."""

import hashlib
import json
import os
import sys
import wave
from pathlib import Path
from verify import ROOT, load, read

meta = Path(os.environ["SEED_TTS_ROOT"]) / "en/meta.lst"
targets = {
    hashlib.sha256(line.split("|")[0].encode()).hexdigest(): line.split("|")[-1].strip()
    for line in meta.read_text().splitlines()
}
order = load(ROOT / "order.json")["samples"]
media = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
responses = 0
for path in sorted(media.glob("*/*/*/*.wav")):
    group, tag, mode, filename = path.relative_to(media).parts
    i = int(path.stem)
    d = ROOT / group / tag
    record = read(d / (mode + ".json"))[i - 1]
    target = targets[order[i - 1]["dataset_key_sha256"]]
    assert (
        record["id"] == i
        and record["text_match"]
        and hashlib.sha256(target.encode()).hexdigest() == record["returned_text_sha256"]
    )
    with wave.open(str(path), "rb") as w:
        parts = [w.readframes(round(duration * 24000)) for _, duration in record["packets"]]
        assert not w.readframes(1)
    assert hashlib.sha256(b"".join(parts)).hexdigest() == record["sha"]
    if out:
        dest = out / group / tag / mode / path.stem
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "text.txt").write_text(target)
        for n, b in enumerate(parts):
            (dest / f"{n:03d}.s16le").write_bytes(b)
    responses += 1
print("Verified text and packet boundaries for", responses, "generated files")
