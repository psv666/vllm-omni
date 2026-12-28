"""Write paired per-utterance results as CSV to stdout. All WERs are fractions."""

import contextlib
import csv
import io
import sys

from paired import TAGS, run
from verify import ROOT, read
import paired

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "pass",
        "load",
        "variant_vs_base",
        "id",
        "base_samples",
        "samples",
        "delta_ms",
        "base_wer",
        "wer",
        "same_pcm",
        "base_frames",
        "frames",
        "same_code_sequence",
        "first_mismatch_frame_1based",
        "first_mismatch_codebook_0based",
        "residual_differences",
        "residual_compared",
    ]
)


def emit(group, load, tag, i, x, y):
    a, b = [round(u["duration"] * 24000) for u in (x, y)]
    row = [group, load, tag, i, a, b, round((b - a) / 24, 3), x["wer"], y["wer"], int(x["hash"] == y["hash"])]
    if group == "serving":
        writer.writerow(row + [""] * 7)
        return
    p, q = x["codes"], y["codes"]
    bad = [(j, k) for j, (l, r) in enumerate(zip(p, q), 1) for k, (m, n) in enumerate(zip(l, r, strict=True)) if m != n]
    frame, code = bad[0] if bad else ("", "")
    writer.writerow(
        row + [len(p), len(q), int(p == q), frame, code, sum(k > 0 for j, k in bad), min(len(p), len(q)) * 15]
    )


def original(tag):
    return [dict(duration=r["dur"], hash=r["sha"], wer=r["wer"]) for r in read(ROOT / "serving" / tag / "first.json")]


for i, (a, b) in enumerate(zip(original("base"), original("head"), strict=True), 1):
    emit("serving", 1, "head", i, a, b)

for group in ("ablation", "shared"):
    paired.P = ROOT / group
    with contextlib.redirect_stdout(io.StringIO()):
        results = {t: run(t) for t in TAGS}
    for r in results.values():
        assert r["trace"]["same_pcm_first"] == 32
    for load, mode in [(1, "trace"), (4, "c4"), (5, "c5")]:
        for tag in TAGS[1:]:
            for i in range(1, 33):
                emit(group, load, tag, i, results["base"][mode]["samples"][i], results[tag][mode]["samples"][i])
