"""Check paired WER and first divergences in the warmed-cache control."""

from analyze import ROOT, POINTS, LOADS, metrics, validate
from pathlib import Path
import sys, json, csv
from statistics import mean

PAIRS = [
    ("base-c0", "layout-d0"),
    ("base-c1", "layout-d1"),
    ("base-c0", "base-c1"),
    ("layout-d0", "layout-d1"),
    ("base-a0", "layout-b0"),
    ("base-a1", "layout-b1"),
    ("base-a0", "base-a1"),
    ("layout-b0", "layout-b1"),
    ("base-a0", "base-a2"),
]
media = Path(sys.argv[1]) if len(sys.argv) > 1 else None
runs = {
    n: validate(ROOT / n, media)
    for n in sorted({t for p in PAIRS for t in p})
    if (ROOT / n / "deployment.json").exists()
}
details = []
focus = []
for name in runs:
    meta = json.loads((ROOT / name / "deployment.json").read_text())
    x = meta["active_xblock"]
    assert x["aa95351c"] == (1 if name.endswith(("c1", "d1")) else 8)
    assert x["5f1edb8c"] == (8 if name.endswith("2") else 1)
    for m in LOADS:
        r = runs[name][m]
        v = [r[i - 1]["codes"][f - 1][c] for i, (f, c) in POINTS.items()]
        wer = mean(y["wer"] * 100 for y in r) if "wer" in r[0] else None
        focus.append([name, m, x["aa95351c"], x["5f1edb8c"], *v, wer])
        print(name, m, v, round(wer, 4) if wer is not None else "")
for x, y in PAIRS:
    if x not in runs or y not in runs:
        continue
    for m in LOADS:
        summary, delta = metrics(runs[x][m], runs[y][m])
        print(x, y, m, summary, "WER changes", [(i, a, b) for i, a, b, *_ in delta if a != b])
        details.extend([[x, y, m, *d] for d in delta])
for name, header, rows in [
    (
        "crossover",
        "left right mode id left_wer right_wer delta_ms same_pcm same_codes first_frame first_codebook left_code right_code",
        details,
    ),
    (
        "control-tokens",
        "variant mode multirow_xblock singlerow_xblock code_5 code_7 code_14 code_25 wer_percent",
        focus,
    ),
]:
    with open(name + ".csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)
