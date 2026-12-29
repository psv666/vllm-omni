"""Check winner, logit and forced-prefix comparisons exported by fixed.py."""

import csv, json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
targets = {5: (790, 1309), 7: (1820, 1650), 14: (1150, 1655), 25: (1651, 1391)}
out = []
for scenario in ("0", "a", "5"):
    rows = json.loads((root / (scenario + "-fixed.json")).read_text())
    assert len(rows) == 16
    assert len({(x["mode"], x["i"]) for x in rows}) == 16
    stats = Counter()
    for x in rows:
        for pos, q in enumerate(x["comparisons"]):
            if q["mode"] == "direct":
                assert q["history_match"]
            assert x["observed"][x["step"]] == x["live"]["winner"]
            if scenario == "0" and pos < 2:
                assert q["live_base_max_diff"] == 0
            stats["checks"] += 1
            stats["layout changed winner"] += int(q["base"]["winner"] != q["layout"]["winner"])
            stats["layout changed logits"] += q["changed_logits"]
            stats["differences from original winner"] += int(x["live"]["winner"] != q["base"]["winner"])
            for variant in ["base", "layout"]:
                step = q[variant]
                for token in targets[x["i"]]:
                    raw, score = step["tokens"][str(token)]
                    out.append(
                        [
                            scenario,
                            x["mode"],
                            x["i"],
                            x["frame"],
                            x["step"],
                            q["mode"],
                            variant,
                            q["rows"],
                            q["slot"],
                            int(pos < 2),
                            token,
                            raw,
                            score,
                            step["winner"],
                            step["margin"],
                            q["changed_logits"],
                        ]
                    )
    print(scenario, dict(stats))
with open("winner-scores.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "scenario load id frame codebook comparison layout rows slot original_slot token logit score winner margin different_logits".split()
    )
    w.writerows(out)
