"""Paired C64 request bootstrap, conditional on a single pair of launches."""
import json
import random
import statistics
from pathlib import Path

rows = list(map(json.loads, Path(__file__).with_name("quality.jsonl").read_text().splitlines()))
report = {}
for launch in ("1", "2"):
    selected = [[r for r in rows if r["arm"] == launch + arm and r["concurrency"] == 64] for arm in "AD"]
    a, d = selected
    assert len(a) == len(d) == len(set(r["input_hash"] for r in a)) == 192
    assert all(x["input_hash"] == y["input_hash"] for x, y in zip(a, d))
    report[launch] = {}
    for metric in ("wer", "sim"):
        delta = [y[metric] - x[metric] for x, y in zip(a, d)]
        rng = random.Random(42)
        draws = sorted(sum(rng.choices(delta, k=192)) / 192 for _ in range(10000))
        report[launch][metric] = dict(base=statistics.mean(x[metric] for x in a),
                                      head=statistics.mean(x[metric] for x in d),
                                      delta=statistics.mean(delta), interval=[draws[249], draws[9749]])
print(json.dumps(report, indent=2))
