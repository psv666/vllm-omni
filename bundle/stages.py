"""Warm C1 server stage spans and client E2E. All numbers are in ms."""

from statistics import median

from verify import ROOT, load, read

for group in ("serving", "ablation", "shared"):
    for f in sorted((ROOT / group).glob("*/stage-ms.json")):
        a = load(f)
        clients = {m: read(f.parent / (m + ".json")) for m in ("first", "second", "third")}
        assert len(a) == 96
        for q in a:
            q["E2E"] = 1000 * clients[q["mode"]][q["id"] - 1]["e2e"]
        print(group, f.parent.name, "observations / P50 / max")
        for key in ["E2E", "total", "preprocess", "engine", "0", "1", "2", "0->1", "1->2"]:
            v = [q[key] for q in a if key in q]
            if v:
                print(key, len(v), round(median(v), 3), round(max(v), 3))
