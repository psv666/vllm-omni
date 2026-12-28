"""Print warm C1 latency percentiles in ms, and C32/64 playback deficits."""

from statistics import median
from statistics import quantiles
from verify import ROOT, read, load

for group in ("serving", "ablation", "shared"):
    for d in sorted((ROOT / group).iterdir()):
        if not d.is_dir() or d.name == "shadow":
            continue
        rows = sum([read(d / (mode + ".json")) for mode in ("first", "second", "third")], [])
        print(group, d.name, len(rows), "requests")
        for key in ["ttft", "ttfp", "latency", "e2e"]:
            values = [r[key] * 1000 for r in rows]
            print(key, "median, max", round(median(values), 3), round(max(values), 3))
        trace = d / "trace-calls.json.gz"
        if trace.exists():
            seen = set()
            times = []
            for call in load(trace):
                i = call["ids"][0]
                if call["codes"][0][0] == 2150:
                    seen.add(i)
                if i not in seen:
                    times.append(call["ms"])
            print("predictor frames", len(times), "median, max", round(median(times), 4), round(max(times), 4))
        for c in (32, 64):
            gaps = []
            exact = 0
            for f in sorted(d.glob(f"*-c{c}.json.gz")):
                data = load(f)
                exact += sum(data["text_match"])
                for stream in data["audio_stream_details"]:
                    elapsed = 0
                    gap = 0
                    start = stream["chunk_arrival_times_s"][0]
                    for t, b in zip(stream["chunk_arrival_times_s"], stream["chunk_sizes_bytes"], strict=True):
                        gap = max(gap, t - start - elapsed)
                        elapsed += b / 48000
                    gaps.append(gap * 1000)
            if gaps:
                gaps.sort()
                print(
                    c,
                    len(gaps),
                    "text matches",
                    exact,
                    "over 100 ms",
                    sum(v > 100 for v in gaps),
                    "p99 (linear interpolation)",
                    round(quantiles(gaps,n=100,method="inclusive")[-1], 3),
                )
