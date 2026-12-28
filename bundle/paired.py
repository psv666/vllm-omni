"""Pair by the fixed SeedTTS ordinal, including each sample whose duration changed."""

import itertools
import json
from collections import Counter, defaultdict
from statistics import mean, median

from verify import ROOT, load, metrics, read, wer

import sys

P = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "ablation")
TAGS = ["base", "sampler", "layout", "head"]


def run(tag):
    d = P / tag
    rounds = [read(d / (mode + ".json")) for mode in ["first", "second", "third"]]
    first = rounds[0]
    out = {
        "c1": metrics(sum(rounds, [])),
        "rtfs": [metrics(x)[0] for x in rounds],
        "wer": wer(first),
        "stable_pcm": sum(len({u["sha"] for u in pair}) == 1 for pair in zip(*rounds)),
    }
    for m in ["trace", "c4", "c5"]:
        data = read(d / (m + ".json"))
        calls = load(d / (m + "-calls.json.gz"))
        frames = defaultdict(list)
        stopped = set()
        tail = Counter()
        frame_times = []
        for c in calls:
            for i, codes in zip(c["ids"], c["codes"], strict=True):
                # Async scheduling may already have issued a step after codec EOS.
                if i in stopped:
                    tail[i] += 1
                elif codes[0] == 2150:
                    stopped.add(i)
                else:
                    assert 0 <= codes[0] < 2048
                    if m == "trace":
                        assert len(c["ids"]) == 1
                        frame_times.append(c["ms"])
                    assert all(0 <= v < 2048 for v in codes[1:])
                    frames[i].append(codes)
        assert set(frames) == stopped == set(range(1, 33))
        counts = Counter((len(c["ids"]), c["rows"]) for c in calls)
        times = frame_times if m == "trace" else [c["ms"] for c in calls]
        count = Counter(round(r["dur"] * 24000) - 1920 * len(frames[r["id"]]) for r in data)
        print(tag, m, "samples minus frames x 1920", dict(count))
        assert count == {-555: 32}, (tag, m, count)
        out[m] = dict(
            median_ms=median(times),
            mean_ms=mean(times),
            count=len(times),
            after_eos=sum(tail.values()),
            rows={str(k): n for k, n in counts.items()},
            frames=sum(map(len, frames.values())),
            wer=wer(data),
            stop=len(data),
            text_match=sum(r["text_match"] for r in data),
            same_pcm_first=sum(a["sha"] == b["sha"] for a, b in zip(data, first)),
            pcm_offsets=dict(count),
            latencies=metrics(data),
        )
        out[m]["samples"] = {
            r["id"]: dict(
                codes=frames[r["id"]],
                duration=r["dur"],
                wer=r.get("wer", first[r["id"] - 1].get("wer")),
                hash=r["sha"],
            )
            for r in data
        }
    return out


def pair(a, b):
    matched = equal = unequal = total = diff = audio = lengths = 0
    changes = []
    wd = []
    first_diff = []
    for i in range(1, 33):
        u, v = a[i], b[i]
        x = u["codes"]
        y = v["codes"]
        matched += int(x == y)
        audio += int(u["hash"] == v["hash"])
        equal += int([row[1:] for row in x] == [row[1:] for row in y])
        lengths += int(u["duration"] == v["duration"])
        if u["duration"] != v["duration"]:
            changes.append((i, round((v["duration"] - u["duration"]) * 1000)))
        if u["wer"] != v["wer"]:
            wd.append((i, u["wer"], v["wer"]))
        for j, (r, s) in enumerate(zip(x, y)):
            total += 15
            diff += sum(p != q for p, q in zip(r[1:], s[1:]))
            if r != s and (not first_diff or first_diff[-1][0] != i):
                first_diff.append((i, j, "CB0" if r[0] != s[0] else "residual"))
        unequal += abs(len(x) - len(y))
    return dict(
        exact_all=matched,
        exact_residual=equal,
        pcm_equal=audio,
        aligned_residual_tokens=total,
        mismatches=diff,
        extra_frames=unequal,
        same_duration=lengths,
        changes=changes,
        wer_changes=wd,
        first_difference=first_diff,
    )


def main():
    runs = {tag: run(tag) for tag in TAGS if (P / tag / "c5-calls.json.gz").exists()}
    pairs = {}
    for a, b in itertools.combinations(runs, 2):
        for m in ("trace", "c4", "c5"):
            p = pair(runs[a][m]["samples"], runs[b][m]["samples"])
            pairs[a + "-" + b + "-" + m] = p
            print(a, b, m, p["exact_residual"], p["same_duration"], len(p["wer_changes"]))
    for obj in runs.values():
        for mode in ("trace", "c4", "c5"):
            del obj[mode]["samples"]
    print(json.dumps(dict(runs=runs, pairs=pairs), separators=(",", ":")))


if __name__ == "__main__":
    main()
