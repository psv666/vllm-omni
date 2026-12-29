"""Recompute the paired startup study using Python's standard library."""

import csv, gzip, json, statistics as st, sys, math, hashlib, wave
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

ROOT = Path(__file__).resolve().parent
LOADS = ["trace", "c4", "c5", "c32"]
POINTS = {5: (13, 7), 7: (4, 3), 14: (10, 9), 25: (8, 15)}


def validate(d, media=None):
    records = json.loads((d / "records.json").read_text())
    calls = json.loads(gzip.decompress((d / "calls.json.gz").read_bytes()))
    meta = json.loads((d / "deployment.json").read_text())
    expected = 0 if "-r" in d.name else 2
    assert meta["aot_load"] == expected and meta["aot_save"] == 2 - expected and meta["mps_clients"] == 3
    run = {}
    for m in LOADS:
        data = records["first" if m == "trace" else m]
        items = records[m]
        assert len(items) == len(data) == 32
        frames = defaultdict(list)
        shapes = defaultdict(list)
        stop = set()
        order = Counter()
        for call in calls[m]:
            n = call["rows"]
            assert n >= len(call["ids"])
            for slot, (i, c) in enumerate(zip(call["ids"], call["codes"], strict=True)):
                if i in stop:
                    continue
                if c[0] == 2150:
                    stop.add(i)
                    continue
                assert len(c) == 16 and all(0 <= k < 2048 for k in c)
                frames[i].append(c)
                shapes[i].append([n, slot])
        assert set(frames) == stop == set(range(1, 33))
        if m == "trace":
            for mode in ["first", "second", "third"]:
                assert all(u["sha"] == v["sha"] for u, v in zip(items, records[mode], strict=True)), (d, m, mode)
        run[m] = []
        for i, (r, v) in enumerate(zip(items, data, strict=True), 1):
            assert r["id"] == v["id"] == i and r["finish"] == "stop"
            length = round(r["dur"] * 24000)
            assert length == sum(round(dur * 24000) for _, dur in r["packets"]) == 1920 * len(frames[i]) - 555
            assert math.isclose(r["latency"], r["packets"][-1][0])
            if media:
                path = media / d.name / ("first" if m == "trace" else m) / f"{i:02d}.wav"
                with wave.open(str(path), "rb") as w:
                    assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (
                        1,
                        2,
                        24000,
                        length,
                    )
                    assert hashlib.sha256(w.readframes(length)).hexdigest() == v["sha"]
            run[m].append(dict(v, codes=frames[i], shape=shapes[i]))
    return run


def metrics(a, b):
    exact = resid = pcm = length = wer = 0
    details = []
    for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
        exact += x["codes"] == y["codes"]
        resid += [v[1:] for v in x["codes"]] == [v[1:] for v in y["codes"]]
        length += x["dur"] == y["dur"]
        pcm += x["sha"] == y["sha"]
        first = next(
            (
                [j, k, r, s]
                for j, (u, v) in enumerate(zip(x["codes"], y["codes"]), 1)
                for k, (r, s) in enumerate(zip(u, v))
                if r != s
            ),
            [],
        )
        wer += x.get("wer") != y.get("wer")
        details.append(
            (
                i,
                x.get("wer"),
                y.get("wer"),
                round((y["dur"] - x["dur"]) * 1000),
                int(x["sha"] == y["sha"]),
                int(x["codes"] == y["codes"]),
                *(first or [""] * 4),
            )
        )
    return [exact, resid, pcm, length, wer], details


def stats(values):
    return dict(
        mean=st.mean(values), sd=st.stdev(values) if len(values) > 1 else None, low=min(values), high=max(values)
    )


def main():
    media = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    runs = {p.name: validate(p, media) for p in sorted(ROOT.glob("*-r?")) if (p / "deployment.json").exists()}
    if not runs:
        return
    tabs = {}
    pair_rows = []
    keyrows = []
    for mode in LOADS:
        print(mode)
        tab = tabs[mode] = {}
        scores = {}
        for name, run in runs.items():
            seq = run[mode]
            assert all(x["text_match"] and x["finish"] == "stop" for x in seq)
            focus = []
            for i, (f, k) in POINTS.items():
                x = seq[i - 1]
                keyrows.append([mode, name, i, f, k, *x["shape"][f - 1], x["codes"][f - 1][k], x.get("wer")])
                focus.append(x["codes"][f - 1][k])
            if all("wer" in x for x in seq):
                scores[name] = st.mean(x["wer"] for x in seq) * 100
            print(name, round(scores[name], 4) if name in scores else "-", focus)
        for label in ["base", "head"]:
            ids = [n for n in runs if n.startswith(label)]
            diffs = [metrics(runs[a][mode], runs[b][mode])[0] for a, b in combinations(ids, 2)]
            if diffs:
                tab[label + "_within"] = [stats(x) for x in zip(*diffs)]
                print(
                    label,
                    "within exact, residual, PCM, length, WER changes",
                    *[round(st.mean(x), 2) for x in zip(*diffs)],
                )
            if scores and all(n in scores for n in ids) and ids:
                tab[label] = stats([scores[n] for n in ids])
        paired = []
        deltas = []
        for j in range(1, 6):
            x, y = f"base-r{j}", f"head-r{j}"
            if x not in runs or y not in runs:
                continue
            v, details = metrics(runs[x][mode], runs[y][mode])
            pair_rows.extend([[mode, j, *r] for r in details])
            paired.append(v)
            if x in scores and y in scores:
                deltas.append(scores[y] - scores[x])
            print("pair", j, v)
        if paired:
            tab["paired"] = [stats(x) for x in zip(*paired)]
        if deltas:
            tab["delta_pp"] = stats(deltas)
            tab["deltas_pp"] = deltas
            tab["wer_percent"] = scores
            tab["avg_abs_within_pp"] = {
                l: st.mean(
                    abs(scores[x] - scores[y]) for x, y in combinations([k for k in scores if k.startswith(l)], 2)
                )
                for l in ["head", "base"]
                if sum(k.startswith(l) for k in scores) > 1
            }
            print("WER delta pp", deltas, "summary", tab["delta_pp"])
    for name, header, rows in [
        (
            "pairs",
            "mode replicate id base_wer head_wer delta_ms same_pcm same_codes first_frame first_codebook base_code head_code",
            pair_rows,
        ),
        ("focus", "mode run id frame codebook graph_rows slot token wer", keyrows),
    ]:
        with open(name + ".csv", "w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(rows)
    Path("summary.json").write_text(json.dumps(tabs, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
