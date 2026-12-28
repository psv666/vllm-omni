"""Verify a downloaded PR #13096 evidence bundle with the Python standard library."""

import gzip
import hashlib
import json
import math
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MEDIA = Path(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else None


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


def metrics(rows):
    total = sum(r["e2e"] for r in rows)
    return [
        mean(r["latency"] / r["dur"] for r in rows),
        len(rows) / total,
        sum(r["dur"] for r in rows) / total,
        *(1000 * mean(r[k] for r in rows) for k in ("ttft", "ttfp", "e2e")),
    ]


def read(p):
    rows = load(p)
    assert [r["id"] for r in rows] == list(range(1, 33)), p
    for r in rows:
        assert r["finishes"] == ["stop"] and r["dur"] > 0 and r["e2e"] >= r["latency"]
        assert math.isclose(r["latency"] / r["dur"], r["rtf"])
        assert math.isclose(r["ttfp"], r["packets"][0][0]) and math.isclose(r["latency"], r["packets"][-1][0])
        assert math.isclose(r["dur"], sum(d for t, d in r["packets"]))
        if MEDIA is not None and p.stem in ("first", "c4", "c5"):
            f = MEDIA / p.parent.relative_to(ROOT) / p.stem / ("%02d.wav" % r["id"])
            with wave.open(str(f)) as w:
                assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 24000, 2)
                assert w.getnframes() == round(r["dur"] * 24000)
                assert hashlib.sha256(w.readframes(w.getnframes())).hexdigest() == r["sha"]
    return rows


def wer(rows):
    return mean(r["wer"] for r in rows) * 100 if all("wer" in r for r in rows) else None


def report(label, a):
    print(label, *(f"{v:.6f}" for v in a))


def high(files, label):
    rounds = []
    for f in files:
        d = load(f)
        a = d["request_audio_metrics"]
        assert len(a) == d["completed"] == 1088 and d["failed"] == 0
        seconds = d["duration"]
        for x, q in zip(a, d["audio_stream_details"], strict=True):
            assert math.isclose(x["audio_duration_s"], sum(q["chunk_sizes_bytes"]) / 48000)
            assert math.isclose(x["audio_latency_s"], q["chunk_arrival_times_s"][-1], abs_tol=1e-5)
        result = [
            mean(x["audio_latency_s"] / x["audio_duration_s"] for x in a),
            1088 / seconds,
            sum(x["audio_duration_s"] for x in a) / seconds,
            *(1000 * mean(d[k]) for k in ("ttfts", "request_audio_ttfp_s", "request_latencies_s")),
        ]
        for value, key in zip(
            result,
            [
                "mean_audio_rtf",
                "request_throughput",
                "audio_throughput",
                "mean_ttft_ms",
                "mean_audio_ttfp_ms",
                "mean_e2el_ms",
            ],
            strict=True,
        ):
            assert math.isclose(value, d[key], rel_tol=1e-5), (value, key, d[key])
        rounds.append(result)
    assert len(rounds) == 2
    report(label, [mean(pair) for pair in zip(*rounds)])


def profile():
    for f in sorted((ROOT / "profile-035").glob("*.json.gz")):
        ev = load(f)["traceEvents"]
        a = [e for e in ev if "_short_kv_attention" in e["name"]]
        b = [e for e in ev if "_sorted_nucleus_gumbel" in e["name"]]
        assert len(a) == 4725 and len(b) == 945
        spans = [r["ts"] + r["dur"] - l["ts"] for l, r in zip(a[::75], b[14::15], strict=True)]
        print("earlier trace", f.name, len(spans), "frames, median ms", median(spans) / 1000)


def calls(f):
    data = load(f)
    frames = defaultdict(list)
    for r in data:
        assert 0 < len(r["ids"]) <= r["rows"] and r["ms"] >= 0
        for i, c in zip(r["ids"], r["codes"], strict=True):
            assert len(c) == 16
            frames[i].append(c)
    assert sorted(frames) == list(range(1, 33))
    print(
        f.parent.name,
        f.name,
        "calls",
        len(data),
        "active/padded",
        dict(Counter((len(t["ids"]), t["rows"]) for t in data)),
        "median call ms",
        median(r["ms"] for r in data),
    )
    return frames


def main():
    profile()
    print("RTF  requests/s  audio s/s  TTFT ms  first audio ms  E2E ms")
    for group in ["serving", "ablation", "shared"]:
        scores = {}
        for d in sorted((ROOT / group).glob("*")):
            if d.name == "shadow" or not (d / "third.json").is_file():
                continue
            rounds = [read(d / (k + ".json")) for k in ("first", "second", "third")]
            rows = sum(rounds, [])
            report(f"{group} {d.name} C1", metrics(rows))
            scores[d.name] = [mean(x["rtf"] for x in each) for each in zip(*rounds)]
            print("first round WER %", wer(rounds[0]), "text matches", sum(r["text_match"] for r in rows))
            if group == "serving" and d.name != "S-ref":
                for c in (32, 64):
                    high(sorted(d.glob("*-c%d.json.gz" % c)), f"{d.name} C{c}")
            if group in ("ablation", "shared"):
                for mode in ("trace", "c4", "c5"):
                    a = read(d / (mode + ".json"))
                    calls(d / (mode + "-calls.json.gz"))
                    print(
                        "text matches",
                        sum(r["text_match"] for r in a),
                        "WER %",
                        wer(a),
                        "audio seconds",
                        sum(r["dur"] for r in a),
                    )
        if "head" in scores:
            for name in scores:
                if name != "head":
                    print(
                        "lower RTF head vs",
                        name,
                        sum(a < b for a, b in zip(scores["head"], scores[name])),
                        "/ 32",
                    )


if __name__ == "__main__":
    main()
