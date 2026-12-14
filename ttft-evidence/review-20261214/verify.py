"""Offline verification for the Qwen3-Omni Ascend review bundle (Python 3.10+)."""
import base64
import hashlib
import io
import json
import math
import statistics
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def pcm(data):
    with wave.open(io.BytesIO(data), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
        return audio.readframes(audio.getnframes())


def check_stream(item):
    folder = ROOT / item["files"]
    rec = read(folder / "result.json")
    wire = folder / "received-sse.jsonl"
    assert sha(wire.read_bytes()) == item["wire_sha256"]
    parts, text, stops, arrivals = [], [], [], []
    done = False
    for row in lines(wire):
        line = row["wire"].strip()
        if not line:
            continue
        assert line.startswith("data:") and not done
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        event = json.loads(data)
        assert event["id"] == item["request_id"]
        for choice in event.get("choices", []):
            if choice.get("finish_reason"):
                stops.append(choice["finish_reason"])
            delta = choice.get("delta") or {}
            content = delta.get("content")
            encoded = (delta.get("audio") or {}).get("data")
            if event.get("modality") == "audio" or delta.get("role") in ("assistant_audio", "audio"):
                encoded = content or encoded
            elif content:
                text.append(content)
            if encoded:
                raw = base64.b64decode(encoded, validate=True)
                i = len(parts)
                packet = rec["packets"][i]
                assert sha(raw) == packet["wire_sha256"]
                part = pcm(raw) if raw.startswith(b"RIFF") else raw
                assert part == pcm((folder / f"packet-{i:03d}.wav").read_bytes())
                assert packet["frames"] * 2 == len(part) and sha(part) == packet["pcm_sha256"]
                assert row["elapsed_seconds"] == packet["received_seconds"]
                arrivals.append(row["elapsed_seconds"])
                parts.append(part)
    assert arrivals == sorted(arrivals) and len(parts) == len(rec["packets"]) == item["packets"]
    assert done and stops == ["stop"] and "".join(text) == rec["text"] and text
    assert b"".join(parts) == pcm((folder / "final.wav").read_bytes())
    assert sha(b"".join(parts)) == item["pcm_sha256"] == rec["pcm_sha256"]
    deficit = max(t - arrivals[0] - sum(map(len, parts[:i])) / 48000 for i, t in enumerate(arrivals))
    assert math.isclose(deficit, item["audio_underrun_s"], abs_tol=1e-9)
    assert (deficit <= 0.1) == item["audio_continuity_ok"]
    assert any(item["request_id"] in row for row in item["omni_timing"])


def archive(name, count, arms, summary):
    folder = ROOT / name
    runs = {}
    for group in read(folder / "groups.json"):
        label = group["label"]
        if label not in runs:
            runs[label] = lines(folder / (label + ".jsonl"))
        selected = [row for row in runs[label] if row["concurrency"] == group["concurrency"]]
        assert len(selected) == group["requests"]
        assert all(r["received_done"] and r["finish_reasons"] == ["stop"] and r["audio_frames"] > 0 for r in selected)
        assert math.isclose(statistics.mean(r["ttft_seconds"] for r in selected), group["mean_ttft_seconds"])
    assert sum(map(len, runs.values())) == count
    scores = lines(folder / "quality.jsonl")
    for arm, key in arms:
        cohort = [x for x in scores if x["arm"] == arm]
        timed = [x for x in runs[key] if x["concurrency"] == 32]
        assert len(cohort) == len(timed) == 1088
        for i, (a, b) in enumerate(zip(cohort, timed)):
            assert a["position"] == b["position"] == i
            assert a["pcm_sha256"] == b["pcm_sha256"] and a["input_hash"] == b["input_hash"]
        for metric in ["wer", "sim"]:
            assert math.isclose(statistics.mean(s[metric] for s in cohort), summary[arm][metric])
    print(name, count, "timed rows and 2,176 quality records verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = row.split("  ", 1)
        assert sha((ROOT / path).read_bytes()) == digest, path
    archive("archive", 14756, [("control", "timing-1-dense"), ("candidate", "final-default")],
            read(ROOT.parent / "review-followup-20261207/ablation/current-quality.json"))
    archive("four-frame", 8568, [("base", "first-base"), ("head", "first-head")],
            read(ROOT.parent / "acceptance-20261203/summary.json")["quality"])
    for index in sorted(ROOT.glob("*/streams.json")):
        streams = read(index)
        for item in streams:
            check_stream(item)
        print(index.parent.name, len(streams), "streams,", sum(x["packets"] for x in streams), "packets verified")
    import subprocess
    import sys

    folder = ROOT / "matrix"
    for command, expected in (("summarize.py", "summary.json"), ("table.py", "RESULTS.md")):
        result = subprocess.check_output([sys.executable, str(folder / command)], text=True)
        if expected.endswith(".json"):
            assert json.loads(result) == read(folder / expected)
        else:
            assert result == (folder / expected).read_text()
    matrix = read(folder / "groups.json")
    assert list(matrix) == "1A 1D 1B 1C 2C 2B 2D 2A".split()
    for label, trial in matrix.items():
        assert trial["runtime"]["prefix_caching"] == (label[-1] in "CD")
        assert (trial["runtime"]["graph_mode"] == "PIECEWISE") == label.endswith("A")
        assert trial["revision"].startswith("c39caa99" if label.endswith("D") else "2b4804e0")
        probe = read(folder / (label + "-probe.json"))
        assert [r["cached_tokens"] for r in probe] == trial["probe_cached_tokens"]
        assert trial["probe_cached_tokens"] == ([0] + [128] * 5 if label[-1] in "CD" else [0] * 6)
    assert len(read(folder / "streams.json")) == 40
    assert len(lines(folder / "quality.jsonl")) == 2736
    print("Matrix verified across 8 launches, 2,736 timed and scored rows and 48 cache probe requests")
