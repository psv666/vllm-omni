import hashlib
import json
import math
import re
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent

def pct(xs, p):
    seq = sorted(xs)
    i = p * (len(seq) - 1)
    j = math.floor(i)
    return seq[j] + (seq[math.ceil(i)] - seq[j]) * (i - j)

def underrun(item):
    elapsed = item["chunk_arrival_times_s"]
    sizes = item["chunk_sizes_bytes"]
    assert elapsed and len(elapsed) == len(sizes)
    byte_rate = item["sample_rate"] * item["sample_width"] * item["channels"]
    first = elapsed[0]
    balance = worst = 0.0
    for t, size in zip(elapsed, sizes, strict=True):
        worst = max(worst, t - first - balance)
        balance += size / byte_rate
    return worst

KEYS = {
    "req_s": "request_throughput",
    "rtf": "mean_audio_rtf",
    "rtf_p99": "p99_audio_rtf",
    "ttft_ms": "mean_ttft_ms",
    "ttft_p99_ms": "p99_ttft_ms",
    "tpot_ms": "mean_tpot_ms",
    "tpot_p99_ms": "p99_tpot_ms",
    "ttfp_ms": "mean_audio_ttfp_ms",
    "ttfp_p99_ms": "p99_audio_ttfp_ms",
    "e2e_ms": "mean_e2el_ms",
    "audio_s": "mean_audio_duration_s",
    "wer": "seed_tts_content_error_mean",
    "sim": "seed_tts_sim_mean",
}

def describe(source):
    data = json.loads(source.read_bytes())
    run = source.parent.name
    assert data["completed"] == data["seed_tts_content_evaluated"] == data["seed_tts_sim_evaluated"] == 1088, run
    assert data.get("failed", 0) == 0, run
    assert data["num_ttft_samples"] == data["num_tpot_samples"] == 1088, run
    out = {k: data.get(v) for k, v in KEYS.items()}
    records = data.get("audio_stream_details", [])
    available = [x for x in records if x and x["chunk_arrival_times_s"]]
    out["measured"] = {k: data[k] for k in ("completed", "num_tpot_samples", "seed_tts_content_evaluated",
                                             "seed_tts_sim_evaluated")}
    out["packet_coverage"] = len(available)
    if available:
        underrun_s = [underrun(x) for x in available]
        out["underrun_p99_ms"] = 1000 * pct(underrun_s, .99)
        out["continuity_100ms"] = stats.mean(u <= .1 for u in underrun_s)
        out["first_packet_ms"] = 1000 * stats.mean(x["chunk_arrival_times_s"][0] for x in available)
    stages = defaultdict(list)
    for request in data.get("request_stage_metrics", []):
        if request:
            for stage, metrics in request.items():
                stages[stage].append(metrics)
    stage_keys = ("vllm_queued_ms", "vllm_prefill_ms", "vllm_decode_ms", "stage_gen_time_ms",
                  "orchestrator_dispatch_wait_ms", "rx_in_flight_time_ms", "num_tokens_out", "audio_duration_s")
    out["stage"] = {stage: {k: stats.mean(r[k] for r in rows if r.get(k) is not None)
                             for k in stage_keys if any(row.get(k) is not None for row in rows)}
                    for stage, rows in stages.items()}
    out["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    table = data.get("seed_tts_wer_eval_items") or []
    if table:
        assert len(table) == 1088 and len({row["utterance_id"] for row in table}) == 1088, run
        out["request_order_sha256"] = hashlib.sha256(
            chr(10).join(str(r["utterance_id"]) for r in table).encode()
        ).hexdigest()
    return out, data

def grouped(run, data):
    lines = (run / "server.log").read_text(encoding="utf-8", errors="replace")
    records = defaultdict(list)
    for rid, a, b in re.findall(r"PR11347_CODEC_PATH ([^\s]+) (\d+) (\d+)", lines):
        records[rid].append((int(a), int(b)))
    cohorts = defaultdict(list)
    matched = []
    items = data["seed_tts_wer_eval_items"]
    for item in items:
        rid = "chatcmpl-" + item["request_id"]
        if rid in records:
            matches = records[rid]
        else:
            near = [v for k, v in records.items() if k.startswith(rid + "-")]
            matches = [r for v in near for r in v]
        if len(matches) != 1:
            matched.append((item["request_id"], len(matches)))
            cohorts["unmatched"].append(item)
            continue
        n_stateful, n_fallback = matches[0]
        mode = "stateful_only" if n_stateful and not n_fallback else "fallback_only" if n_fallback and not n_stateful else "mixed"
        cohorts[mode].append(item)
    return {"records": sum(map(len, records.values())), "unmatched_examples": matched[:8],
            "cohorts": {mode: {"n": len(group), "wer": stats.mean(r["wer"] for r in group),
                                "sim": stats.mean(r["sim"] for r in group), "sim_coverage": sum("sim" in r for r in group)}
                        for mode, group in cohorts.items()}}

def main():
    runs = {}
    groups = defaultdict(list)
    path_stats = {}
    for source in sorted((root / "runs").glob("*/result.json")):
        run = source.parent.name
        row, data = describe(source)
        runs[run] = row
        groups[run.split("-")[0]].append(row)
        if run.startswith("diag-"):
            path_stats[run] = grouped(source.parent, data)
    keep = [*KEYS, "underrun_p99_ms", "continuity_100ms"]
    aggregate = {group: {k: stats.mean(r[k] for r in rs if r.get(k) is not None) for k in keep
                         if any(r.get(k) is not None for r in rs)} for group, rs in groups.items()}
    summary = {"runs": runs, "aggregate": aggregate, "path_stats": path_stats}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "path_stats": path_stats}, indent=2))

if __name__ == "__main__":
    main()
