import gzip
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from summarize import underrun, pct

root = Path(__file__).resolve().parent
run = root / "runs" / "diag-fixed25"
result = json.loads((run / "result.json").read_bytes())
records = {}
for rid, stateful, fallback in re.findall(r"PR11347_CODEC_PATH (\S+) (\d+) (\d+)", (run / "server.log").read_text(errors="replace")):
    assert rid not in records, rid
    records[rid] = (int(stateful), int(fallback))
items = result["seed_tts_wer_eval_items"]
streams = result["audio_stream_details"]
assert result["completed"] == result["seed_tts_content_evaluated"] == result["seed_tts_sim_evaluated"] == len(items) == len(streams) == 1088
assert len(set(i["request_id"] for i in items)) == len(items)
rows = []
matched = set()
for item, packets in zip(items, streams, strict=True):
    key = "chatcmpl-" + item["request_id"]
    keys = [k for k in records if k == key or k.startswith(key+"-")]
    assert len(keys) == 1 and keys[0] not in matched, keys
    matched.add(keys[0])
    ns, nf = records[keys[0]]
    assert ns + nf > 0
    mode = "mixed" if ns and nf else "stateful" if ns else "windowed"
    rows.append(dict(utterance_id=item["utterance_id"], path=mode, stateful_chunks=ns, windowed_chunks=nf,
                     wer=item["wer"], sim=item["sim"], underrun_ms=1000*underrun(packets)))
assert len(records) == 1088+64
def stats(group):
    return dict(n=len(group), wer_percent=100*statistics.mean(r["wer"] for r in group),
                sim=statistics.mean(r["sim"] for r in group), underrun_p99_ms=pct([r["underrun_ms"] for r in group],.99))
summary = {"allocation": (root/"allocation.txt").read_text().strip(), "starts":1,
           "matched":len(matched), "warmups":len(records)-len(matched), "all":stats(rows),
           "cohorts":{mode:stats([r for r in rows if r["path"]==mode]) for mode in sorted(set(r["path"] for r in rows))},
           "fallback_share_percent":100*sum(r["windowed_chunks"]>0 for r in rows)/len(rows),
           "result_sha256":hashlib.sha256((run/"result.json").read_bytes()).hexdigest(),
           "utterance_order_sha256":hashlib.sha256("\n".join(r["utterance_id"] for r in rows).encode()).hexdigest()}
assert abs(summary["all"]["wer_percent"]/100-result["seed_tts_content_error_mean"])<1e-6
assert abs(summary["all"]["sim"]-result["seed_tts_sim_mean"])<1e-6
(root/"cohorts.json").write_text(json.dumps(summary,indent=2)+"\n")
with gzip.open(root/"requests.jsonl.gz","wt",encoding="utf-8") as f:
    for row in rows: f.write(json.dumps(row,separators=(",",":"))+"\n")
print(json.dumps(summary))
