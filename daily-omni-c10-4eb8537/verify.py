import hashlib,json,math,statistics,sys
from pathlib import Path
def check(arm,root):
    d = json.loads((root/f"{arm}-run/result.json").read_bytes())
    data = (root/"sample.json").read_bytes()
    manifest = json.loads((root/"manifest.json").read_bytes())
    assert hashlib.sha256(data).hexdigest()==manifest["sample_sha256"]
    rows = json.loads(data)
    assert d["completed"]==d["num_ttft_samples"]==d["daily_omni_evaluated_ok"]==100
    assert d["failed"]==0 and d["max_concurrency"]==10 and d["num_audio_ttfp_samples"]==0
    assert len(d["ttfts"])==len(d["daily_omni_eval_items"])==len(d["generated_texts"])==100
    for item,row,ttft,answer in zip(d["daily_omni_eval_items"],rows,d["ttfts"],d["generated_texts"],strict=True):
        assert (item["video_id"],item["task_type"],item["gold"])==(row["video_id"],row["Type"],row["Answer"]), (item,row)
        assert math.isfinite(ttft) and ttft>0 and answer.strip()
    assert math.isclose(d["mean_ttft_ms"],statistics.mean(d["ttfts"])*1000,abs_tol=.001)
    print(arm, "100 TTFT samples, 100 text responses, no audio TTFP samples", d["mean_ttft_ms"])
    return d
if __name__=="__main__":
    check(sys.argv[1],Path(__file__).resolve().parent)
