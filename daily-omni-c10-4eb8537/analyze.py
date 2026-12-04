import csv
import hashlib
import html
import json
import math
import statistics
from pathlib import Path

from verify import check

root=Path(__file__).resolve().parent
arms=["base","head"]
def pct(xs, p):
    ordered=sorted(xs); pos=(len(xs)-1)*p
    return ordered[math.floor(pos)]*(1-pos%1)+ordered[math.ceil(pos)]*(pos%1)
def describe(xs):
    return {"mean":statistics.mean(xs),"p50":pct(xs,.50),"p90":pct(xs,.90),"p95":pct(xs,.95),"p99":pct(xs,.99)}
def table(head,rows):
    return "<table><thead><tr>"+"".join(f"<th>{html.escape(str(c))}</th>" for c in head)+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(c))}</td>" for c in row)+"</tr>" for row in rows)+"</tbody></table>"

def main():
    data={a:check(a,root) for a in arms}
    population=json.loads((root/"manifest.json").read_text())
    rows=json.loads((root/"sample.json").read_bytes())
    ms={a:[x*1000 for x in data[a]["ttfts"]] for a in arms}
    metrics={a:describe(ms[a]) for a in arms}
    for a in arms:
        for k in ("p50","p90","p95","p99"):
            if f"{k}_ttft_ms" in data[a]:
                assert abs(metrics[a][k]-data[a][f"{k}_ttft_ms"])<.001
    comparison=[{"metric":k,"base_ms":v,"head_ms":metrics["head"][k],"delta_ms":metrics["head"][k]-v,
                 "delta_percent":100*(metrics["head"][k]/v-1)} for k,v in metrics["base"].items()]
    observations=[]
    for i,(row,source_id) in enumerate(zip(rows,population["ordered_indices_zero_based"],strict=True)):
        observations.append({"order":i,"qa_row":source_id,"task_type":row["Type"],"duration":row["video_duration"],
                             "video_id":row["video_id"],"base_ttft_ms":ms["base"][i],"head_ttft_ms":ms["head"][i],
                             "base_text":data["base"]["generated_texts"][i],"head_text":data["head"]["generated_texts"][i]})
    with (root/"paired-ttft.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(observations[0])); w.writeheader();w.writerows(observations)
    result={"base":"1aba81a88615c50122209095910b39dc24412ed1","head":"4eb853730c80f5d0b8e24e6cd323295adc7506b7",
            "data":population["sample_sha256"],"hardware":(root/"allocation.txt").read_text().strip(),
            "comparison":comparison,"per_duration":{},"arms":{}}
    for a in arms:
        d=data[a]; result["arms"][a]={"samples":d["num_ttft_samples"],"failed":d["failed"],"concurrency":d["max_concurrency"],
            "audio_samples":d["num_audio_ttfp_samples"],"accuracy":d.get("daily_omni_accuracy"),"ttft_ms":metrics[a],
            "result_sha256":hashlib.sha256((root/f"{a}-run/result.json").read_bytes()).hexdigest(),
            "start":(root/f"{a}-run/start.txt").read_text().strip(),"end":(root/f"{a}-run/end.txt").read_text().strip()}
    for key in sorted({row["video_duration"] for row in rows}):
        indices=[i for i,row in enumerate(rows) if row["video_duration"]==key]
        result["per_duration"][key]={"n":len(indices),**{a:describe([ms[a][i] for i in indices]) for a in arms}}
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    table_rows=[[d["metric"].upper(),f'{d["base_ms"]:.2f}',f'{d["head_ms"]:.2f}',f'{d["delta_percent"]:+.1f}%'] for d in comparison]
    strata=[[s["task_type"],s["duration"],s["population"],s["selected"]] for s in population["strata"]]
    timing=table(["TTFT","Base (ms)","Head (ms)","Head vs Base"],table_rows)
    duration=table(["Duration","Questions","Base mean (ms)","Head mean (ms)"],[[k,v["n"],f'{v["base"]["mean"]:.2f}',f'{v["head"]["mean"]:.2f}'] for k,v in result["per_duration"].items()])
    style="body{font:16px/1.5 system-ui;background:#f3f6f6;color:#1d3341;margin:0}main{max-width:850px;padding:2.5rem;margin:2.5rem auto;background:white}h1{font-size:2.25rem}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.55rem;border-bottom:1px solid #cbd8da}th:first-child,td:first-child{text-align:left}th{background:#edf3f2}summary{cursor:pointer}@media(max-width:650px){main{margin:0;padding:1rem}}"
    details="Daily-Omni audiovisual questions with text-only streaming responses. Seed 42, 100 questions drawn without replacement in proportion to question type and video duration. Both deployments saw the same request order and 10 warmup requests. The same head benchmark client timed the first generated text token. Media were supplied as local file URLs. One fresh service start per deployment on the same two NVIDIA L20X GPUs, Base followed by Head."
    (root/"dashboard.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Daily-Omni · text TTFT</title><style>{style}</style><main><h1>Daily-Omni · text TTFT at concurrency 10</h1><p>{details}</p><p>Base <code>1aba81a886</code> · upstream default. Head <code>4eb853730c</code> · opt-in throughput profile.</p>{timing}<h2>Mean latency by video duration</h2>{duration}<h2>Sample composition</h2>{table(["Question type","Duration","Population","Selected"],strata)}<p>P99 is estimated from 100 requests per deployment. Milliseconds are client wall-clock time and include server queuing and multimodal input processing.</p></main></html>',encoding="utf-8")
    print(json.dumps(comparison))
if __name__=="__main__":main()
