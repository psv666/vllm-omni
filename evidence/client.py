import base64
import hashlib
import io
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path

import requests

E = Path(__file__).resolve().parent.parent / "bundle"
src = Path(os.environ["SEED_TTS_ROOT"]) / "en"
model = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
lines = [line.split("|") for line in (src / "meta.lst").read_text().splitlines()]
lookup = {hashlib.sha256(line[0].encode()).hexdigest(): line for line in lines}
order = json.loads((E / "order.json").read_text())
manifest = {group: [[s["stratum"], *lookup[s["dataset_key_sha256"]]] for s in seq] for group, seq in order.items()}
bench_body = json.loads((E / "sampling.json").read_text())
system = (E / "system.txt").read_text()
name, port, mode = sys.argv[1:4]
d = Path("outputs") / name / mode
d.mkdir(parents=True, exist_ok=True)
url = "http://127.0.0.1:" + port
session = requests.Session()
session.trust_env = False


def run(row):
    q, key, ref, wav, prompt = row
    prompt = prompt.strip()
    msg = [dict(role=r, content=[dict(type="text", text=t)]) for r, t in [("system", system), ("user", prompt)]]
    payload = dict(
        model=model,
        messages=msg,
        temperature=0.0,
        max_tokens=2048,
        stream=True,
        stream_options=dict(include_usage=True, continuous_usage_stats=True),
        modalities=["text", "audio"],
        ref_audio="data:audio/wav;base64," + base64.b64encode((src / wav).read_bytes()).decode(),
        ref_text=ref,
        task_type="Base",
        language="English",
        max_new_tokens=2048,
    )
    payload.update(bench_body)
    if mode != "first":
        payload["cache_salt"] = "seedtts-1221-" + mode
    packets = []
    text = ""
    stamps = []
    pcm = b""
    finishes = []
    usage = {}
    done = False
    extra = {}
    rid = hashlib.sha256((name + mode + key).encode()).hexdigest()[:26]
    begin = time.time_ns()
    response_id = None
    st = time.perf_counter()
    with getattr(local, "s", session).post(
        url + "/v1/chat/completions", json=payload, headers={"X-Request-Id": rid}, stream=True, timeout=180
    ) as r:
        if r.status_code != 200:
            raise RuntimeError(r.text)
        for line in r.iter_lines():
            t = time.perf_counter() - st
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            x = json.loads(data)
            if x.get("id"):
                response_id = x["id"]
            if x.get("error"):
                raise ValueError(x)
            for k, v in x.items():
                if ("stage" in k or "metric" in k) and v:
                    extra[k] = v
            if x.get("usage"):
                usage.update(x["usage"])
            for c in x.get("choices", []):
                delta = c.get("delta") or {}
                if c.get("finish_reason"):
                    finishes.append(c["finish_reason"])
                content = delta.get("content") or ""
                audio = (delta.get("audio") or {}).get("data")
                if x.get("modality") == "audio" or audio:
                    if not (audio or content):
                        continue
                    audio_bytes = base64.b64decode(audio or content)
                    if not packets:
                        with wave.open(io.BytesIO(audio_bytes)) as w:
                            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000), (
                                w.getparams()
                            )
                            chunk = w.readframes(w.getnframes())
                    else:
                        assert not audio_bytes.startswith(b"RIFF") and len(audio_bytes) % 2 == 0
                        chunk = audio_bytes
                    if chunk:
                        packets.append([t, len(chunk) / 48000])
                        pcm += chunk
                elif content:
                    text += content
                    stamps.append(t)
    e2e = time.perf_counter() - st
    assert done and pcm and text and "length" not in finishes, (key, done, len(pcm), text, finishes, x)
    with wave.open(str(d / (key + ".wav")), "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        w.writeframes(pcm)
    dur = len(pcm) / 48000
    return dict(
        rid=rid,
        response_id=response_id,
        begin=begin,
        end=time.time_ns(),
        key=key,
        q=q,
        prompt=prompt,
        text=text,
        ttft=stamps[0],
        text_end=stamps[-1],
        ttfp=packets[0][0],
        latency=packets[-1][0],
        e2e=e2e,
        dur=dur,
        rtf=packets[-1][0] / dur,
        sha=hashlib.sha256(pcm).hexdigest(),
        finishes=finishes,
        usage=usage,
        packets=packets,
        extra=extra,
    )


def measure(rows, out):
    res = []
    with (d / (out + ".jsonl")).open("x") as f:
        if mode in ("c4", "c5", "c32") and out == "results":
            from concurrent.futures import ThreadPoolExecutor

            def worker(row):
                if not hasattr(local, "s"):
                    local.s = requests.Session()
                    local.s.trust_env = False
                return run(row)

            pool = ThreadPoolExecutor(int(mode[1:]))
            seq = pool.map(worker, rows)
        else:
            seq = map(run, rows)
        for item in seq:
            res.append(item)
            print(json.dumps(item), file=f, flush=True)
            print(
                len(res),
                item["q"],
                *[round(item[k], 5) for k in ["ttft", "ttfp", "e2e", "dur", "rtf"]],
                item["text"] == item["prompt"],
                item["finishes"],
                flush=True,
            )
    print(
        "N",
        len(res),
        {k: statistics.mean(r[k] for r in res) for k in ["ttft", "ttfp", "e2e", "dur", "rtf"]},
        flush=True,
    )


for _ in range(1200):
    try:
        if session.get(url + "/health", timeout=2).ok:
            break
    except requests.RequestException:
        pass

    time.sleep(2)
else:
    raise TimeoutError()

import threading

local = threading.local()
if mode == "flush":
    run(manifest["warm"][0])
elif mode == "trace":
    measure(manifest["samples"], "results")
else:
    measure(manifest["warm"], "warm")
    measure(manifest["samples"], "results")
