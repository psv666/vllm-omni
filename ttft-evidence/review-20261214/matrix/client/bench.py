"""Frozen turn-serving client; artifacts are written after the timed block."""

import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import wave

import aiohttp
import soundfile as sf

ROOT = Path(__file__).resolve().parent
from audio_continuity import compute_continuity_stats
SYSTEM_PROMPT = json.loads((ROOT / "system.json").read_text())


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


async def one_request(session, row, salt):
    payload = {
        "model": "qwen3-omni-baseline",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["target_text"]}],
        "modalities": ["text", "audio"], "audio": {"format": "wav", "voice": "Ethan"},
        "temperature": 0.0, "seed": 42, "max_tokens": 2048,
        "stream": True, "stream_options": {"include_usage": True}, "cache_salt": salt, "voice": "ethan",
    }
    result = {"id": row["id"], "target_text": row["target_text"], "success": False, "received_done": False}
    chunks, text, reasons, arrivals, sizes, tokens = [], [], [], [], [], []
    first_text = first_audio = None
    sample_rate = 24000
    started = time.perf_counter()
    async with session.post("http://127.0.0.1:19121/v1/chat/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:1200]}")
        async for line in response.content:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                result["received_done"] = True
                continue
            event = json.loads(data)
            if event.get("id"):
                result.setdefault("request_id", event["id"])
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                result["usage"] = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    reasons.append(choice["finish_reason"])
                delta = choice.get("delta") or {}
                content = delta.get("content")
                encoded = (delta.get("audio") or {}).get("data")
                if event.get("modality") == "audio" or delta.get("role") in ("assistant_audio", "audio"):
                    encoded = content or encoded
                elif isinstance(content, str) and content:
                    tokens.append(time.perf_counter() - started)
                    text.append(content)
                    if first_text is None:
                        first_text = time.perf_counter() - started
                if encoded:
                    arrived = time.perf_counter() - started
                    raw = base64.b64decode(encoded)
                    if raw.startswith(b"RIFF"):
                        pcm, sample_rate = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
                        assert pcm.shape[1] == 1
                        raw = pcm[:, 0].tobytes()
                    if raw:
                        arrivals.append(arrived)
                        sizes.append(len(raw))
                        chunks.append(raw)
                        if first_audio is None:
                            first_audio = arrived
    elapsed = time.perf_counter() - started
    pcm = b"".join(chunks)
    assert pcm and any(pcm) and len(pcm) % 2 == 0
    assert result["received_done"] and text and reasons and all(x == "stop" for x in reasons), (result, reasons)
    duration = len(pcm) / (2 * sample_rate)
    continuity = compute_continuity_stats(arrivals,sizes,sample_rate)
    result.update(audio_arrivals=arrivals, audio_bytes=sizes, text_arrivals=tokens, audio_underrun=continuity.max_underrun_s, audio_continuity_ok=continuity.is_continuous,
        success=True, text="".join(text), finish_reasons=reasons,
        ttft_seconds=first_text, ttfp_seconds=first_audio, e2e_seconds=elapsed,
        audio_seconds=duration, client_rtf=elapsed / duration,
        audio_frames=len(pcm) // 2, sample_rate=sample_rate,
        pcm_sha256=hashlib.sha256(pcm).hexdigest(),
        cached_tokens=(result.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
    )
    assert result["cached_tokens"] is not None
    return result, pcm


async def benchmark(rows, concurrency, salt, output):
    output.mkdir(parents=True, exist_ok=False)
    pending = asyncio.Queue()
    for index, row in enumerate(rows):
        pending.put_nowait((index, row))
    results = {}
    timeout = aiohttp.ClientTimeout(total=900, sock_read=300)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        async def worker():
            while True:
                try:
                    index, row = pending.get_nowait()
                except asyncio.QueueEmpty:
                    break
                result, pcm = await one_request(session, row, salt)
                results[index] = result, pcm
                pending.task_done()
                if len(results) % 64 == 0:
                    print(json.dumps({"phase": str(output.relative_to(ROOT)), "completed": len(results), "total": len(rows)}), flush=True)
        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall_seconds = time.perf_counter() - started
    assert len(results) == len(rows)
    ordered = [results[index][0] for index in range(len(rows))]
    summary = {
        "requests": len(rows), "successful": len(ordered), "failed": 0,
        "concurrency": concurrency, "wall_seconds": wall_seconds,
        "throughput_rps": len(rows) / wall_seconds,
        "audio_throughput": sum(r["audio_seconds"] for r in ordered) / wall_seconds,
        "measurement_salt": salt,
        "input_order_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "cached_tokens": {"sum": sum(r["cached_tokens"] for r in ordered), "mean": statistics.mean(r["cached_tokens"] for r in ordered), "min": min(r["cached_tokens"] for r in ordered), "max": max(r["cached_tokens"] for r in ordered)},
        "all_complete_text_audio": True,
        "requests_with_cache_hits": sum(r["cached_tokens"] > 0 for r in ordered),
        "request_cache_hit_fraction": sum(r["cached_tokens"] > 0 for r in ordered) / len(ordered),
        "prompt_tokens_total": sum(r["usage"]["prompt_tokens"] for r in ordered),
    }
    for field in ["ttft_seconds", "ttfp_seconds", "client_rtf", "audio_seconds", "e2e_seconds"]:
        values = [r[field] for r in ordered]
        summary[field] = {"mean": statistics.mean(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    # File writes and waveform serialization are outside the timed wall interval.
    for index, (result, pcm) in sorted(results.items()):
        (output / f"{index:04d}.json").write_text(json.dumps(result, indent=2) + "\n")
        with wave.open(str(output / f"{index:04d}.wav"), "wb") as stream:
            stream.setparams((1, 2, result["sample_rate"], 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


async def prime(row, salt):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        result, _ = await one_request(session, row, salt)
        return result
