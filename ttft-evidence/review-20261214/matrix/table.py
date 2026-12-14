from pathlib import Path
import json, statistics
root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
groups=json.loads((root/'groups.json').read_text())
print("""# Stage and output checks

Each row is a separate launch and concurrency block. Latency cells report **p50 / p100 in seconds**, from HTTP send for client measurements. Server generation intervals overlap. Parentheses indicate how many requests logged that field when coverage is incomplete. Missing observations are excluded. The client and server clocks have different boundaries. The transfer column is the maximum of both logged transfer fields in milliseconds. A rounded zero cannot rule out idle gaps. See [protocol](README.md), [full statistics](summary.json) and [launch metadata](groups.json). Postprocessing, scheduling gaps and response encoding were not individually measured.

| Start | C | n | TTFT | TTFP | Client E2E | Server total | Preprocess | Thinker | Talker | Code2Wav | Transfer max (ms) |
|---|---:|---:|---|---|---|---|---|---|---|---|---:|""")
for arm,g in data.items():
    for c,s in g.items():
        cols=['ttft_seconds','ttfp_seconds','e2e_seconds','total','preprocess','stage_0','stage_1','stage_2']
        print('|',arm,'|',c,'|',s['n'],'|',' | '.join(f"{s[k]['p50']:.3f} / {s[k]['p100']:.3f}" + (f" ({s[k]['count']})" if s[k]['count'] < s['n'] else '') if k in s else 'n/a' for k in cols),
              '|',max((s[k]['p100'] for k in s if k.startswith('transfer_')), default='n/a'),'|')
print("""
## Completion, playback and quality

Each timed output had text, nonempty audio, stop and DONE. Exact match compares returned text with the verbatim request including punctuation. Cache hits count requests with any cached tokens. Playback OK counts requests with ≤100 ms maximum deficit. RTF is the mean of per-request ratios. WER and SIM are arithmetic means of per-request scores. Adjacent rows can include the same source input. Audio frames count PCM samples per channel, with one channel.

| Start | C | n | Exact | Completion tokens | Audio frames | Hits | Mean RTF | Playback OK | Underrun p50 / p95 / p100 (s) | WER | SIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|""")
for arm,g in data.items():
    rows=list(map(json.loads,(root/(arm+'.jsonl')).read_text().splitlines()))
    for c,s in g.items():
        block=[r for r in rows if str(r['concurrency'])==c]
        tokens=sum(r['usage']['completion_tokens'] for r in block)
        frames=sum(r['audio_frames'] for r in block)
        print('|',arm,'|',c,'|',s['n'],'|',s['exact_text'],'|',tokens,'|',frames,'|',s['cache_hits'],'|',
              round(s['client_rtf']['mean'],3),'|',s['continuity_pass'],'|',
              ' / '.join(f"{s['audio_underrun'][k]:.3f}" for k in ('p50','p95','p100')),'|',
              f"{s['wer']['mean']:.3%}" if 'wer' in s else 'n/a','|',f"{s['sim']['mean']:.5f}" if 'sim' in s else 'n/a','|')
print("""
## Means by launch

Startup is seconds to a successful health check, including polling. Cache probes list the number of cached tokens for each of six sequential requests outside the timed blocks.

| Start | Startup (s) | Cache probe | C | Mean TTFT (ms) | Mean TTFP (ms) | TTFP p95 (ms) | Mean E2E (s) | Requests/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|""")
for arm,g in data.items():
    meta=groups[arm]
    for block in meta['blocks']:
        c=block['concurrency']
        s=g[str(c)]
        print('|',arm,'|',round(meta['startup_s'],1),'|',meta['probe_cached_tokens'],'|',c,'|',
              round(s['ttft_seconds']['mean']*1000,1),'|',round(s['ttfp_seconds']['mean']*1000,1),'|',
              round(s['ttfp_seconds']['p95']*1000,1),'|',round(s['e2e_seconds']['mean'],3),'|',round(block['throughput_rps'],3),'|')
