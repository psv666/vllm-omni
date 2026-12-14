"""Recompute the request-level statistics from a matrix evidence directory."""
import json
import math
from pathlib import Path
import re
import statistics

root = Path(__file__).resolve().parent
groups = json.loads((root / 'groups.json').read_text())
quality = root / 'quality.jsonl'
scores = {}
if quality.is_file():
    for line in quality.read_text().splitlines():
        q = json.loads(line)
        key = q['arm'], q['concurrency'], q['position']
        assert key not in scores
        scores[key] = q
    assert len(scores) == 342 * len(groups)


def describe(values):
    values = sorted(values)
    k = (len(values) - 1) * .95
    i = int(k)
    return dict(count=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p95=values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (k - i), p100=values[-1])


def stages(row):
    log = row['omni_timing']
    assert log.startswith('req=' + row['request_id'])
    fields = dict(re.findall(r'(total|preprocess|engine)=([\d.]+)s', log))
    fields.update({'stage_' + k: v for k, v in re.findall(r'(\d+):([\d.]+)s', log)})
    fields.update({'transfer_' + k + '_ms': v for k, v in re.findall(r'(\d+->\d+)=([\d.]+)ms', log)})
    return {k: float(v) for k, v in fields.items()}


inputs = {}
summary = {}
for label, run in groups.items():
    rows = list(map(json.loads, (root / (label + '.jsonl')).read_text().splitlines()))
    assert len(rows) == len({r['request_id'] for r in rows}) == 342
    summary[label] = {}
    for block in run['blocks']:
        c = block['concurrency']
        group = [r for r in rows if r['concurrency'] == c]
        assert len(group) == block['requests'] == {1: 6, 16: 48, 32: 96, 64: 192}[c]
        for i, r in enumerate(group):
            assert r['position'] == i and r['success'] and r['received_done'] and r['finish_reasons'] == ['stop']
            data = (r['input_hash'], r['target_sha256'])
            assert data == inputs.setdefault((c, i), data)
            assert r['exact_text'] == (r['text_sha256'] == r['target_sha256'])
            assert r['text_arrivals'] == sorted(r['text_arrivals'])
            times = r['audio_arrivals']
            sizes = r['audio_bytes']
            assert times == sorted(times) and times[0] == r['ttfp_seconds']
            assert len(times) == len(sizes) and sum(sizes) == 2 * r['audio_frames']
            assert r['sample_rate'] == 24000 and r['audio_seconds'] == sum(sizes) / 48000
            deficit = max(t - times[0] - sum(sizes[:j]) / 48000 for j, t in enumerate(times))
            assert math.isclose(deficit, r['audio_underrun'], abs_tol=1e-9)
            assert (deficit <= .1) == r['audio_continuity_ok']
            r.update(stages(r))
            if scores:
                q = scores[label, c, i]
                assert all(q[k] == r[k] for k in ['input_hash', 'pcm_sha256'])
                r.update(wer=q['wer'], sim=q['sim'])
        metrics = ['ttft_seconds', 'ttfp_seconds', 'e2e_seconds', 'client_rtf', 'audio_seconds',
                   'audio_underrun', 'cached_tokens', 'audio_frames']
        metrics.extend(sorted(set().union(*(stages(r) for r in group))))
        if scores:
            metrics.extend(['wer', 'sim'])
        section = {name: describe([r[name] for r in group if name in r]) for name in metrics}
        for k in ('ttft_seconds', 'ttfp_seconds', 'e2e_seconds', 'client_rtf'):
            assert math.isclose(section[k]['mean'], block[k]['mean'])
        section.update(n=len(group), continuity_pass=sum(r['audio_continuity_ok'] for r in group),
                       extra_final_period=sum(r['extra_final_period'] for r in group), exact_text=sum(r['exact_text'] for r in group), cache_hits=sum(r['cached_tokens'] > 0 for r in group),
                       text_deltas=sum(len(r['text_arrivals']) for r in group),
                       audio_packets=sum(len(r['audio_bytes']) for r in group))
        for name in ('text_arrivals', 'audio_arrivals'):
            gaps = [b - a for r in group for a, b in zip(r[name], r[name][1:])]
            if len(gaps) > 1:
                section[name + '_gaps_s'] = describe(gaps)
        summary[label][str(c)] = section
print(json.dumps(summary, indent=2, allow_nan=False))
