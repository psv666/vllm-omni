"""Run against one clean server from the matrix protocol."""
import argparse
import asyncio
from pathlib import Path

from bench import benchmark
from capture_sse import capture_group

parser = argparse.ArgumentParser()
parser.add_argument('meta', type=Path, help='English SeedTTS meta.lst')
parser.add_argument('directory', type=Path, help='New results directory under this script directory')
args = parser.parse_args()
rows = []
for line in args.meta.read_text().splitlines():
    uid, text, audio, target = line.split('|')
    rows.append(dict(id=uid, target_text=target, reference_text=text, reference_audio=audio))
assert len(rows) == 1088
out = args.directory.resolve()
assert out.is_relative_to(Path(__file__).resolve().parent)
out.mkdir(exist_ok=False)
for c, n in [(1, 6), (16, 48), (32, 96), (64, 192)]:
    asyncio.run(benchmark(rows[:max(c, 4)], c, f'q1214-warm-{c}', out / f'warm{c}'))
    asyncio.run(benchmark(rows[:n], c, f'q1214-timed-{c}', out / f'c{c}'))
asyncio.run(benchmark([rows[6]] * 6, 1, 'q1214-hit', out / 'hits'))
asyncio.run(capture_group(rows[6], 'q1214-proof', out / 'streams'))
