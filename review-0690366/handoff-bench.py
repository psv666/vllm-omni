"""Time one CPU sampled decode handoff. Pass the candidate's test fixture file."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch

parser = argparse.ArgumentParser()
parser.add_argument("fixture", type=Path)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location("handoff_fixture", args.fixture)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
assert Path(fixture.q3.__file__).resolve().is_relative_to(Path.cwd().resolve())
torch.manual_seed(42)
torch.set_num_threads(1)
fixture.HIDDEN = 2048
manager = fixture._Manager()
manager.connector = SimpleNamespace(config={"extra": {"talker_text_projection_cache": True}})
with torch.inference_mode():
    manager.process(fixture._output(fixture.PROMPT, sampled=fixture._embed(11)), fixture._request([11]))
    requests = []
    for token in range(12, 268):
        req = fixture._request([11, token], history=False)
        req.sampled_token_ids = [token]
        row = torch.randn(1, fixture.HIDDEN, dtype=torch.bfloat16)
        requests.append((fixture._output([11], sampled=row), req))
    chunk = manager.process(*requests[0])
    key = getattr(chunk.embed, "decode_projection_keys", None) or getattr(chunk.embed, "decode_text_ids", None)
    assert key and torch.equal(chunk.embed.decode, requests[0][0]["embed"]["sampled"])
    samples = []
    for block in range(12):
        start = time.perf_counter_ns()
        for _ in range(12):
            for output, req in requests:
                manager.process(output, req)
        elapsed = (time.perf_counter_ns() - start) / (12 * len(requests)) / 1000
        if block >= 2:
            samples.append(round(elapsed, 4))
print(json.dumps({"sha":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  "cpu":sorted(os.sched_getaffinity(0)),"dtype":"bfloat16","width":fixture.HIDDEN,
                  "us_per_row":samples,"median_us":statistics.median(samples)}))
