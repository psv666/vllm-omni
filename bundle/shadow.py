"""Compare old and new sampler outputs for identical real predictor inputs."""

from verify import load, ROOT
from collections import Counter

root = ROOT / "shared" / "shadow"
for mode in ("trace", "c4", "c5"):
    counts = Counter()
    errors = Counter()
    stopped = set()
    frames = 0
    for call in load(root / (mode + "-calls.json.gz")):
        for i, v in zip(call["ids"], call["codes"], strict=True):
            if i in stopped:
                continue
            if v[0] == 2150:
                stopped.add(i)
                continue
            assert len(v) == 46 and v[1:16] == v[16:31] and all(0 <= c < 2048 for c in v)
            shape = call["rows"]
            frames += 1
            counts[shape] += 15
            errors[shape] += sum(a != b for a, b in zip(v[16:31], v[31:], strict=True))
    assert len(stopped) == 32 and frames > 0
    print(
        mode,
        frames,
        "frames",
        sum(errors.values()),
        "mismatches /",
        sum(counts.values()),
        "tokens",
        dict(errors),
        dict(counts),
    )
