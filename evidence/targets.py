"""Create a local request-to-frame map from the downloaded manifest."""

from hashlib import sha256
from pathlib import Path
import json, sys, os


def digest(s):
    return sha256(s.encode()).hexdigest()


targets = {}
order = json.loads((Path(__file__).resolve().parent.parent / "bundle/order.json").read_text())["samples"]
src = Path(os.environ["SEED_TTS_ROOT"]) / "en/meta.lst"
lookup = {digest(x.split("|")[0]): x.split("|")[0] for x in src.read_text().splitlines()}
for mode in ("trace", "c4", "c5", "c32"):
    for i, (frame, step) in {5: (13, 7), 7: (4, 3), 14: (10, 9), 25: (8, 15)}.items():
        k = lookup[order[i - 1]["dataset_key_sha256"]]
        targets[digest(sys.argv[1] + mode + k)[:26]] = (mode, i, frame, step)
out = Path(os.environ["PROBE_OUT"])
out.mkdir(mode=0o700, parents=True, exist_ok=True)
(out / "targets.json").write_text(json.dumps(targets))
