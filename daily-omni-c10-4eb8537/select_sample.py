import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
TOTAL = 100
QA_SHA = "3210a45d42424c7d57c1b40a0b9aa2708fc02fab2364bf01fd7d16e1242e146b"
def pick(source, out):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == QA_SHA
    rows = json.loads(raw)
    assert len(rows) == 1197
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row["Type"], row["video_duration"])].append(i)
    keys = sorted(groups)
    assert len(keys) == 12
    quota = {k: len(groups[k])*TOTAL//len(rows) for k in keys}
    remaining = TOTAL - sum(quota.values())
    for k in sorted(keys, key=lambda k: (-(len(groups[k])*TOTAL%len(rows)),k))[:remaining]:
        quota[k] += 1
    rng = random.Random(SEED)
    selected = [i for k in keys for i in rng.sample(groups[k], quota[k])]
    rng.shuffle(selected)
    assert len(set(selected)) == TOTAL
    sample = [rows[i] for i in selected]
    for row in sample:
        vid = row["video_id"]
        for suffix in ("_video.mp4", "_audio.wav"):
            assert (source.parent/"Videos"/vid/(vid+suffix)).is_file()
    manifest = {"dataset_revision":source.parent.name, "population":len(rows), "seed":SEED,
                "qa_sha256":QA_SHA, "ordered_indices_zero_based":selected,
                "unique_videos":len({r["video_id"] for r in sample}),
                "strata":[{"task_type":k[0],"duration":k[1],"population":len(groups[k]),"selected":quota[k]} for k in keys]}
    data = (json.dumps(sample, ensure_ascii=False, separators=(",",":"))+"\n").encode()
    manifest["sample_sha256"] = hashlib.sha256(data).hexdigest()
    (out/"sample.json").write_bytes(data)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("qa_json",type=Path); ap.add_argument("out_dir",type=Path)
    args=ap.parse_args(); pick(args.qa_json,args.out_dir)
