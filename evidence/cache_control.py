"""Prepare a new copy of the Talker compiler cache for diagnostic replay."""

import json, os, shutil, sys
from pathlib import Path

src, dest = map(Path, sys.argv[1:3])
if dest.exists():
    raise SystemExit("Choose an unused destination")
assert src.is_dir() and not dest.resolve().is_relative_to(src.resolve())
shutil.copytree(src, dest, ignore=shutil.ignore_patterns("fxgraph", "aotautograd"))
for key in sys.argv[3:]:
    from_file = Path(key)
    assert from_file.suffix == ".best_config"
    [target] = list(dest.glob("*/" + from_file.name))
    a, b = [json.loads(p.read_text()) for p in [target, from_file]]
    assert a["configs_hash"] == b["configs_hash"]
    assert a["num_warps"] == b["num_warps"] and a["num_stages"] == b["num_stages"]
    print(from_file.stem[:8], a["XBLOCK"], "to", b["XBLOCK"])
    shutil.copyfile(from_file, target)
