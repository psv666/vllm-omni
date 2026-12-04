import json,os
from pathlib import Path
for vid in sorted({row["video_id"] for row in json.loads(Path("sample.json").read_bytes())}):
    for suffix in ("_video.mp4","_audio.wav"):
        with (Path(os.environ["VIDEOS"])/vid/(vid+suffix)).open("rb") as f:
            while f.read(2**20): pass
