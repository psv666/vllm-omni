"""Compare private captures for prompt 5. Emit only aggregate counts."""

import json
import sys
from pathlib import Path

import torch


def load(path):
    rows = torch.load(path / "inputs.pt", map_location="cpu", weights_only=True)
    return {r["mode"]: r for r in rows if r["i"] == 5}


def compare(a, b):
    assert a["frame"] == b["frame"] == 13 and a["step"] == b["step"] == 7
    i, j = a["row"], b["row"]
    pairs = {
        "inputs": (a["x"][i, :8], b["x"][j, :8]),
        "uniforms": (a["u"][i, 6], b["u"][j, 6]),
        "prior_kv": (a["kv"][:, :, i, :, :7], b["kv"][:, :, j, :, :7]),
        "logits": (a["z"][i, 6], b["z"][j, 6]),
    }
    assert pairs["logits"][0].numel() == 2048
    return dict(
        graph_rows=[a["rows"], b["rows"]],
        slots=[i, j],
        tokens=[int(a["codes"][i, 7]), int(b["codes"][j, 7])],
        unequal_elements={k: int((x != y).sum()) for k, (x, y) in pairs.items()},
    )


if __name__ == "__main__":
    original, transposed = (load(Path(p)) for p in sys.argv[1:])
    result = {
        "original_c4_vs_transposed_c4": compare(original["c4"], transposed["c4"]),
        "original_trace_vs_transposed_c4": compare(original["trace"], transposed["c4"]),
        "original_c4_vs_original_trace": compare(original["c4"], original["trace"]),
    }
    print(json.dumps(result, indent=2))
