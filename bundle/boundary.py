import importlib.util
import os
from pathlib import Path

import torch
import triton
import vllm


def load(path):
    spec = importlib.util.spec_from_file_location(
        "sampling_" + path.name, path / "vllm_omni/model_executor/models/common/fused_sampling.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.sample_top_k_top_p_gumbel


print(torch.__version__, torch.version.cuda, triton.__version__, vllm.__version__, torch.cuda.get_device_name())
import json

torch.manual_seed(1228)
runs = 1024
models = {name: load(Path(os.environ["W"]) / name) for name in ("base", "pr")}
with torch.cuda.stream(torch.cuda.Stream()):
    x = torch.randn(5, 2048, device="cuda", dtype=torch.bfloat16)
    uniforms = torch.rand(5, 15, 2048, device="cuda")[:, 2].clamp_min_(1e-7)
    graphs = {}
    for tag, fn in models.items():
        for n in [4, 5]:
            for _ in range(6):
                fn(x[:n], uniforms[:n], top_k=50, top_p=0.8)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ids = fn(x[:n], uniforms[:n], top_k=50, top_p=0.8)
            graphs[tag, n] = graph, ids, torch.empty((runs, n), dtype=ids.dtype, device="cuda")
    for i in range(runs):
        x.normal_()
        if i % 4 == 1:
            x[:, :72] = 4.0
        if i % 4 == 2:
            x[:, ::3] = -torch.inf
        if i % 4 == 3:
            x[:, 1:] = -torch.inf
        uniforms.uniform_(1e-7, 1.0)
        for graph, ids, result in graphs.values():
            graph.replay()
            result[i].copy_(ids.reshape(-1))
    codes = {k: v[2].cpu() for k, v in graphs.items()}
    for left, right in [(("base", 4), ("pr", 4)), (("base", 5), ("pr", 5)), (("pr", 4), ("pr", 5))]:
        a, b = codes[left], codes[right][:, : left[1]]
        print(left, right, "different", int((a != b).sum()), "/", a.numel())
    print(json.dumps({f"{tag}-{n}": value.tolist() for (tag, n), value in codes.items()}))
