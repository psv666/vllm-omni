import importlib.util
import os
import statistics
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
torch.manual_seed(413)
fns = [load(Path(os.environ["W"]) / x) for x in ["base", "pr"]]
with torch.cuda.stream(torch.cuda.Stream()):
    for n in [1, 4, 5, 32, 64]:
        x = torch.randn(n, 2048, device="cuda", dtype=torch.bfloat16)
        u = torch.rand(n, 15, 2048, device="cuda")[:, 2].clamp_min_(1e-7)
        graphs = []
        for f in fns:
            for _ in range(6):
                f(x, u, top_k=50, top_p=0.8)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(24):
                    out = f(x, u, top_k=50, top_p=0.8)
            for _ in range(64):
                g.replay()
            graphs.append((g, out))
        ts = [[], []]
        for r in range(10):
            x.normal_()
            u.uniform_(1e-7, 1 - 1e-7)
            for i in [r % 2, 1 - r % 2]:
                g = graphs[i][0]
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(64):
                    g.replay()
                b.record()
                b.synchronize()
                ts[i].append(round(a.elapsed_time(b) * 1000 / 1536, 4))
            assert torch.equal(graphs[0][1], graphs[1][1])
        print(n, [statistics.median(t) for t in ts], ts)
