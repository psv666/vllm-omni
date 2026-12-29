"""Compare real BF16 short-KV predictor logits while only changing projection strides."""

import sys
from types import SimpleNamespace
import json
from pathlib import Path
import torch
from vllm.triton_utils import tl, triton
from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorWrapper, CodePredictorWrapperConfig
from vllm_omni.model_executor.models.common.fused_sampling import sample_top_k_top_p_gumbel as sample
import importlib.util, os

spec = importlib.util.spec_from_file_location(
    "pr_sampler", Path(os.environ["W"]) / "pr/vllm_omni/model_executor/models/common/fused_sampling.py"
)
new = importlib.util.module_from_spec(spec)
spec.loader.exec_module(new)


@triton.jit
def _score(v, u, o, ustride: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, 2048)
    x = tl.load(v + r * 2048 + i).to(tl.float32)
    a = tl.load(u + r * ustride + i)
    s = x - tl.extra.cuda.libdevice.log(-tl.extra.cuda.libdevice.log(a))
    tl.store(o + r * 2048 + i, s)


targets = {5: (790, 1309), 7: (1820, 1650), 14: (1150, 1655), 25: (1651, 1391)}


def summarize(z, u, row, tokens):
    a = sample(z, u, top_k=50, top_p=0.8)
    b = new.sample_top_k_top_p_gumbel(z, u, top_k=50, top_p=0.8)
    assert torch.equal(a, b)
    v = z.masked_fill(z < z.topk(50, dim=1).values[:, -1:], -torch.inf)
    y, idx = v.sort(dim=-1, descending=True)
    pr = y.softmax(-1, dtype=torch.float32)
    masked = (pr.cumsum(-1) - pr) >= 0.8
    x = torch.full_like(v, -torch.inf).scatter_(1, idx, y.masked_fill(masked, -torch.inf))
    scores = torch.empty_like(v, dtype=torch.float32)
    _score[(z.shape[0],)](x, u, scores, u.stride(0), num_warps=4, enable_fp_fusion=False)
    assert torch.equal(scores.argmax(-1), a.flatten())

    def vals(j):
        val = float(scores[row, j])
        return [float(z[row, j]), val if val != -float("inf") else None]

    winner = int(a[row].item())
    top = list(map(int, scores[row].topk(2).indices.tolist()))
    return dict(
        winner=winner,
        tokens={str(k): vals(k) for k in (*tokens, *top)},
        margin=float(scores[row, top[0]] - scores[row, top[1]]),
    )


def load(state, transpose):
    cfg = SimpleNamespace(**state["cfg"])
    vc = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        additional_config=dict(
            code_predictor_kv_cache=True, code_predictor_short_kv=True, code_predictor_fused_sampling=True
        ),
    )
    net = CodePredictorWrapper(
        vllm_config=vc,
        cp_config=cfg,
        wrapper_config=CodePredictorWrapperConfig(
            use_parallel_embedding=False, use_projection=False, return_proj_buf=True, sampling_mode="stored"
        ),
    )
    net.to(device="cuda", dtype=torch.bfloat16).eval()
    net.load_state_dict(state["params"], strict=True)
    for k, t in state["rotary"].items():
        setattr(net.model.rotary_emb, k, t.cuda())
    if transpose:
        for layer in net.model.layers:
            w = layer.self_attn.o_proj.weight
            w.set_(w.T.contiguous().T)
    net._setup_compile()
    assert net._short_kv_enabled and list(net._kv_buf.shape) == state["shape"]
    print(
        "transposed",
        transpose,
        "stride",
        net.model.layers[0].self_attn.o_proj.weight.stride(),
        "buckets",
        net._bucket_sizes,
        flush=True,
    )
    return net


def call(net, n, k):
    pos, mask = net._kv_steps[k]
    hidden = net._proj_buf[:n, 0 if k == 1 else k : k + 1, :]
    h = net._compiled_kv_fwd(hidden, pos.unsqueeze(0).expand(n, -1), net._kv_views(n), pos, mask)
    return net._lm_heads_list[k - 1](h[:, -1, :])


def graph_pair(models, n, k, accumulate):
    def execute():
        for step in range(1 if accumulate else k, k + 1):
            out = [call(net, n, step) for net in models]
        return out

    for _ in range(2):
        execute()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = execute()
    return g, captured


def compare(models, rec, graphs, n, row, mode):
    step = rec["step"]
    r = rec["row"]
    slots = torch.arange(n, device="cuda") % rec["rows"]
    slots[row] = r
    u = rec["u"][slots][:, step - 1, :]
    x = rec["x"][slots]
    cache = rec["kv"][:, :, slots].clone()
    cache[:, :, :, :, step:, :] = 0
    if mode == "prefix":
        cache.zero_()
    for net in models:
        net._proj_buf[:n].copy_(x)
        net._kv_buf[:, :, :n].copy_(cache)
    g, out = graphs
    g.replay()
    a, b = [v.clone() for v in out]
    for net in models:
        net._kv_buf[:, :, :n].copy_(cache)
    g.replay()
    assert torch.equal(a[row], out[0][row]) and torch.equal(b[row], out[1][row])
    tokens = targets[rec["i"]]
    return dict(
        mode=mode,
        rows=n,
        slot=row,
        base=summarize(a, u, row, tokens),
        layout=summarize(b, u, row, tokens),
        max_diff=float((a[row] - b[row]).float().abs().max()),
        changed_logits=int((a[row] != b[row]).sum()),
        live_base_max_diff=float((a[row] - rec["z"][r, step - 1]).float().abs().max()),
        live_layout_max_diff=float((b[row] - rec["z"][r, step - 1]).float().abs().max()),
        history_match=bool(torch.equal(models[0]._kv_buf[:, :, row, :, :step], models[1]._kv_buf[:, :, row, :, :step])),
    )


@torch.inference_mode()
def main(root, outfile):
    state = torch.load(root / "state.pt", map_location="cpu", weights_only=True)
    records = torch.load(root / "inputs.pt", map_location="cuda", weights_only=True)
    print("format", len(records), state["strides"], state["shape"], state["topk"], state["topp"], flush=True)
    assert state["topk"] == 50 and state["topp"] == 0.8
    assert len(records) == 16
    a = load(state, False)
    b = load(state, True)
    for u, v in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(u, v)
    from torch._inductor.codecache import PyCodeCache

    knobs = []
    for module in PyCodeCache.modules:
        for name, fn in list(vars(module).items()):
            if name.startswith("triton_per") and hasattr(fn, "launchers"):
                knobs.append(
                    [getattr(module, "__file__", "none").split("/")[-1], name, [str(x.config) for x in fn.launchers]]
                )
    outfile.with_suffix(".knobs").write_text(json.dumps(knobs))
    allout = []
    saved = {}
    for rec in records:
        i = rec["i"]
        row, n, k = rec["row"], rec["rows"], rec["step"]
        u = rec["u"][:, k - 1, :]
        z = rec["z"][:, k - 1, :].bfloat16()
        live = summarize(z, u, row, targets[i])
        assert live["winner"] == int(rec["codes"][row, k]), (i, live, rec["codes"][row].tolist())
        t = {key: rec[key] for key in ["mode", "i", "frame", "step", "row", "rows"]}
        t.update(live=live, observed=rec["codes"][row].tolist(), comparisons=[])
        slots = [(n, row)]
        if rec["mode"] in ["c4", "c5"]:
            ref = {
                ("c4", 5): [(4, 3), (4, 1)],
                ("c4", 7): [(4, 2), (4, 3)],
                ("c4", 14): [(4, 1), (4, 0)],
                ("c5", 5): [(8, 0), (8, 3)],
                ("c5", 7): [(4, 1), (8, 3)],
                ("c5", 14): [(8, 0), (4, 0)],
            }
            slots += ref.get((rec["mode"], i), [])
        for m, j in dict.fromkeys(slots):
            for mode in ["direct", "prefix"]:
                key = (m, k, mode)
                if key not in saved:
                    saved[key] = graph_pair([a, b], m, k, mode == "prefix")
                v = compare([a, b], rec, saved[key], m, j, mode)
                assert mode != "direct" or v["history_match"]
                t["comparisons"].append(v)
        allout.append(t)
        print(
            i,
            t["mode"],
            n,
            row,
            live["winner"],
            [(r["base"]["winner"], r["layout"]["winner"], r["live_base_max_diff"]) for r in t["comparisons"][:2]],
            flush=True,
        )
        outfile.write_text(json.dumps(allout, allow_nan=False, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(Path(sys.argv[1]), Path(sys.argv[2]))
