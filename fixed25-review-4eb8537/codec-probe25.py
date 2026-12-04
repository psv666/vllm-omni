import itertools
import os
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from vllm_omni.model_executor.models.qwen3_omni.codec_stream import CodecStream
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

root = Path(__file__).parent
path = Path(os.environ["MODEL_PATH"])
device = torch.device("cuda:0")

def load():
    cfg = Qwen3OmniMoeConfig.from_pretrained(path).code2wav_config
    cfg._attn_implementation = "sdpa"
    spec = SimpleNamespace(
        device_config=SimpleNamespace(device=device),
        model_config=SimpleNamespace(
            hf_config=cfg,
            stage_connector_config={"extra": {"codec_fused_snake": True, "codec_cudnn_benchmark": True}},
        ),
    )
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(device):
        model = Qwen3OmniMoeCode2Wav(vllm_config=spec).eval()
    torch.set_default_dtype(torch.float32)
    mapping = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = {}
    for name, shard in mapping.items():
        if name.startswith("code2wav."):
            by_shard.setdefault(shard, []).append(name)

    def weights():
        for shard, keys in by_shard.items():
            with safe_open(path / shard, framework="pt", device="cpu") as f:
                for key in keys:
                    yield key, f.get_tensor(key)

    loaded = model.load_weights(weights())
    missing = {name for name, _ in model.named_parameters()} - loaded
    if missing:
        raise RuntimeError(f"Missing {len(missing)} parameters, including {list(sorted(missing))[:12]}")
    model.precompute_snake_caches()
    return model

@torch.inference_mode()
def main():
    model = load()
    model.enable_cudagraph(device, codec_chunk_frames=25, codec_left_context_frames=25)
    stream = CodecStream(32, 4, 25)
    stream.warmup(model, [1])
    report = {"checkpoint": path.name, "dtype": str(model.code_embedding.weight.dtype),
              "attention_window": model.pre_transformer.window_size, "boundary_radius_samples": 256,
              "source": "synthetic codec IDs, uniform, identical tensors across all three paths", "sequences": []}
    for seed, frames in [(137, 304), (149, 517), (173, 804)]:
        widths = [4] + [25] * ((frames-4)//25)
        if (frames-4) % 25:
            widths.append((frames-4)%25)
        generator = torch.Generator(device=device).manual_seed(seed)
        seq = torch.randint(model.config.codebook_size, (1, model.config.num_quantizers, frames),
                            device=device, generator=generator)
        full = model(seq)[0]
        record = {"seed": seed, "codec_frames": frames, "widths": widths, "full_samples": full.shape[-1]}
        for mode in ["admitted", "forced_overflow"]:
            assert len(stream.free) == stream.capacity
            if mode == "forced_overflow":
                for i in range(stream.capacity):
                    stream.run(model, seq[..., :4], [4], [0], [f"occupier-{i}"], [0])
                assert not stream.free
            start = 0
            outputs = []
            before = (stream.first_rows, stream.continuation_rows, stream.fallback_rows)
            for index, width in enumerate(widths):
                left = min(start, 25)
                window = seq[..., start-left:start+width]
                out, = stream.run(model, window, [left+width], [left], ["measured"], [index])
                outputs.append(out)
                if mode == "forced_overflow":
                    assert "measured" not in stream.owners
                    if index == 0:
                        stream.release_requests([f"occupier-{i}" for i in range(stream.capacity)])
                start += width
            stream.release_requests(["measured"])
            counts = [x-y for x,y in zip((stream.first_rows, stream.continuation_rows, stream.fallback_rows), before)]
            assert counts == ([1, len(widths)-1, 0] if mode == "admitted" else [0, 0, len(widths)])
            actual = torch.cat(outputs, dim=-1)
            assert actual.shape == full.shape, (mode, actual.shape, full.shape)
            error = (actual-full.float()).float()
            assert torch.isfinite(error).all()
            edges = list(itertools.accumulate(o.shape[-1] for o in outputs))[:-1]
            segments = [error[..., e-256:e+256] for e in edges]
            boundaries = torch.cat(segments, dim=-1)
            record[mode] = {"samples": actual.shape[-1], "first_continuation_fallback": counts,
                            "rms": error.square().mean().sqrt().item(),
                            "boundary_rms": boundaries.square().mean().sqrt().item(),
                            "boundary_max_abs": boundaries.abs().max().item(),
                            "per_boundary_rms": [v.square().mean().sqrt().item() for v in segments]}
        report["sequences"].append(record)
        (root / "waveform.json").write_text(json.dumps(report, indent=2)+"\n")
        print(record, flush=True)
main()
