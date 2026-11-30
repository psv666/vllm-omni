"""Render the public three-configuration, two-run aggregates with matplotlib."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "metrics.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1))
colors = ["#9AA6B2", "#187B6B", "#5675B4"]
groups = ["baseline", "throughput_profile", "ref"]
for ax, metric, title, fmt in zip(axes, ["throughput_req_s", "audio_rtf"], ["Throughput (req/s) · higher is better", "Audio RTF · lower is better"], [".2f", ".3f"]):
    values = [data["aggregate"][group][metric] for group in groups]
    heights = [v["mean"] for v in values]
    ax.bar(range(3), heights, width=.55, color=colors, zorder=2)
    ax.errorbar(range(3), heights, yerr=[[v["mean"] - v["min"] for v in values], [v["max"] - v["mean"] for v in values]], fmt="none", color="#334155", capsize=5, linewidth=1.4, zorder=3)
    for i, v in enumerate(values):
        ax.text(i, v["max"] + max(heights) * .055, format(v["mean"], fmt), ha="center", fontsize=14, fontweight="bold", color="#182638")
    ax.set_xticks(range(3), ["Baseline", "Optimized", "ref"])
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_ylim(0, max(v["max"] for v in values) * 1.32)
    ax.set_title(title, loc="left", fontsize=11, pad=20)
    ax.grid(axis="y", color="#E7EBEF", linewidth=.8, zorder=0)
    change = data["relative_change_percent"][metric]
    ax.text(.98, .98, f"{change:+.1f}% vs baseline", transform=ax.transAxes, ha="right", va="top", fontsize=11, color=colors[1], fontweight="bold")
fig.suptitle("Qwen3-Omni · SeedTTS C64", x=.07, y=.98, ha="left", fontsize=19, fontweight="bold", color="#182638")
fig.text(.07, .905, "Single replica · same 2 × NVIDIA L20X · BF16 · 1,088 requests + 64 warmups", color="#526174", fontsize=10)
fig.text(.07, .055, "Bars: mean of two independent server starts. Whiskers: observed min–max.\nBaseline already uses 4→10-frame chunks, codec state slots and text-projection caching.", fontsize=9, color="#526174", linespacing=1.6)
fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.77, wspace=.3)
fig.savefig(ROOT / "performance.png", dpi=180)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
specs = [
    ("text_ttft_ms", "TTFT · text first token", "ms"),
    ("text_tpot_ms", "TPOT · text output token", "ms/token"),
    ("first_audio_ms", "TTFP · first audio packet", "ms"),
    ("e2e_ms", "E2E · request latency", "ms"),
]
for ax, (metric, title, unit) in zip(axes.flat, specs):
    values = [data["aggregate"][group][metric] for group in groups]
    heights = [v["mean"] for v in values]
    ax.bar(range(3), heights, width=.55, color=colors, zorder=2)
    ax.errorbar(range(3), heights, yerr=[[v["mean"] - v["min"] for v in values], [v["max"] - v["mean"] for v in values]], fmt="none", color="#334155", capsize=5, linewidth=1.4, zorder=3)
    for i, v in enumerate(values):
        ax.text(i, v["max"] + max(heights) * .045, f'{v["mean"]:.2f}', ha="center", fontsize=14, fontweight="bold", color="#182638")
    ax.set_xticks(range(3), ["Baseline", "Optimized", "ref"])
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_ylim(0, max(v["max"] for v in values) * 1.32)
    ax.set_title(f"{title} ({unit})", loc="left", fontsize=11, pad=14)
    ax.grid(axis="y", color="#E7EBEF", linewidth=.8, zorder=0)
    change = data["relative_change_percent"][metric]
    ax.text(.98, .98, f"{change:+.1f}% vs baseline", transform=ax.transAxes, ha="right", va="top", fontsize=11, color="#B45309" if change > 0 else colors[1], fontweight="bold")
fig.suptitle("Qwen3-Omni · SeedTTS C64 latency", x=.07, y=.98, ha="left", fontsize=19, fontweight="bold", color="#182638")
fig.text(.07, .935, "Single replica · same 2 × NVIDIA L20X · lower is better for all four metrics", color="#526174", fontsize=10)
fig.text(.07, .025, "Bars: two-run means; whiskers: min–max. Codec frames: baseline/optimized 4→10; ref 10→10.", fontsize=9, color="#526174")
fig.subplots_adjust(left=.07, right=.97, bottom=.12, top=.86, wspace=.3, hspace=.65)
fig.savefig(ROOT / "latency.png", dpi=180)
