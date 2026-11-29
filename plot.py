"""Render the public two-run aggregates with matplotlib."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "metrics.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1))
colors = ["#9AA6B2", "#187B6B"]
for ax, metric, title, fmt in zip(axes, ["throughput_req_s", "audio_rtf"], ["Throughput (req/s) · higher is better", "Audio RTF · lower is better"], [".2f", ".3f"]):
    values = [data["aggregate"][group][metric] for group in ["baseline", "throughput_profile"]]
    heights = [v["mean"] for v in values]
    ax.bar([0, 1], heights, width=.52, color=colors, zorder=2)
    ax.errorbar([0, 1], heights, yerr=[[v["mean"] - v["min"] for v in values], [v["max"] - v["mean"] for v in values]], fmt="none", color="#334155", capsize=5, linewidth=1.4, zorder=3)
    for i, v in enumerate(values):
        ax.text(i, v["max"] + max(heights) * .055, format(v["mean"], fmt), ha="center", fontsize=17, fontweight="bold", color="#182638")
    ax.set_xticks([0, 1], ["Previous optimized\nbaseline", "Throughput\nprofile"])
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_ylim(0, max(v["max"] for v in values) * 1.32)
    ax.set_title(title, loc="left", fontsize=11, pad=20)
    ax.grid(axis="y", color="#E7EBEF", linewidth=.8, zorder=0)
    change = data["relative_change_percent"][metric]
    ax.text(.98, .98, f"{change:+.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=15, color=colors[1], fontweight="bold")
fig.suptitle("Qwen3-Omni · SeedTTS C64", x=.07, y=.98, ha="left", fontsize=19, fontweight="bold", color="#182638")
fig.text(.07, .905, "Single replica · same 2 × NVIDIA L20X · BF16 · 1,088 requests + 64 warmups", color="#526174", fontsize=10)
fig.text(.07, .055, "Bars: mean of two independent server starts. Whiskers: observed min–max.\nBaseline already uses 4→10-frame chunks, codec state slots and text-projection caching.", fontsize=9, color="#526174", linespacing=1.6)
fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.77, wspace=.3)
fig.savefig(ROOT / "performance.png", dpi=180)
