"""Plot final-profile means against upstream, with the last commit kept as an ablation."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
groups = ["baseline", "throughput_profile", "ref"]
colors = ["#9AA6B2", "#187B6B", "#5675B4"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white", "axes.facecolor": "white"})


def bars(ax, metric, title, decimals):
    values = [data["aggregate"][group][metric] for group in groups]
    ax.bar(range(3), values, width=.55, color=colors, zorder=2)
    for i, value in enumerate(values):
        ax.text(i, value + max(values) * .04, f"{value:.{decimals}f}", ha="center", fontsize=14, fontweight="bold", color="#182638")
    ax.set_xticks(range(3), ["Upstream\n43bb649b6", "PR head\nd2db075a46", "ref"])
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_ylim(0, max(values) * 1.34)
    ax.set_title(title, loc="left", fontsize=11, pad=18)
    ax.grid(axis="y", color="#E7EBEF", linewidth=.8, zorder=0)
    change = data["relative_change_percent"][metric]
    ax.text(.98, .98, f"{change:+.1f}% vs upstream", transform=ax.transAxes, ha="right", va="top", fontsize=11, color=colors[1] if (change > 0 if metric == 'throughput_req_s' else change < 0) else '#B45309', fontweight="bold")


fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1))
bars(axes[0], "throughput_req_s", "Throughput (req/s) · higher is better", 2)
bars(axes[1], "audio_rtf", "Audio RTF · lower is better", 5)
fig.suptitle("Qwen3-Omni · Whole PR performance", x=.07, y=.98, ha="left", fontsize=19, fontweight="bold", color="#182638")
fig.text(.07, .905, "Single replica · 2 × NVIDIA L20X · BF16 · English SeedTTS C64", color="#526174", fontsize=10)
fig.text(.07, .045, "Means: upstream 3 starts; PR head 2; ref 2. Separate recorded campaigns.\nUpstream: default deployment at 43bb649b6. PR head: d2db075a46.", fontsize=9, color="#526174", linespacing=1.6)
fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.77, wspace=.3)
fig.savefig(ROOT / "performance.png", dpi=180)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
specs = [
    ("text_ttft_ms", "TTFT · text first token (ms)"),
    ("text_tpot_ms", "TPOT · text output token (ms/token)"),
    ("first_audio_ms", "TTFP · first audio packet (ms)"),
    ("e2e_ms", "E2E · request latency (ms)"),
]
for ax, (metric, title) in zip(axes.flat, specs):
    bars(ax, metric, title, 2)
fig.suptitle("Qwen3-Omni · Whole PR latency", x=.07, y=.98, ha="left", fontsize=19, fontweight="bold", color="#182638")
fig.text(.07, .935, "Single replica · 2 × NVIDIA L20X · lower is better for all four metrics", color="#526174", fontsize=10)
fig.text(.07, .025, "Separate recorded campaigns. Codec frames: upstream 4→25; PR head 4→10; ref 10→10.", fontsize=9, color="#526174")
fig.subplots_adjust(left=.07, right=.97, bottom=.13, top=.86, wspace=.3, hspace=.58)
fig.savefig(ROOT / "latency.png", dpi=180)
