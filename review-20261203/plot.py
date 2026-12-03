"""Render the three matched SeedTTS comparisons from the recorded run summary."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))["aggregate"]

groups = ("base", "p25", "p10")
labels = {
    "base": "Upstream\n4→25 frames",
    "p25": "Throughput profile\n4→25 frames",
    "p10": "Throughput profile\n4→10 frames",
}
colors = {"base": "#9AA6B2", "p25": "#5675B4", "p10": "#187B6B"}
ink = "#182638"
secondary = "#526174"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def bars(ax, metric, title, decimals, *, more_is_better=False, scale=1, columns=groups, points=False):
    values = [data[group][metric] * scale for group in columns]
    high = max(values)
    width = 0.52 if len(columns) == 2 else 0.58
    ax.bar(range(len(columns)), values, color=[colors[g] for g in columns], width=width, zorder=2)
    ax.set_xlim(-0.55, len(columns) - 0.45)
    ax.set_ylim(0, high * 1.36)
    if metric == "continuity_100ms":
        ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(range(len(columns)), [labels[g] for g in columns])
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9, labelcolor=secondary)
    ax.grid(axis="y", color="#E7EBEF", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=12)
    for i, value in enumerate(values):
        ax.text(i, value + high * 0.035, f"{value:.{decimals}f}", ha="center", va="bottom",
                fontsize=13, fontweight="bold", color=ink)
    change = values[-1] - values[0]
    comparison = "upstream" if columns[0] == "base" else "25 frames"
    delta = f"{change:+.2f} pp" if points else f"{100 * change / values[0]:+.1f}%"
    improves = change > 0 if more_is_better else change < 0
    ax.text(0.98, 0.995, f"{delta} vs {comparison}", transform=ax.transAxes, va="top", ha="right",
            fontsize=10, color=colors["p10"] if improves else "#A94C13", fontweight="bold")


def render(filename, title, subtitle, specs, footnote):
    rows = len(specs) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11.4, 4.8 if rows == 1 else 8.2), squeeze=False)
    for ax, (metric, heading, decimals, options) in zip(axes.flat, specs, strict=True):
        bars(ax, metric, heading, decimals, **options)
    fig.text(0.07, 0.966, title, ha="left", va="top", fontsize=20, fontweight="bold", color=ink)
    fig.text(0.07, 0.895 if rows == 1 else 0.919, subtitle, ha="left", va="top", fontsize=10, color=secondary)
    fig.text(0.07, 0.043, footnote, ha="left", va="bottom", fontsize=9, color=secondary, linespacing=1.45)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.222 if rows == 1 else 0.145,
                        top=0.772 if rows == 1 else 0.834, wspace=0.28, hspace=0.62)
    fig.savefig(ROOT / filename, dpi=180)
    plt.close(fig)


hardware = "English SeedTTS C64  |  BF16  |  2 × NVIDIA L20X  |  1,088 requests per start"
revisions = (
    "Means from two starts per configuration. All first packets use four codec frames.\n"
    "Upstream default at 60210628e2. Throughput profiles at 9b4f65b2cb."
)

render(
    "performance.png",
    "Qwen3-Omni streaming throughput and RTF",
    hardware,
    [
        ("req_s", "Throughput (req/s) ↑", 2, {"more_is_better": True}),
        ("rtf", "Mean audio RTF ↓", 5, {}),
    ],
    revisions,
)
render(
    "latency.png",
    "Qwen3-Omni streaming latency",
    hardware,
    [
        ("ttft_ms", "TTFT · first text token (ms) ↓", 2, {}),
        ("tpot_ms", "TPOT · per output token (ms/token) ↓", 2, {}),
        ("ttfp_ms", "TTFP · first audio packet (ms) ↓", 2, {}),
        ("e2e_ms", "E2E · request latency (ms) ↓", 2, {}),
    ],
    revisions,
)

packet_groups = ("p25", "p10")
quality = json.loads((ROOT / "packet-paired-quality.json").read_text(encoding="utf-8"))
wer_low, wer_high = quality["wer"]["fixed_runs_utterance_bootstrap_95"]
render(
    "packet-size.png",
    "Continuation packets of 25 and 10 codec frames",
    hardware,
    [
        ("underrun_p99_ms", "Playback underrun P99 (ms) ↓", 2, {"columns": packet_groups}),
        ("continuity_100ms", "Streams with at most 100 ms underrun (%) ↑", 2,
         {"columns": packet_groups, "more_is_better": True, "scale": 100, "points": True}),
        ("wer", "Word error rate (%) ↓", 3, {"columns": packet_groups, "scale": 100, "points": True}),
        ("rtf", "Mean audio RTF ↓", 5, {"columns": packet_groups}),
    ],
    "Same throughput profile at 9b4f65b2cb, with a four-frame first packet. Two starts per setting.\n"
    f"Playback starts at first packet. Paired WER 95% interval of {100 * wer_low:+.3f} to {100 * wer_high:+.3f} pp.",
)
