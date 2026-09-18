"""Regenerate figures/fig_transfer_v6.pdf (Shanghai transfer forest plot).

Values are the matched-seed station-score reductions with 95% hierarchical
moving-block bootstrap intervals from the transfer study (Table: transfer).
The panel-global STAEformer row uses the original adapter; the within-day row
uses the repaired adapter.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [
    ("Graph WaveNet", 0.3576, 0.3298, 0.3885, "#1f77b4"),
    ("MTGNN", 0.2177, 0.1877, 0.2473, "#1f77b4"),
    ("STAEformer (within-day, repaired)", 0.2814, 0.2049, 0.3500, "#2ca02c"),
    ("STAEformer (panel-global, original)", 0.0344, -0.0028, 0.0648, "#7f7f7f"),
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6,
    }
)

fig, ax = plt.subplots(figsize=(7.9, 1.75))

ys = list(range(len(ROWS), 0, -1))
for y, (label, mid, lo, hi, color) in zip(ys, ROWS):
    ax.plot([lo, hi], [y, y], color=color, lw=1.2, zorder=2)
    ax.plot([mid], [y], marker="D", ms=5.5, color=color, zorder=3)
    ax.annotate(
        f"{mid:.4f} [{lo:+.4f}, {hi:+.4f}]",
        xy=(hi, y),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        color=color,
    )

ax.axvline(0.0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in ROWS])
ax.set_xlim(-0.06, 0.62)
ax.set_ylim(0.4, 4.6)
ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
ax.set_xticklabels([f"{t:.1f}" for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
ax.set_xlabel("Matched station-score reduction with 95% interval (passengers)")
ax.grid(axis="x", color="#dddddd", lw=0.5, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", length=2.5)

fig.tight_layout(pad=0.3)
out = Path(__file__).resolve().parents[2] / "paper" / "figures" / "fig_transfer_v6.pdf"
fig.savefig(out)
print(f"saved {out}")
