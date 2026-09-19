"""Regenerate the number-driven manuscript figures from released artifacts.

Reads JSON artifacts under ``outputs/`` and writes PDF + EPS pairs into
``paper/figures/``. Figures: cross-system decomposition (Fig. 2),
strength-tier dependence (Fig. 4), transfer intervals (Fig. 6), component
ablation (Fig. 5). Run from the repository root.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs"
FIGDIR = REPO.parent / "paper" / "figures"

plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "figure.dpi": 200,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TEAL = "#1b9e77"
BLUE = "#2171b5"
GRAY = "#9e9e9e"
DARK = "#525252"


def load(name: str) -> dict:
    with open(OUT / name) as handle:
        return json.load(handle)


def save(fig: plt.Figure, stem: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / f"{stem}.eps", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.eps")


def fig_cross_system() -> None:
    sh = load("primary_analysis_shanghai.json")
    hz = load("primary_analysis_hangzhou.json")
    systems = ["Shanghai", "Hangzhou"]
    head = [sh["reduction_clipped_basis"]["mean"], hz["reduction_clipped_basis"]["mean"]]
    clip = [sh["clip_only"]["mean"], hz["clip_only"]["mean"]]
    head_ci = [sh["reduction_clipped_basis"]["ci95"], hz["reduction_clipped_basis"]["ci95"]]
    totals = [h + c for h, c in zip(head, clip)]

    fig, ax = plt.subplots(figsize=(3.4, 1.35))
    y = np.arange(len(systems))[::-1]
    light = ["#a9cbe8", "#a7dbd0"]
    ax.barh(y, head, color=[BLUE, TEAL], height=0.52, label="learned correction")
    ax.barh(y, clip, left=head, color=light, height=0.52,
            label="non-negative clip")
    for yi, total, interval in zip(y, totals, head_ci):
        ax.errorbar(total, yi, xerr=[[0], [0]], fmt="none")
        ax.plot([], [])
    # CI markers on the head component.
    for yi, mean, interval in zip(y, head, head_ci):
        ax.errorbar(mean, yi + 0.42, xerr=[[mean - interval[0]], [interval[1] - mean]],
                    fmt="o", ms=3, color=DARK, capsize=2, elinewidth=0.8)
    ax.set_yticks(y, systems)
    ax.set_xlabel("Station-score reduction (passengers)")
    ax.legend(loc="lower right", frameon=False, handlelength=1.2)
    ax.set_xlim(0, max(totals) * 1.25)
    save(fig, "fig_cross_system_v7")


def fig_strength() -> None:
    tiers = []
    for system, color in (("shanghai", BLUE), ("hangzhou", TEAL)):
        # strong tier
        primary = load(f"primary_analysis_{system}.json")
        strong_score = primary["scores"]["backbone_clipped"]["mean"]
        strong_gain = primary["reduction_clipped_basis"]["mean"]
        tiers.append((system, "strong", strong_score, strong_gain, None))
        # weak tier
        backs, heads = [], []
        seeds = [1, 2, 3, 4, 5] if system == "shanghai" else [1, 2, 3]
        for seed in seeds:
            if seed == 1:
                bb_file = REPO / ("checkpoints/station_gru.metrics.json" if system == "shanghai"
                                  else "checkpoints/hangzhou_station_gru.metrics.json")
                hd_file = OUT / ("metrics.json" if system == "shanghai" else "hangzhou_metrics.json")
            else:
                bb_file = REPO / f"checkpoints/gru_{system}_seed{seed}.metrics.json"
                hd_file = OUT / f"metrics_gru_{system}_seed{seed}.json"
            backs.append(json.load(open(bb_file))["test_metrics"]["station_score"])
            heads.append(json.load(open(hd_file))["test_metrics"]["station_score"])
        tiers.append((system, "weak", float(np.mean(backs)),
                      float(np.mean(backs) - np.mean(heads)), None))
        # weak tier + per-station bound
        tag = "grush" if system == "shanghai" else "gruhz"
        sb_seeds = [2, 3, 4, 5] if system == "shanghai" else [2, 3]
        backs2, heads2 = [], []
        for seed in sb_seeds:
            record = json.load(open(OUT / f"metrics_station_bound_{tag}_seed{seed}.json"))
            heads2.append(record["test_metrics"]["station_score"])
            backs2.append(record.get("backbone_metadata", {}).get(
                "test_metrics", {}).get("station_score", np.nan))
        if not np.isnan(backs2).any():
            tiers.append((system, "weak+sb", float(np.mean(backs2)),
                          float(np.mean(backs2) - np.mean(heads2)), None))
        # intermediate tiers (STGCN / DCRNN), when their analyses exist
        for family in ("stgcn", "dcrnn"):
            path = OUT / f"transfer_analysis_{family}_{system}.json"
            if path.exists():
                analysis = json.load(open(path))
                tiers.append((system, family,
                              analysis["scores"]["backbone_clipped"]["mean"],
                              analysis["reduction_clipped_basis"]["mean"], None))

    bound = load("bound_stats.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.7))
    ax = axes[0]
    markers = {"strong": "o", "stgcn": "^", "dcrnn": "v", "weak": "o", "weak+sb": "D"}
    for system, color in (("shanghai", BLUE), ("hangzhou", TEAL)):
        rows = [t for t in tiers if t[0] == system]
        rows.sort(key=lambda t: t[2])
        xs = [t[2] for t in rows]
        ys = [t[3] for t in rows]
        ax.plot(xs, ys, "-", color=color, lw=1.0, alpha=0.6)
        for t in rows:
            ax.plot(t[2], t[3], markers.get(t[1], "o"), color=color, ms=4.5,
                    label=system.capitalize() if t[1] == "strong" else None)
        # per-station-bound weak tier: open diamond
    ax.set_xscale("log")
    ax.set_xlabel("Frozen backbone station score (log axis)")
    ax.set_ylabel("Absolute reduction (passengers)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(a) Reduction vs. backbone strength", loc="left")

    ax = axes[1]
    # Bound usage: mean absolute correction as a share of tau, per tier.
    for system, color in (("shanghai", BLUE), ("hangzhou", TEAL)):
        strong = [t for t in tiers if t[0] == system and t[1] == "strong"][0]
        weak = [t for t in tiers if t[0] == system and t[1] == "weak"][0]
        if system == "shanghai":
            corr = [json.load(open(OUT / f"metrics_agcrn_shanghai_seed{s}.json"))["test_metrics"]["correction_abs_mean"] for s in range(1, 6)]
            corr_weak = [json.load(open(p))["test_metrics"]["correction_abs_mean"]
                         for p in ([OUT / "metrics.json"] + [OUT / f"metrics_gru_shanghai_seed{s}.json" for s in range(2, 6)])]
        else:
            corr = [json.load(open(OUT / f"metrics_agcrn_hangzhou_seed{s}.json"))["test_metrics"]["correction_abs_mean"] for s in (1, 2, 3)]
            corr_weak = [json.load(open(p))["test_metrics"]["correction_abs_mean"]
                         for p in ([OUT / "hangzhou_metrics.json"] + [OUT / f"metrics_gru_hangzhou_seed{s}.json" for s in (2, 3)])]
        strong_use = 100 * float(np.mean(corr)) / 7.5
        weak_use = 100 * float(np.mean(corr_weak)) / 7.5
        ax.plot([strong[2], weak[2]], [strong_use, weak_use], "s--", color=color,
                ms=4, lw=1.2)
        for x, y in zip([strong[2], weak[2]], [strong_use, weak_use]):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                        xytext=(0, 5), fontsize=6, color=DARK, ha="center")
        ax.plot([], [], "s--", color=color, label=system.capitalize())
    ax.set_xscale("log")
    ax.set_xlabel("Frozen backbone station score (log axis)")
    ax.set_ylabel(r"Used share of the bound $\tau$ (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(b) Bound usage vs. backbone strength", loc="left")
    fig.tight_layout()
    save(fig, "fig_strength_v3")


def fig_transfer() -> None:
    rows = []
    for family, label in (("gwnet", "Graph WaveNet"), ("mtgnn", "MTGNN"),
                          ("staeformer", "STAEformer (within-day, repaired)"),
                          ("staeformer_pg", "STAEformer (panel-global, original)")):
        path = OUT / f"transfer_analysis_{family}_shanghai.json"
        if not path.exists():
            continue
        analysis = json.load(open(path))
        red = analysis["reduction_clipped_basis"]
        rows.append((label, red["mean"], red["ci95"], family))
    if not rows:
        print("no transfer analyses yet")
        return
    fig, ax = plt.subplots(figsize=(6.9, 1.5))
    y = np.arange(len(rows))[::-1]
    for yi, (label, mean, interval, family) in zip(y, rows):
        color = TEAL if family != "staeformer_pg" else GRAY
        ax.errorbar(mean, yi,
                    xerr=[[mean - interval[0]], [interval[1] - mean]],
                    fmt="o", ms=4, color=color, capsize=3, elinewidth=1.0)
        ax.text(mean, yi + 0.32, f"{mean:+.4f} [{interval[0]:+.4f}, {interval[1]:+.4f}]",
                ha="center", fontsize=6.5, color=DARK)
    ax.axvline(0, color=DARK, lw=0.7, ls=":")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Matched station-score reduction with 95% interval (passengers)")
    ax.set_ylim(-0.6, len(rows) - 0.1)
    save(fig, "fig_transfer_v6")


def fig_ablation() -> None:
    full = [json.load(open(OUT / f"metrics_agcrn_shanghai_seed{s}.json"))["test_metrics"]["station_score"] for s in range(1, 6)]
    full_mean = float(np.mean(full))
    rows = []
    for variant, label in (("no_context", "No context bank"),
                           ("temporal_only", "Temporal only"),
                           ("loose_bound", "Loose bound ($\\tau=50$)"),
                           ("static_only", "Static profile only"),
                           ("temporal_static", "Temporal + static profile")):
        scores = []
        for seed in range(1, 6):
            path = OUT / f"metrics_{variant}_shanghai_seed{seed}.json"
            if not path.exists():
                break
            scores.append(json.load(open(path))["test_metrics"]["station_score"])
        if len(scores) == 5:
            rows.append((label, float(np.mean(scores)), float(np.std(scores, ddof=1))))
    if not rows:
        print("ablation runs incomplete")
        return
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    y = np.arange(len(rows))[::-1]
    ax.axvline(full_mean, color=DARK, ls="--", lw=0.9)
    ax.text(full_mean, 1.02, "MARS-Flow", rotation=0,
            fontsize=6.5, color=DARK, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    for yi, (label, mean, sd) in zip(y, rows):
        ax.errorbar(mean, yi, xerr=sd, fmt="o", ms=4, color=BLUE, capsize=2.5,
                    elinewidth=0.9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Station score (mean $\\pm$ SD, lower is better)")
    save(fig, "fig_ablation_v7")


def main() -> None:
    fig_cross_system()
    fig_strength()
    fig_transfer()
    fig_ablation()


if __name__ == "__main__":
    main()
