"""Transfer figure entry point.

The figure is generated from the per-family transfer-analysis JSON artifacts
(``outputs/transfer_analysis_*.json``) by
``scripts/plot_revision_figures.py``; no number is hard-coded here. This
wrapper preserves the original script name.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_revision_figures import fig_transfer


if __name__ == "__main__":
    fig_transfer()
