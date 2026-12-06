"""Shared figure style: tueplots NeurIPS sizes and fonts, plus a reduced, direct-labelled look."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tueplots import bundles, figsizes  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "figures"
DATA = PAPER / "data"

METHOD = "#0F4D92"    # our system
METHOD_LIGHT = "#9DB8D9"
BASELINE = "#B64342"  # naive reference / failures
GOOD = "#4E9A5B"
INK = "#272727"
MUTED = "#767676"
GRID = "#E3E3E3"

# Short, human-readable unit names used in every figure and table.
UNIT_NAMES = {
    "t4-auction-btc-202411-us7": "Treasury auction demand",
    "t4-cotpos-202411-us10": "Futures positioning (rank)",
    "t4-cpicomp-202410-us11": "CPI components",
    "t4-credit-event-2023": "Credit events",
    "t4-eps-growth-2024Q3-banks": "Bank EPS growth",
    "t4-eps-yoy-2023Q2-mixed": "EPS direction",
    "t4-fomc-curve-20220728": "Yield changes 2022",
    "t4-fomc-curve-20240918": "Yield changes 2024",
    "t4-macrorev-20240930-us6": "Macro revisions",
    "t4-postearn-20240201-megacap": "Post-earnings reaction",
}


def setup(rel_width: float = 1.0, nrows: int = 1, ncols: int = 1, height_to_width_ratio: float | None = None):
    """Apply the NeurIPS bundle and our overrides; return a figsize."""
    rc = bundles.neurips2024(usetex=False, family="serif", rel_width=rel_width, nrows=nrows, ncols=ncols)
    plt.rcParams.update(rc)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "axes.grid": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })
    size = rc["figure.figsize"]
    if height_to_width_ratio is not None:
        size = (size[0], size[0] * height_to_width_ratio)
    return size


def save(fig, name: str):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
