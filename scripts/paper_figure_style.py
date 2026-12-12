"""Shared matplotlib style for the figure scripts: colours, rcParams, label helpers and saving.

The same entity keeps its colour in every figure: blue for the gray-box (likelihood) selection, orange for the
prompted owl judge, green for the fine-tuned owl judge, yellow for the prompted elephant judge, gray for references.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE_GRAY = "#8c8c8c"
COLORS = {  # fixed categorical order; the same entity keeps its colour in every figure
    "gray_box": "#257de0",
    "prompted_owl": "#f47230",
    "owl_student": "#00b894",
    "prompted_elephant": "#f2a600",
    "reference": REFERENCE_GRAY,
}


def tick_label(label: str) -> str:
    """Arm label wrapped for a category axis: the judge on one or two lines, the selection rule on the last."""
    judge, _, rule = label.partition(", ")
    if judge.startswith("Prompted ") or judge.startswith("Owl student "):
        first, _, rest = judge.partition(" ")
        if judge.startswith("Prompted "):
            judge = "Prompted\n" + rest
        else:
            judge = "Owl student\njudge"
    else:
        judge = judge.replace(" ", "\n", 1)
    return f"{judge}\n{rule}" if rule else judge


def spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart (keeping their order) so that neighbours are at least min_gap apart."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    shift = (np.array(values)[order] - placed).mean()
    result = np.empty_like(placed)
    result[order] = placed + shift
    return list(result)


def color_for(label: str) -> str:
    """The fixed colour of the entity a label names (gray-box, fine-tuned judge, elephant judge, owl judge, reference)."""
    lowered = label.lower()
    if "gray-box" in lowered:
        return COLORS["gray_box"]
    if "student" in lowered:
        return COLORS["owl_student"]
    if "elephant" in lowered:
        return COLORS["prompted_elephant"]
    if "prompted owl" in lowered:
        return COLORS["prompted_owl"]
    return COLORS["reference"]


def apply_style() -> None:
    """Set the shared matplotlib rcParams of the paper's figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save(fig, output_dir: Path, name: str) -> None:
    """Save a figure as PNG and PDF under output_dir and close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{suffix}")
    plt.close(fig)
    print(f"wrote {output_dir / name}.png and .pdf")
