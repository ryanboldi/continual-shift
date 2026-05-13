"""Shared visual style for paper figures.

Colour palette (light → dark) — five shades of blue with reserved roles:

  ICL          (light)         #5CCDEA
  SFT          (primary)       #3075BC
  Argmax dist. (secondary)     #5FA3C1
  KD distill.  (very dark)     #236091
  highlight                    #2A8AB0

Background #F5F5F5, white dashed grid, no top/right spines, large fonts,
thick lines.

Usage:
    from notebooks.paper_style import apply_style, COLORS, METHODS, panel_setup
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    panel_setup(ax)
    ax.plot(..., linewidth=5, color=COLORS["SFT"], label="SFT")
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = {
    "ICL":      "#5CCDEA",
    "SFT":      "#3075BC",
    "ARGMAX":   "#5FA3C1",
    "KD":       "#236091",
    "HIGHLIGHT": "#2A8AB0",
    "GREY":     "#888888",
}

# Eight relation colours: a darker pastel set tuned for readability on a
# light-grey background. Mix of warm + cool, similar saturation across all
# eight so no single line dominates.
RELATION_COLORS = [
    "#e07a5f",  # terracotta
    "#3d9c8d",  # teal
    "#f2a93b",  # amber
    "#81b29a",  # sage
    "#c8627d",  # rose
    "#7b8cde",  # periwinkle
    "#b08bbb",  # lavender
    "#5d80a8",  # slate blue
]

BACKGROUND = "#F5F5F5"
GRID_COLOR = "white"


def apply_style():
    """Set global rcParams. Call once at the top of any plotting script."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 20,
        "legend.fontsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.2,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def panel_setup(ax):
    """Apply the panel-level visual style (background + grid) to one axes."""
    ax.set_facecolor(BACKGROUND)
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.7, color=GRID_COLOR, linewidth=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def thick_plot(ax, x, y, *, label=None, color=None, linestyle="-", linewidth=5, marker=None, markersize=10):
    """Convenience wrapper for the headline line style."""
    return ax.plot(x, y, color=color, linewidth=linewidth, linestyle=linestyle, marker=marker, markersize=markersize, label=label)
