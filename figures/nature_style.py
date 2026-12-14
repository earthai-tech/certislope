"""Shared Nature-style settings of the v3 paper figures.

The same rcParams, colours and helpers as ``fig03_heave_scenarios.py``:
Arial, at least 8 pt (journal lettering 8-12 pt;
panel letters 9.5 pt bold), editable text in SVG (``svg.fonttype`` none) and
TrueType fonts in PDF/EPS, 119 mm full width.
"""
from pathlib import Path

import matplotlib as mpl

HERE = Path(__file__).resolve().parent
MM = 1 / 25.4
FULL_W = 119 * MM
INK = "#222222"
GREY = "#9a9a9a"
HEAVE = "#762a83"
HOT = "#d7301f"
# Okabe-Ito
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", vermilion="#D55E00",
          purple="#CC79A7", black="#000000")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.minor.width": .4, "ytick.minor.width": .4,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.labelpad": 3, "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False, "legend.handlelength": 1.4,
    "legend.borderaxespad": .2, "legend.labelspacing": .25,
})


FS = 8          # minimum lettering (pt)
FS_LETTER = 9.5  # panel letters (pt)


def letter(ax, s, x=-.2, y=1.0):
    """Bold lower-case panel letter at the top left of ``ax``."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_LETTER,
            fontweight="bold", va="bottom", ha="left")


def despine(ax):
    """Remove the top and right spines."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def export(fig, stem):
    """Write PDF, SVG, EPS and 600-dpi PNG next to the script."""
    for ext in ("pdf", "svg", "eps", "png"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=600,
                    bbox_inches="tight", pad_inches=.02)
