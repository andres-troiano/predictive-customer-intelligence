"""Visual style constants for public M5 figures (matplotlib)."""

from __future__ import annotations

# ~720–900 px at default export dpi
FIG_DPI = 100
FIG_WIDTH_IN = 8.0

FIGSIZE_WIDE = (FIG_WIDTH_IN, 4.2)
FIGSIZE_TALL = (FIG_WIDTH_IN, 5.6)
FIGSIZE_SQUARE = (FIG_WIDTH_IN, FIG_WIDTH_IN * 0.72)

FONT_FAMILY = "DejaVu Sans"
FONT_SIZE_TITLE = 11
FONT_SIZE_LABEL = 10
FONT_SIZE_TICK = 9
FONT_SIZE_ANNOT = 8

# Okabe–Ito colorblind-safe palette
COLOR_BLUE = "#0072B2"
COLOR_VERMILLION = "#D55E00"
COLOR_GREEN = "#009E73"
COLOR_ORANGE = "#E69F00"
COLOR_SKY = "#56B4E9"
COLOR_PURPLE = "#CC79A7"
COLOR_GRAY = "#999999"
COLOR_BLACK = "#333333"

MODEL_COLORS = {
    "B0": COLOR_GRAY,
    "Ridge (D1)": COLOR_SKY,
    "D2": COLOR_BLUE,
    "D3": COLOR_GREEN,
    "Hybrid-S2a": COLOR_VERMILLION,
    "Hybrid-S2b": COLOR_ORANGE,
}

LANDMARK_COLORS = {30: COLOR_BLUE, 60: COLOR_VERMILLION}

def apply_matplotlib_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY, "Arial", "Helvetica", "sans-serif"],
            "font.size": FONT_SIZE_TICK,
            "axes.titlesize": FONT_SIZE_TITLE,
            "axes.labelsize": FONT_SIZE_LABEL,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_TICK,
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )