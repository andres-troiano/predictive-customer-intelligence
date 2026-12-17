"""Visual style constants for public M5 figures (matplotlib)."""

from __future__ import annotations

# Readable at GitHub README / docs widths (~720–900 CSS px)
FIG_DPI = 120
FIG_WIDTH_IN = 8.2

FIGSIZE_WIDE = (FIG_WIDTH_IN, 4.4)
FIGSIZE_TALL = (FIG_WIDTH_IN, 6.2)
FIGSIZE_SQUARE = (FIG_WIDTH_IN, FIG_WIDTH_IN * 0.72)

FONT_FAMILY = "DejaVu Sans"
FONT_SIZE_TITLE = 12
FONT_SIZE_LABEL = 10
FONT_SIZE_TICK = 9
FONT_SIZE_ANNOT = 8
FONT_SIZE_CAPTION = 8

# Okabe–Ito colorblind-safe palette
COLOR_BLUE = "#0072B2"
COLOR_VERMILLION = "#D55E00"
COLOR_GREEN = "#009E73"
COLOR_ORANGE = "#E69F00"
COLOR_SKY = "#56B4E9"
COLOR_PURPLE = "#CC79A7"
COLOR_GRAY = "#999999"
COLOR_BLACK = "#333333"
COLOR_CONFIRM = "#CC79A7"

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
