"""TND LAB house style for the manuscript figures -- https://tnd-lab.work

Figure text is rendered by the same LaTeX engine and fonts as the paper body,
figures are drawn at their final width (one IEEEtran column or the full text
width) so nothing is rescaled, ticks point inward, colors come from the TND
LAB palette, and every figure is written to ``figures/`` as PDF.

The proposed method (the legitimate-rate map) is always ``tnd_green``;
references (full CSI, the identity allocation) are black and gray.
"""
from __future__ import annotations

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paths import FIGURES  # noqa: E402

COL_W = 3.5     # IEEEtran column width (in)
TEXT_W = 7.16   # IEEEtran text width (in), for figure* panels

LABEL_SIZE = 8
TICK_SIZE = 7
LEGEND_SIZE = 6.4
PANEL_SIZE = 8

# Hollow, thin-edged markers for every line.
MK = {"mfc": "none", "mew": 0.6, "ms": 3.4}

# The trailing number is the contrast ratio against white. The light group is
# for fills and bands only.
COLORS = {
    "tnd_black":  "#000000",  # 21.0:1
    "tnd_blue":   "#0018A8",  # 12.4:1
    "tnd_purple": "#6B3FA0",  #  7.4:1
    "tnd_green":  "#086C46",  #  6.5:1
    "tnd_gray":   "#6E6E6E",  #  5.1:1
    "tnd_red":    "#ED1B24",  #  4.4:1
    "tnd_cyan":   "#00A9CE",
    "tnd_gold":   "#D4AA00",
    "tnd_orange": "#FF9800",
    "tnd_yellow": "#FEDF00",
}
PROPOSED = COLORS["tnd_green"]
REFERENCE = COLORS["tnd_black"]
MUTED = COLORS["tnd_gray"]

USE_TEX = shutil.which("latex") is not None

# Allocators. PPO actors are blue, Q-learning agents are red, the literature
# cuts are purple; the line style and the marker separate them inside a family.
COLOR = {
    "identity": MUTED,
    "rate_map": PROPOSED,
    "physics": COLORS["tnd_blue"],
    "embedding": COLORS["tnd_blue"],
    "categorical": COLORS["tnd_blue"],
    "sac": COLORS["tnd_purple"],
    "factored": COLORS["tnd_purple"],
    "auxddqn": COLORS["tnd_red"],
    "ddqn": COLORS["tnd_red"],
    "atrtr": COLORS["tnd_red"],
}
LABEL = {
    "identity": "Identity",
    "rate_map": "Rate map",
    "physics": "Physics PPO",
    "embedding": "Embedding PPO",
    "categorical": "Categorical PPO",
    "sac": "Discrete SAC",
    "factored": "Factored PPO",
    "auxddqn": "Aux. DDQN",
    "ddqn": "DDQN",
    "atrtr": "AT--RTR" if USE_TEX else "AT–RTR",
}
STYLE = {
    "rate_map": dict(ls="-", marker="o"),
    "physics": dict(ls="-", marker="s"),
    "embedding": dict(ls=":", marker="D"),
    "categorical": dict(ls="--", marker="^"),
    "sac": dict(ls="-", marker="P"),
    "factored": dict(ls="--", marker="X"),
    "auxddqn": dict(ls=":", marker="v"),
    "ddqn": dict(ls="-", marker="D"),
    "atrtr": dict(ls="--", marker="v"),
}

# Regret of the rate map and its three bounds (regime sweep, MIMO figure).
BOUND_SERIES = (
    ("bound_inr", MUTED, ":", "v"),
    ("bound_damage", COLORS["tnd_purple"], "--", "s"),
    ("bound_gap", COLORS["tnd_blue"], "-.", "^"),
    ("regret", PROPOSED, "-", "o"),
)


def setup_plot_style(use_tex=USE_TEX):
    """IEEEtran sets Times for text and Computer Modern for mathematics;
    ``\\usepackage{times}`` reproduces both, so figure text matches the body."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "mathtext.rm": "serif",
        "text.usetex": use_tex,
        "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}",
        "font.size": LABEL_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": LABEL_SIZE,
        "axes.linewidth": 0.6,
        "legend.fontsize": LEGEND_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "lines.linewidth": 1.15,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "0.88",
        "grid.linewidth": 0.65,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.6",
        "legend.fancybox": False,
        "legend.handlelength": 2.2,
        "legend.borderpad": 0.35,
        "legend.labelspacing": 0.25,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


setup_plot_style()


def panel_label(axis, label, loc="left"):
    """Bold panel tag in a corner of the axes; not a title.

    ``loc`` is ``left`` or ``right`` (upper corners), ``lower left`` or ``lower right``.
    """
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.05, "bottom") if loc.startswith("lower") else (0.96, "top")
    text = rf"\textbf{{{label}}}" if plt.rcParams["text.usetex"] else label
    axis.text(x, y, text, transform=axis.transAxes, va=va, ha=ha,
              fontsize=PANEL_SIZE, fontweight="bold", zorder=5,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})


def save(fig, name):
    """Strip titles, write ``figures/<name>.pdf`` and ``.png``, and close the figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for axis in fig.axes:
        axis.set_title("")
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path)
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"Saved {path} and {png.name}", flush=True)
    return path
