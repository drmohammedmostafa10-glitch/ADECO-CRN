"""Shared figure style for the paper (static PNG 300 dpi + vector PDF).

Colour follows the entity: every method keeps the same colour in every figure. Each method also
has its own marker and line style, so the figures stay readable in grayscale print and for
colour-vision-deficient readers. Categorical colours are the validated default palette in its
fixed slot order (blue, orange, aqua, yellow, magenta, green, violet, red).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .utils import RESULTS_DIR, ensure_dirs  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# entity -> (colour, marker, linestyle)
STYLE = {
    # network schemes
    "ADECO-CRN": (SLOTS[0], "o", "-"),
    "Non-cooperative": (SLOTS[1], "s", "--"),
    "ECOM": (SLOTS[2], "^", "-."),
    "Q-learning": (SLOTS[3], "D", ":"),
    "Cooperative CV": (SLOTS[4], "v", (0, (5, 2, 1, 2))),
    # optimisers
    "HAP": (SLOTS[0], "o", "-"),
    "HAP-A": (SLOTS[6], "P", "-"),
    "AVOA": (SLOTS[1], "s", "--"),
    "PSO": (SLOTS[2], "^", "-."),
    "GWO": (SLOTS[3], "D", ":"),
    "HAP-seq": (SLOTS[4], "v", (0, (5, 2, 1, 2))),
    # detectors
    "CNN": (SLOTS[0], "o", "-"),
    "CNN + gain aug.": (SLOTS[6], "P", (0, (3, 1, 1, 1))),
    "ADTL (LSTM)": (SLOTS[2], "^", "-."),
    "LSTM raw IQ + gain aug.": (SLOTS[4], "v", (0, (5, 2, 1, 2))),
    "Energy detector": (SLOTS[1], "s", "--"),
    "CAV": (SLOTS[3], "D", ":"),
    "ADTL raw IQ": (SLOTS[7], "X", (0, (4, 1, 1, 1))),
    "ADTL all features": (SLOTS[5], "h", (0, (1, 1))),
    # fusion rules
    "Trust-weighted (proposed)": (SLOTS[0], "o", "-"),
    "Trust-weighted (agreement only)": (SLOTS[6], "X", (0, (3, 1, 1, 1))),
    "Majority": (SLOTS[1], "s", "--"),
    "OR": (SLOTS[2], "^", "-."),
    "AND": (SLOTS[3], "D", ":"),
    "Chair-Varshney": (SLOTS[4], "v", (0, (5, 2, 1, 2))),
    "DNN fusion": (SLOTS[5], "P", (0, (1, 1))),
}
_fallback = iter(SLOTS * 4)


def style(name):
    if name not in STYLE:
        STYLE[name] = (next(_fallback), "x", "-")
    c, m, ls = STYLE[name]
    return {"color": c, "marker": m, "linestyle": ls}


# Figures are drawn at their printed size, so the font sizes below are the printed sizes.
# FULL: text width of a double-column journal page (IEEE 7.16 in, Elsevier 7.48 in, Springer 6.93 in).
# HALF: one column (IEEE 3.5 in, Elsevier 3.54 in).
FULL = 7.0
HALF = 3.4
FS = 8.0       # axis labels and titles
FS_SMALL = 7.0  # tick labels, legends, annotations: the smallest text in any figure


def setup():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        # Arial/Helvetica, as most journals ask for; DejaVu Sans where neither is installed
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": "stixsans",
        "font.size": FS,
        "axes.titlesize": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS_SMALL + 0.5,
        "ytick.labelsize": FS_SMALL + 0.5,
        "legend.fontsize": FS_SMALL + 0.5,
        "figure.titlesize": FS,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
        "axes.titlepad": 4.0,
        "text.color": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.2,
        "lines.markeredgecolor": "white",
        "lines.markeredgewidth": 0.6,
        "errorbar.capsize": 1.5,
        "hatch.linewidth": 0.6,
        "patch.linewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.35,
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
        "pdf.fonttype": 42,
    })


def subplots(nrows=1, ncols=1, width=FULL, height=2.6, **kw):
    """Figure at its printed size with constrained layout (so `top_legend` can sit outside the axes)."""
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)


def top_legend(fig, handles, labels, ncol, **kw):
    """One shared legend above all panels."""
    return fig.legend(handles, labels, loc="outside upper center", ncol=ncol, **kw)


def panel_titles(axes, titles=None):
    """(a), (b), ... at the top left of each panel, followed by an optional title."""
    import numpy as np
    axes = np.ravel(axes)
    titles = titles or [""] * len(axes)
    for k, (ax, t) in enumerate(zip(axes, titles)):
        ax.set_title(f"({chr(97 + k)}) {t}".rstrip(), loc="left")


# Internal method keys -> names printed in the figures (the keys stay unchanged in the saved results).
DISPLAY = [
    (" (original ADTL)", ""),
    ("LSTM raw IQ + gain aug.", "LSTM, raw I/Q + gain aug."),
    ("ADTL (LSTM)", "LSTM, selected features"),
    ("ADTL raw IQ", "LSTM, raw I/Q"),
    ("ADTL all features", "LSTM, all features"),
]


def _rename(s):
    for old, rep in DISPLAY:
        s = s.replace(old, rep)
    return s


def _display_names(fig):
    import matplotlib.text as mtext
    import matplotlib.ticker as mticker
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if _rename(s) != s:
            t.set_text(_rename(s))
    for ax in fig.axes:  # tick labels are redrawn from their formatter
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, mticker.FixedFormatter):
                f.seq = [_rename(str(s)) for s in f.seq]
            elif isinstance(f, mticker.FuncFormatter):  # set_ticks(..., labels) in recent matplotlib
                f.func = (lambda g: lambda x, pos=None: _rename(str(g(x, pos))))(f.func)


def save(fig, name: str, subdir: str = "figures"):
    out = Path(RESULTS_DIR) / subdir
    ensure_dirs(out)
    _display_names(fig)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    bb = fig.get_tightbbox()
    if bb.width > FULL + 0.15:
        print(f"WARNING: {subdir}/{name} is {bb.width:.2f} in wide; it will be printed smaller than drawn "
              f"(page width {FULL} in)")
    plt.close(fig)
    return out / f"{name}.png"
