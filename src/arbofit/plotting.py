"""Figure conventions for the manuscript.

Sans-serif type at 7-8 pt, single-column 89 mm and double-column 183 mm widths, hairline axes without
top and right spines, bold lower-case panel letters outside the axes. Arial is asked for first because
that is what the journals want and DejaVu Sans, the matplotlib default, is noticeably wider; the
fallbacks cover machines without it. Type 42 fonts are embedded in the PDF, since Type 3 is rejected.
The categorical palette is the
Okabe-Ito set reduced to six slots and ordered so that adjacent colours stay distinct under
deuteranopia and tritanopia (checked with a CVD validator: worst adjacent-pair Delta E 9.6). Colour
never carries identity alone: every series is labelled directly or in a legend.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
BLUE, VERMILION, GREEN, ORANGE, PURPLE, SKY = PALETTE
INK, INK2, GRAY, GRID = "#111111", "#4d4d4d", "#9a9a9a", "#e8e8e8"
SEQUENTIAL = "Blues"
DIVERGING = "RdBu_r"

MM = 1 / 25.4
SINGLE, ONE_HALF, DOUBLE = 89 * MM, 120 * MM, 183 * MM


def setup() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "legend.fontsize": 6.3,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.titlelocation": "left",
            "axes.titlepad": 3.5,
            "axes.edgecolor": "#5a5a5a",
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.0,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.3,
            "legend.labelspacing": 0.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Mathtext is set to the same sans-serif face so that symbols written as $R_0$ or
            # $R_{T,\\max}$ sit in the line without a change of typeface. Without this matplotlib
            # falls back to DejaVu Sans and the symbols are visibly wider than the surrounding label.
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial:regular",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "it",
        }
    )


def panel_label(ax, letter: str, dx: float = -0.2, dy: float = 1.12) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="left", color=INK)


def tidy(ax, nbins: int = 5) -> None:
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))


def save(fig, path, formats=("png", "pdf")) -> None:
    """Write a figure as ``path.png`` and ``path.pdf`` and close it.

    Both formats, because the PNG goes in a slide and the PDF, with its text still text, goes in a
    manuscript. ``path`` carries no extension.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.with_suffix(f".{ext}"))
    plt.close(fig)


def label_points(ax, xs, ys, labels, pad: float = 3.0, fontsize: float = 5.2, color=None) -> list:
    """Write a label next to each point, moving it until it overlaps nothing already drawn.

    A scatter of a dozen named models has no placement that works for every data set, and a fixed
    offset puts two labels on top of each other as soon as two points come close. Each label is tried
    at eight positions around its point, in order of preference, and takes the first that clears the
    labels already placed, the markers and the edge of the axes. If none of the eight is free the
    label goes to the preferred position anyway, so nothing silently disappears.
    """
    fig = ax.figure
    fig.canvas.draw()
    offsets = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    aligns = {1: "left", -1: "right", 0: "center"}
    vas = {1: "bottom", -1: "top", 0: "center"}
    placed, texts = [], []
    axis_box = ax.get_window_extent()
    pts = [ax.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True)]
    marker_boxes = [(px - 4, py - 4, px + 4, py + 4) for px, py in pts]

    def clashes(box):
        x0, y0, x1, y1 = box
        if x0 < axis_box.x0 or x1 > axis_box.x1 or y0 < axis_box.y0 or y1 > axis_box.y1:
            return True
        for bx0, by0, bx1, by1 in placed + marker_boxes:
            if x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1:
                return True
        return False

    for (x, y), lab in zip(zip(xs, ys, strict=True), labels, strict=True):
        best = None
        for dx, dy in offsets:
            t = ax.annotate(
                lab,
                (x, y),
                xytext=(dx * pad, dy * pad),
                textcoords="offset points",
                fontsize=fontsize,
                ha=aligns[dx],
                va=vas[dy],
                color=color,
            )
            fig.canvas.draw()
            box = t.get_window_extent()
            corners = (box.x0, box.y0, box.x1, box.y1)
            if not clashes(corners):
                best = (t, corners)
                break
            t.remove()
        if best is None:
            dx, dy = offsets[0]
            t = ax.annotate(
                lab,
                (x, y),
                xytext=(dx * pad, dy * pad),
                textcoords="offset points",
                fontsize=fontsize,
                ha=aligns[dx],
                va=vas[dy],
                color=color,
            )
            fig.canvas.draw()
            b = t.get_window_extent()
            best = (t, (b.x0, b.y0, b.x1, b.y1))
        texts.append(best[0])
        placed.append(best[1])
    return texts
