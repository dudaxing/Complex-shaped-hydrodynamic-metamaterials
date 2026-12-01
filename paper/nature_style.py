"""Nature Portfolio / Nature Communications unified Matplotlib styling & dual PDF/PNG exporter.

Specifications:
  - Full double-column width : 180 mm (7.087 in)
  - Single-column width      : 88 mm  (3.465 in)
  - Typography               : Arial sans-serif, TrueType embedded (pdf.fonttype = 42)
  - Panel labels             : Bold lowercase a, b, c... (9 pt, top-left outside axis)
  - Zero in-figure suptitles : Clean publication aesthetic (titles belong in figure legends)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM_TO_IN = 1.0 / 25.4
SINGLE_COL_IN = 88.0 * MM_TO_IN
DOUBLE_COL_IN = 180.0 * MM_TO_IN

# Colorblind-safe Okabe-Ito + Nature palette
PAL = {
    "paper":      "#C0392B",  # Deep crimson (Paper Gen 0)
    "paper_lt":   "#F2B5AE",  # Soft rose
    "curr":       "#005F99",  # Nature deep blue (Current Final)
    "curr_lt":    "#7FB3D5",  # Sky blue
    "micro":      "#009E73",  # Bluish green (Current Pure Micro / Capsule)
    "cont":       "#E69F00",  # Vivid orange (Continuum Ideal / V3)
    "gielis":     "#CC5500",  # Burnt coral (Gielis / Active-9D)
    "ellipse":    "#0072B2",  # Blue (S1 Ellipse)
    "fish":       "#D55E00",  # Vermilion / Amber (S4 Fish)
    "superell":   "#6C5CE7",  # Violet (S3 Superellipse)
    "rect":       "#5D6D7E",  # Slate gray (S0 Rectangle)
    "neutral":    "#7F8C8D",
    "dark":       "#1C2833",
}

SHAPE_PAL = {
    0: "#5D6D7E",  # S0 Rectangle
    1: "#0072B2",  # S1 Ellipse
    2: "#009E73",  # S2 Capsule
    3: "#6C5CE7",  # S3 Superellipse
    4: "#E69F00",  # S4 Fish
    5: "#D55E00",  # S5 Gielis / Active-9D
}


def apply_nature_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 7.2,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": 6.2,
        "legend.framealpha": 0.90,
        "legend.edgecolor": "#CCCCCC",
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def add_panel_label(ax, label, x=-0.13, y=1.06, fontsize=9.0):
    """Place bold lowercase Nature panel label (a, b, c...) cleanly outside top-left."""
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", va="bottom", ha="left",
        color="#000000", family="Arial",
    )


def save_nature_fig(fig, out_dir, stem, png_dpi=600):
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    png_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=png_dpi)
    plt.close(fig)
    return pdf_path, png_path
