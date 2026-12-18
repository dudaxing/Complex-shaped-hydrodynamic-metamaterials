"""Plot shape-derivative checks and M25 validation, using only committed JSON."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

DATA = Path(__file__).parent/"data"
FIG = DATA.parent/"figures"
DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
LABELS = ("Circular cloak", "Circular concentrator", "Circular rotator",
          "Complex cloak", "Complex concentrator", "Complex rotator")
NAVY, TEAL, RUST = "#193752", "#00796D", "#C15032"


def read(tag):
    return json.loads((DATA/f"lattice_{tag}_results.json").read_text(encoding="utf8"))


def beta_plot():
    r = read("shape_derivative")
    f, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.35), layout="constrained")
    f.get_layout_engine().set(w_pad=.15, h_pad=.14, wspace=.05)
    for n, marker, color, label in [(4, "o", NAVY, "Square"), (6, "s", TEAL, "Hexagonal")]:
        rows = [a for a in r["rows"] if a["level"] == 24 and a["n"] == n and a["extension"] == "linear"]
        left.plot([a["fraction"] for a in rows], [a["beta"] for a in rows], color=color, marker=marker,
                  ms=7, lw=1.7, label=label+("   (first order)" if n == 4 else "   (second order)"))
        for row in rows:
            delta = (12 if n == 4 else -12) if row["fraction"] < .3 else (-18 if n == 4 else 10)
            left.annotate(f"{row['beta']:.4f}", (row["fraction"], row["beta"]),
                          (-11 if n == 4 and row["fraction"] == .15 else 0, delta),
                          textcoords="offset points", color=color,
                          ha="center", va="center", fontsize=9)
        vals = sorted((v for v in r["predictions"] if v["level"] == 24 and
                       v["n"] == n and np.isclose(v["aspect"], 1.25)), key=lambda v: v["fraction"])
        pos = np.arange(len(vals))+(-.18 if n == 4 else .18)
        bars = right.bar(pos, [v["mismatch_rel_L2"] for v in vals], color=color, width=.33, label=label)
        right.bar_label(bars, labels=[f"{100*b.get_height():.2f}%" for b in bars], fontsize=9, padding=4)
    left.set_title("a    Angular coupling from the circular cell", loc="left")
    left.set_ylabel(r"Leading coefficient  $\beta_n$")
    left.set_xticks([.05, .15, .30])
    left.xaxis.set_major_formatter(PercentFormatter(1, 0))
    left.set(xlim=(.01, .34), ylim=(-.15, 1.99))
    left.legend(loc="upper left")
    right.set_title("b    Prediction at a new aspect ratio of 1.25", loc="left")
    right.set_ylabel(r"Relative $L_2$ error of rotation mismatch")
    right.set_xticks(range(3), ["5%", "15%", "30%"])
    right.set_ylim(0, .048)
    right.yaxis.set_major_formatter(PercentFormatter(1, 0))
    right.legend(loc="upper left")
    for a in (left, right):
        a.set_xlabel("Solid fraction")
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E3EBF0")
    f.savefig(FIG/"lattice_beta.png", dpi=190)
    plt.close(f)


def selection_plot():
    report = read("mfdco")
    example = report["example"]
    initial = list(report["initial_targets"].values())
    f, (a, b) = plt.subplots(1, 2, figsize=(11.7, 4.3), layout="constrained")
    f.get_layout_engine().set(w_pad=.16, h_pad=.17, wspace=.06)
    series = [("zero_beta", r"$\beta$ off", RUST, "s--"), ("hybrid", r"$\beta$ on", TEAL, "o-"),
              ("three", "Three angles", "#8477B2", "^:"), ("direct", "Direct", NAVY, ".-")]
    for j, (mode, name, color, style) in enumerate(series):
        eig = np.linalg.eigvalsh(example["tensors"][mode])
        a.plot(example["angles"], eig[:, 1]/eig[:, 0], style, lw=1.7, ms=5,
               color=color, label=name, markerfacecolor="white" if j < 3 else color)
        eligible = sum(s[mode]["eligible"] for s in initial)
        n = sum(s[mode]["shell"] for s in initial)
        b.barh(j, eligible/n, color=color, height=.50)
        b.text(eligible/n+.012, j, f"{eligible:,}   ({100*eligible/n:.2f}%)",
               va="center", color=color, fontsize=10, weight="bold")
    a.set_title("a    Ellipse with axes 0.74 and 0.54", loc="left")
    a.set(xlabel="Pillar orientation (degrees)", ylabel=r"Anisotropy   $\lambda_{\max}/\lambda_{\min}$",
          xticks=example["angles"], ylim=(.9, 3.54))
    a.set_axisbelow(True)
    a.grid(axis="y", color="#E3EBF0")
    a.legend(loc="lower left", fontsize=9)
    b.set_title("b    Near-circular ellipses selected at initialization", loc="left")
    b.set(yticks=range(4), yticklabels=[s[1] for s in series], xlim=(0, .71), ylim=(3.65, -.65))
    b.xaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_xlabel(f"Share of {n:,} shell positions across six devices")
    b.set_axisbelow(True)
    b.grid(axis="x", color="#E3EBF0")
    f.savefig(FIG/"lattice_selection.png", dpi=180)
    plt.close(f)


def device_plot():
    r = read("mfdco")
    def get(key, mode):
        return r["cases"][f"{key}_{mode}"]["M25"]
    order = ("rigid", "two", "zero_beta", "hybrid", "three", "five", "direct", "full_direct", "deployed")
    mat = np.array([[get(key, mode)["L_comb"] for mode in order] for key in DEVICES])
    f, (a, b) = plt.subplots(1, 2, figsize=(14.2, 5.25), layout="constrained",
                             gridspec_kw=dict(width_ratios=[3.5, 1.5]))
    f.get_layout_engine().set(w_pad=.16, h_pad=.17, wspace=.04)
    colors = LinearSegmentedColormap.from_list("loss", ["#EFF8F5", "#94CCC2", "#358D8D", "#143A56"])
    z = np.vstack([mat[:, :7], mat[:, :7].mean(axis=0)])
    a.imshow(z, cmap=colors, vmin=0., vmax=z.max(), aspect="auto")
    for (i, j), value in np.ndenumerate(z):
        a.text(j, i, f"{value:.4f}", ha="center", va="center",
               color="white" if value > .62*z.max() else NAVY, weight="bold" if i == 6 else "normal")
    a.axhline(5.5, lw=3, color="white")
    a.set_xticks(range(7), ["Rigid", "Two", r"$\beta$ off", r"$\beta$ on", "Three", "Five", "Direct"])
    a.set_yticks(range(7), (*LABELS, "Mean"))
    a.tick_params(length=0, pad=8)
    a.set_title("a    Matched library   /   45,900 candidates", loc="left", pad=12)
    a.set_xlabel("M25 combined loss    ·    Lower is better", labelpad=12)
    b.set_title("b    Original V6 library   /   100,741", loc="left", pad=12)
    for j, (name, color, delta) in enumerate([("Direct", NAVY, -.17), ("Prediction", RUST, .17)]):
        y = np.arange(7)+delta
        vals = np.r_[mat[:, j+7], mat[:, j+7].mean()]
        bars = b.barh(y, vals, height=.30, color=color, label=name)
        b.bar_label(bars, labels=[f"{v:.4f}" for v in vals], padding=4, fontsize=8)
    b.axhline(5.5, lw=1, color="#B0C0CE")
    b.set(ylim=(6.5, -.5), xlim=(0, mat[:, 7:].max()*1.34))
    b.set_yticks([])
    b.set_xlabel("M25 combined loss", labelpad=12)
    b.legend(loc="upper right", fontsize=9)
    f.savefig(FIG/"lattice_mfdco.png", dpi=185)
    plt.close(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--beta-only", action="store_true")
    plt.rcParams.update({"font.size": 10, "text.color": NAVY, "axes.labelcolor": NAVY,
                         "axes.edgecolor": "#94A8B7", "xtick.color": NAVY, "ytick.color": NAVY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.titleweight": "bold", "axes.titlepad": 12})
    FIG.mkdir(exist_ok=True)
    beta_plot()
    if not p.parse_args().beta_only:
        selection_plot()
        device_plot()
