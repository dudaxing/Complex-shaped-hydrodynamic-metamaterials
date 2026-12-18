"""Reproduce the output-field comparison and the boundary-compatible restart."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).parent
FIG = BASE/"figures"
DEV = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
LABELS = ("Circular cloak", "Circular concentrator", "Circular rotator",
          "Complex cloak", "Complex concentrator", "Complex rotator")
NAVY, TEAL, RUST, GRAY = "#143451", "#007B74", "#B84F30", "#617591"


def read(key):
    return json.loads((BASE/"data"/f"{key}.json").read_text(encoding="utf8"))


def layout():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=.2, h_pad=.15, wspace=.05)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE6EF")
    return fig, axes


def comparison():
    d = read("neighbor_mfdco_results")["devices"]
    fig, (a, b) = layout()
    series = [("legacy", "Original", GRAY, "s"), ("field", "Field offset", RUST, "^"),
              ("coarse", "Stokes increment", "#8762A4", "D"), ("coupled", "Coupled", TEAL, "o")]
    a.set_title("a    Prediction error on 30 new layouts", loc="left")
    b.set_title("b    Change in M25 loss vs. original", loc="left")
    for j, (method, label, color, marker) in enumerate(series):
        err, loss = [], []
        for dev in DEV:
            # Candidate 0 anchors the prediction and candidate 1 is the old update.
            errors = d[dev]["evaluation"][method]["errors_excluding_anchor"][1:]
            err.append(np.mean([e["W"] for e in errors]))
            v = d[dev]["validation"]
            base = v["M25"][str(v["selected"]["legacy"])]["L"]
            loss.append(100*(v["M25"][str(v["selected"][method])]["L"]/base-1))
        for ax, points in [(a, err), (b, loss)]:
            ax.scatter(points, np.arange(len(DEV))+(j-1.5)*.158, color=color,
                       label=label, marker=marker, s=36, edgecolors="white", lw=.45)
    for ax in (a, b):
        ax.set(yticks=np.arange(6), ylim=(5.6, -.6))
        for j in range(5):
            ax.axhline(j+.5, color="#EFF2F5", lw=1, zorder=0)
        ax.tick_params(axis="y", length=0)
    a.set_xscale("log")
    a.set_xticks([.002,.005,.01,.02,.05])
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.axvline(0, color=NAVY, lw=.8, zorder=0)
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100, decimals=1))
    b.set_xlim(-1.55, 2.4)
    a.set_yticklabels(LABELS)
    a.set_xlabel(r"Mean $\|\widehat W-W_{20}\|_2$   ·   log scale")
    b.set_yticklabels([])
    b.set_xlabel("Relative change   ·   negative is better")
    h, names = a.get_legend_handles_labels()
    fig.legend(h, names, ncol=4, loc="outside lower center")
    fig.savefig(FIG/"neighbor_mfdco.png", dpi=170)
    plt.close(fig)


def boundary():
    d = read("neighbor_boundary_results")
    v = read("lattice_mfdco_results")["cases"]
    a = v["comp_rot_full_direct"]
    b = v["comp_rot_deployed"]
    j = d["selected"]["coupled"]
    c = d["M25"][str(j)]
    fig, (left, right) = layout()
    left.set_title("a    Complex rotator   /   radial profile", loc="left")
    right.set_title("b    M25 validation", loc="left")
    s = np.linspace(0, 1, 160)
    for i, (old, color, label, style) in enumerate(((b, RUST, "Original prediction", "-"),
        (a, GRAY, "Direct catalog", "--"), (None, TEAL, "Matched boundaries", "-"))):
        if old is not None:
            A, B, C = old["passes"][old["selected"]-1]["x"][:3]
            r = old["M25"]
            z = [r[k] for k in ("E_worst", "J_core_spectral", "L_comb")]
        else:
            A, B, C = d["candidate"][j]["x"][:3]
            z = [c[k] for k in ("E", "J", "L")]
        y = 1+A*(2*s-1)+B*(6*s**2-6*s+1)+C*s*(1-s)*(2*s-1)
        left.plot(s, y, style, color=color, lw=2.1, label=label, zorder=4 if i==1 else 2)
        bars = right.barh(np.arange(3)+(i-1)*.235, z, height=.209, color=color)
        right.bar_label(bars, labels=[f"{e:.5f}" for e in z], padding=4, fontsize=9)
    left.set(xlabel="Normalized log radius   s", ylabel="Profile   P(s)", xlim=(0, 1), ylim=(-.04, 1.62))
    left.grid(axis="y", color="#DFE6EF")
    right.set(yticks=np.arange(3), yticklabels=["Exterior E", "Core J", "Total L"],
              xlim=(0, .028), ylim=(2.58, -.58), xlabel="Loss   ·   lower is better")
    h, names = left.get_legend_handles_labels()
    fig.legend(h, names, ncol=3, loc="outside lower center")
    fig.savefig(FIG/"neighbor_boundary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10, "text.color": NAVY, "axes.labelcolor": NAVY,
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "axes.edgecolor": "#94A8B7", "xtick.color": NAVY, "ytick.color": NAVY,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    FIG.mkdir(exist_ok=True)
    comparison()
    boundary()
