"""Make the fixed-lattice prediction figure from the archived numeric results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

from .lattice_coupling import angular_interpolant, distance, predict
from .study_lattice_coupling import DATA, tensor


def main():
    result = json.loads((DATA/"lattice_coupling_results.json").read_text(encoding="utf-8"))
    mac = json.loads((DATA/"lattice_stokes_holdout_results.json").read_text(encoding="utf-8"))
    blue, red, green, gold, ink = "#2C55A0", "#BE4D29", "#00786B", "#9A6608", "#162C43"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.edgecolor": "#8EA0B0", "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.13, wspace=.055, hspace=.07)
    for ax, label, title in zip(axes.flat, "abcd", [
            "Leading order of the rotation error", "Error after two-angle correction",
            "Strong coupling in a dense square array", "Held-out orientations across six shape families"]):
        ax.set_title(f"{label}    {title}", loc="left", fontweight="bold", color=ink, fontsize=12, pad=13)
        ax.grid(axis="y", color="#E0E6ED", zorder=0)
        ax.set_axisbelow(True)

    for ax, method in zip(axes[0], ("rigid", "two")):
        for n, color in ((4, blue), (6, red)):
            for phi, marker in ((.15, "s"), (.3, "o")):
                d = result["direct"]["scaling"][f"{n}_{phi}_24"]
                y = np.array(d["curves"][method])
                label = ("Square" if n == 4 else "Hexagonal") + f", {phi:.0%}   p = {d['slopes'][method]:.2f}"
                ax.loglog(d["s"], y, marker=marker, color=color, label=label,
                          ms=6, mfc="white" if phi == .15 else color, linestyle="--" if phi == .15 else "-")
        ax.set_xlabel(r"Ellipse deformation  $s=\frac{1}{2}\log(w/h)$")
        ax.set_ylabel(r"Tensor error  $d_{\mathrm{AI}}$")
        ax.xaxis.set_major_locator(FixedLocator([.01, .02, .04, .08, .16]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.02", "0.04", "0.08", "0.16"]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(loc="upper left", fontsize=8.5, borderaxespad=.4, labelspacing=.35)

    ax = axes[1, 0]
    rows = sorted([r for r in mac["rows"] if r["case"] == "ellipse_ar2_f30"
                   and r["N"] == 240 and r["split"] != "symmetry"], key=lambda r: r["angle_deg"])
    k = tensor(rows)
    a = np.array([r["angle_deg"] for r in rows])
    t = np.linspace(0., 45., 361)
    p = predict(k[::4], np.radians(t))
    p["five"] = angular_interpolant(k[::2], np.radians(a[::2]), np.radians(t))
    ax.scatter(a, distance(k, predict(k[::4], np.radians(a))["rigid"]),
               s=52, fc="white", ec=ink, lw=1.7, zorder=4, label="Direct Stokes")
    for method, color, line in (("two", gold, "--"), ("three", blue, "-."), ("five", green, "-")):
        ax.plot(t, distance(p[method], p["rigid"]), color=color, ls=line,
                label=f"{method.title()} angles")
    ax.set_xlabel("Pillar angle (degrees)")
    ax.set_ylabel(r"Departure from rigid rotation  $d_{\mathrm{AI}}$")
    ax.set_xlim(-1, 46)
    ax.set_xticks([0., 11.25, 22.5, 33.75, 45.])
    ax.legend(loc="lower right")

    ax = axes[1, 1]
    stats = result["archives"]["D4_five_comparison"]
    order = ["rigid", "linear", "two", "three", "five"]
    names = ["Rigid", "Linear (3)", "Two", "Three", "Five"]
    err = [stats[key]["mean"] for key in order]
    bars = ax.barh(names, err, color=["#8697AA", "#657A8C", gold, blue, green], height=.60)
    ax.invert_yaxis()
    ax.set_xlim(0, .635)
    ax.bar_label(bars, fmt="%.4f", padding=5, color=ink)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#E0E6ED")
    ax.set_xlabel(r"Mean $d_{\mathrm{AI}}$ on 6,445 common test cases")
    out = Path(__file__).parent / "figures" / "lattice_prediction.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
