"""Regenerate the companion figure from the archives and three MAC velocity fields."""
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from .neighbor_schur import direct
from .neighbor_schur_gap import equal_squares


def main():
    root = Path(__file__).parent

    def read(name):
        f = root/"data"/f"neighbor_schur_{name}.json"
        return json.loads(f.read_text(encoding="utf-8"))["rows"]

    work = read("results")
    gap = read("gap")
    fem = read("fem")
    m = 80
    dark, blue, red, teal = "#162C43", "#315A9F", "#B74B23", "#00756C"
    plt.rcParams.update({"font.size": 10, "text.color": dark, "axes.labelcolor": dark,
                         "axes.edgecolor": "#889FAD", "xtick.color": dark, "ytick.color": dark,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.fontsize": 9})
    fig = plt.figure(figsize=(12.5, 8.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=.13, h_pad=.12, wspace=.055, hspace=.07)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.16, 1])
    upper, lower = grid[0].subgridspec(1, 3), grid[1].subgridspec(1, 2)
    top = [fig.add_subplot(slot) for slot in upper]
    axes = [fig.add_subplot(slot) for slot in lower]
    titles = ["Uniform", "Stripes", "Checkerboard",
              "Throughput as the corner gap closes", "Velocity errors on selected 3 × 3 patches"]
    for a, letter, title in zip(top+axes, "abcde", titles):
        a.set_title(f"{letter}    {title}", loc="left", pad=12, fontsize=12, fontweight="bold")
    for ax, (name, tiles) in zip(top, equal_squares().items()):
        data = next(x for x in work if x["case"] == name and x["m"] == m
                    and x["boundary"] == "periodic")
        (u, v, _), q, _ = direct(tiles, m, True)
        np.testing.assert_allclose(q, data["direct_cells"], atol=1.e-12)
        ux = (u[:-1, :, 1]+u[1:, :, 1])/2
        uy = (v[:, :-1, 1]+v[:, 1:, 1])/2
        k0 = data["independent"]["K"][1][1]
        speed = np.hypot(ux, uy)/k0
        img = ax.imshow(speed.T, origin="lower", extent=(0, 2, 0, 2), cmap="YlGnBu",
                        vmin=0, vmax=6, interpolation="bilinear")
        for i, j in np.ndindex(2, 2):
            _, w, _, theta = tiles[i][j]
            c, s = np.cos(theta), np.sin(theta)
            a = w/2*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            p = a @ np.array([[c, s], [-s, c]])+[i+.5, j+.5]
            ax.add_patch(Polygon(p, facecolor="#233446", edgecolor="white", lw=.75))
            ax.text(i+.5, j+.5, "+" if theta > 0 else "−", color="white",
                    fontsize=17, ha="center", va="center")
        ax.set(xticks=[], yticks=[], xlabel=r"$K_{yy}/k_0$"+f"  =  {data['direct_K'][1][1]/k0:.3f}")
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.colorbar(img, ax=top, fraction=.025, pad=.015, shrink=.91, extend="max",
                 label=r"Speed / $k_0$ under a unit $y$ drive")
    for ax in axes:
        ax.grid(axis="y", color="#DDE4EC")
        ax.set_axisbelow(True)
    left, right = axes
    for res, sym, color in [(80, "o", "#889FAD"), (120, "s", red), (160, "D", teal)]:
        r = [z for z in gap if z["m"] == res]
        left.scatter([z["gap"] for z in r], [z["ratio"] for z in r],
                     s=42, fc="none", ec=color, lw=1.5, marker=sym, label=f"MAC {res}", zorder=3)
    r = [z for z in fem if z["q"] == 3 and "stripe" not in z]
    left.plot([z["gap"] for z in r], [z["ratio"] for z in r], color=blue, lw=2,
              label="Conforming P2/P1")
    left.set(xlabel=r"Relative gap $\delta$ between opposing corners",
             ylabel=r"$k_{\mathrm{checker}}/k_{\mathrm{uniform}}$",
             xlim=(.018, .252), ylim=(0, 1), xticks=[.03, .06, .09, .12, .18, .24])
    left.legend(loc="upper left")
    tags = ("circ_rot_hybrid", "comp_rot_deployed")
    r = [next(z for z in work if z["m"] == m and z["boundary"] == bc and z["case"] == tag)
         for bc in ("periodic", "open") for tag in tags]
    for off, key, label, color in [(-.18, "independent", "Independent cells", blue),
                                    (.18, "darcy", "Piecewise Darcy", teal)]:
        values = [100*z[key]["field_rel"] for z in r]
        bars = right.bar(np.arange(4)+off, values, width=.33, color=color, label=label)
        right.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    right.set(ylim=(0, 54), ylabel="Relative error of cell averages (%)", xticks=np.arange(4),
              xticklabels=["Circular\nperiodic", "Complex\nperiodic", "Circular\nopen", "Complex\nopen"])
    right.legend(loc="upper right")
    output = root/"figures"/"neighbor_schur.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
