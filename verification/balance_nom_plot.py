"""Nominal error components and regional interventions relative to joint."""
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
from reproduction import geometry
from .balance_nom_fields import DEVICES, DATA, NAMES, layouts, tiers
from .plot_joint import canvas, save, INK, SLATE, BLUE, GREEN, GOLD, GREY, read


def main():
    table = read(DATA/"balance_nom_metrics.csv")
    ref = {(r["device"], r["mesh"], r["arm"]): r for r in table
           if r["model"] == "MAC" and r["scenario"] == "nominal"}
    attrib = read(DATA/"balance_nom_effects.csv")
    fig = canvas("Why the guarded designs lose nominal performance",
                 "Guarded minus previous primary. Positive changes in squared loss indicate deterioration.",
                 (13.4, 7.4))
    for i, d in enumerate(DEVICES):
        h = .53-.36*i
        title = ("Complex rotator", "Circular cloak")[i]
        left = fig.add_axes((.036, h-.017, .25, .293))
        left.set_title(title, loc="center", color=INK, weight="bold", fontsize=11, pad=5)
        a = layouts(d)
        u, v = a[0], a[7]
        changed = (u[0] != v[0]) | (u[1] != v[1]).any(axis=-1)
        x, y = geometry.unit_centroids_mm()
        zones = tiers(d)
        shell = sum(zones) > 0
        left.scatter(x[shell], y[shell], s=9, c="#DFE7EC", linewidths=0, marker="s")
        for zone, c in zip(zones, (GREEN, GOLD, BLUE), strict=True):
            s = zone & changed
            left.scatter(x[s], y[s], s=22, c=c, marker="s", linewidths=0)
        left.set_aspect("equal")
        left.axis("off")

        for j in range(2):
            ax = fig.add_axes((.355+.36*j, h, .245, .245))
            if i == 0:
                ax.set_title(("Direct endpoint changes", "Regional changes in R6")[j], color=INK,
                             loc="left", weight="bold", fontsize=11, pad=20)
            labels = (["Outer mean", "Outer split", "Scale", "Angle", "Distortion", "Net"],
                      ["Inner", "Middle", "Outer", "Net"])[j]
            for mesh, shift, color in (("30", -.17, GREEN), ("40", .17, GOLD)):
                if j == 0:
                    fields = ("mean", "split", "scale", "phase", "skew", "L2")
                    old, new = (ref[d, mesh, t] for t in ("joint", "update"))
                    results = [float(new[k])-float(old[k]) for k in fields]
                else:
                    rows = {r["region"]: r for r in attrib if r["device"] == d and r["mesh"] == mesh
                            and r["scenario"] == "nominal" and r["metric"] == "L2" and r["anchor"] == "joint"}
                    results = [float(rows[k]["mean"]) for k in NAMES]+[float(rows["inner"]["total"])]
                ax.barh(np.arange(len(results))+shift, np.array(results)*1.e6, height=.29, color=color)
            ax.set_yticks(np.arange(len(labels)), labels)
            ax.invert_yaxis()
            ax.set_xlim((-2.8, 7.2) if i == 0 else (-4.5, 21.5))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DFE7EC", lw=.7)
            ax.axvline(0., color=GREY, lw=.9)
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", labelsize=9, colors=SLATE, length=0)
            if i:
                ax.set_xlabel(r"$10^6\,\Delta L^2$", fontsize=10, color=INK)
    for x, marks in ((.042, (("Inner", GREEN), ("Middle", GOLD), ("Outer", BLUE))),
                     (.32, (("M30", GREEN), ("M40", GOLD)))):
        fig.legend(handles=[Line2D([], [], marker="s", color=c, ls="none", markersize=7, label=k)
                            for k, c in marks], ncol=len(marks), bbox_to_anchor=(x, .095),
                   loc="upper left", frameon=False, handletextpad=.4, columnspacing=1.1, fontsize=9)
    fig.text(.55, .056, "Regional effects average all six orders, calibrated at the previous primary.",
             color=SLATE, fontsize=9)
    save(fig, Path(__file__).parent/"figures"/"balance_nom.png")


if __name__ == "__main__":
    main()
