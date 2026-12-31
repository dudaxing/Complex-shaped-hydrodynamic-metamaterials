"""Plots from verified whole-device results. No spatial smoothing or extrapolated field."""
import numpy as np
from .conc_study import DEST, GOALS, field, read_csv, masks, geometry


BLUE, RED, VIOLET, INK = "#006C80", "#C54A17", "#6051A1", "#152F43"
TITLES = {"circ_conc": "Circular", "comp_conc": "Complex"}


def prepare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": "#91A8B5",
                         "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.titlepad": 9, "axes.axisbelow": True})
    return plt


def comparison(points, rank, dest):
    plt = prepare()
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.3), width_ratios=[1.05, 1.3, 1])
    fig.subplots_adjust(left=.067, right=.982, bottom=.127, top=.815, hspace=.49, wspace=.29)
    fig.text(.042, .95, "Whole-device gain and the CAD–fab comparison", size=18, weight="bold")
    fig.text(.043, .912, "Same mesh and matched background for each pair. Positive ΔF means the CAD layout is less accurate.",
             size=11)
    for i, (d, title) in enumerate(TITLES.items()):
        panels = [r for r in points if r["device"] == d]
        xvals = sorted({int(r["mesh"]) for r in panels if r["scenario"] == "nominal" and int(r["level"]) == 1})
        seq = {(int(p["mesh"]), int(p["level"]), p["scenario"], p["variant"]): p for p in panels}
        a, b, c = axs[i]
        for ax in (a, b, c):
            ax.grid(axis="y", color="#D7E3E7", lw=.75)
            ax.axhline(0, color="#4E6173", lw=1)
        a.set_title(f"{'AD'[i]}   {title}  ·  nominal", loc="left")
        b.set_title(f"{'BE'[i]}   {title}  ·  nominal ranking", loc="left")
        c.set_title(f"{'CF'[i]}   {title}  ·  gap response", loc="left")
        for v, color, lname in (("cad", BLUE, "CAD"), ("fab", RED, "fab")):
            for z, style, model in ((1, "-", "3D"), (0, "--", "2.5D")):
                y = [1000*(float(seq[n, z, "nominal", v]["gain"])-GOALS[d]) for n in xvals]
                a.plot(xvals, y, ls=style, lw=1.65, color=color, marker="o" if z else "s",
                       mfc=color if z else "white", ms=4.7, label=f"{lname} {model}")
        a.set_xticks(xvals)
        a.set_ylabel("Signed gain error  × 10³")
        for z, model, color in [(1, "3D   Z1", VIOLET), (0, "2.5D", "#8297A4")]:
            f = {m: float(seq[m, z, "nominal", "cad"]["F"])-float(seq[m, z, "nominal", "fab"]["F"])
                 for m in xvals}
            if not z:
                f.update({int(p["mesh"]): float(p["delta_F"]) for p in rank if p["device"] == d
                          and int(p["gap_um"]) == 0 and int(p["mesh"]) > max(xvals)})
            mm = sorted(f)
            b.plot(mm, [1000*f[m] for m in mm], ls="-" if z else "--", marker="o" if z else "s",
                   color=color, ms=5, mfc=color if z else "white", label=model, lw=1.8)
        b.set_xticks([8, 16, 20, 30, 40, 50, 60])
        b.axvspan(max(xvals), 61, color="#EFF3F6", zorder=-1)
        b.text(.975, .06, "2.5D only", transform=b.transAxes, ha="right", fontsize=9)
        b.set_ylabel("ΔF  × 10³")
        if not i:
            b.legend(frameon=False, loc="lower left", bbox_to_anchor=(.08, 1.17),
                     borderaxespad=0., ncol=2, fontsize=9.5)
        m = max(n for n, z, s, v in seq if s == "raised160" and z == 1)
        positions = np.arange(4)
        for z, offset, color, name in [(1, -.184, VIOLET, "3D   Z1"), (0, .184, "#8297A4", "2.5D")]:
            drop = [float(seq[m, z, "nominal", v]["gain"])-float(seq[m, z, scenario, v]["gain"])
                    for scenario in ("short160", "raised160") for v in ("cad", "fab")]
            c.bar(positions+offset, 1000*np.array(drop), width=.345, color=color, label=name)
        if not i:
            c.legend(frameon=False, loc="lower left", bbox_to_anchor=(0., 1.17),
                     borderaxespad=0., ncol=2, fontsize=9.5)
        c.set_xticks(positions, ["CAD", "fab", "CAD", "fab"])
        c.set_xlabel(f"Fixed lid          Raised lid\nM{m}, 160 μm gap")
        c.set_ylabel("Loss of gain from nominal  × 10³")
        c.axvline(1.5, color="#B2C3CA", lw=1)
        for ax in (a, b):
            ax.set_xlabel("Grid points per pitch   M")
    axs[0, 0].legend(frameon=False, bbox_to_anchor=(0., 1.17), loc="lower left", ncol=4,
                     borderaxespad=0., fontsize=9.5, columnspacing=1.05, handlelength=1.6, handletextpad=.42)
    fig.text(.042, .023, "The 3D curves end at the finest solved mesh.  Z1 is the first vertical Galerkin space.",
             fontsize=10)
    fig.savefig(dest, dpi=190)
    plt.close(fig)


def contrast(bank, dest, m=16):
    """Maps of x-directed pitch-averaged response normalized by the matched core blank."""
    plt = prepare()
    from matplotlib.colors import TwoSlopeNorm
    fig, axs = plt.subplots(2, 4, figsize=(13.6, 7.7))
    fig.subplots_adjust(left=.059, right=.924, bottom=.114, top=.836, hspace=.24, wspace=.15)
    fig.text(.036, .945, "Where the gain changes when a 160 μm gap opens", size=18, weight="bold")
    fig.text(.037, .902, f"Locked CAD layouts  ·  M{m}  ·  x-directed loading  ·  each pixel is one 800 μm pitch",
             fontsize=11)
    fields = {}
    titles = ["Nominal 3D", "3D   short − nominal", "3D   raised − nominal", "Short   3D − 2.5D"]
    for i, (d, name) in enumerate(TITLES.items()):
        core = masks(geometry, d)[0]

        def response(z, depth, g):
            u = field(bank, d, "cad", m, z, depth, g)
            bg = field(bank, "uniform", "bg", m, z, depth, g)
            return (u @ np.linalg.inv(bg[core].mean(axis=0)))[..., 0, 0]

        base = response(1, 1600, 0)
        short = response(1, 1600, 160)
        raised = response(1, 1760, 160)
        fields[i] = (base, short-base, raised-base, short-response(0, 1600, 160))
        for j, ax in enumerate(axs[i]):
            ax.contour(np.arange(50)*.8-19.6, np.arange(50)*.8-19.6, core.T.astype(float), [.5],
                       colors="black", linewidths=.72)
            ax.set_xticks([-20, 0, 20])
            if not j:
                ax.set_ylabel(f"{name}   ·   y (mm)")
                ax.set_yticks([-20, 0, 20])
            else:
                ax.set_yticks([])
            if not i:
                ax.set_title(titles[j])
            else:
                ax.set_xlabel("x (mm)")
    vmax = max(np.max(np.abs(x)) for group in fields.values() for x in group[1:])
    vmax = np.ceil(vmax*100)/100
    for i, group in fields.items():
        for j, x in enumerate(group):
            kwargs = dict(cmap="RdBu_r", norm=TwoSlopeNorm(0., -vmax, vmax)) if j else dict(
                cmap="viridis", vmin=0., vmax=max(x[0].max() for x in fields.values()))
            obj = axs[i, j].imshow(x.T, extent=[-20, 20, -20, 20], origin="lower",
                                   interpolation="nearest", **kwargs)
            if not i and j in (0, 1):
                box = [.94, .565 if j == 0 else .142, .012, .24]
                cb = fig.colorbar(obj, cax=fig.add_axes(box))
                cb.ax.set_title("Change" if j else "Nominal", fontsize=9, loc="left")
    fig.text(.04, .023, "Local xx response relative to the matched core blank. Black lines mark the core. "
             "The scalar gain uses both loads and the full core tensor.", fontsize=9.7)
    fig.savefig(dest, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    comparison(read_csv("points"), read_csv("reversal_rank"), DEST/"comparison.png")
    with np.load(DEST/"fields.npz", allow_pickle=False) as bank:
        contrast(bank, DEST/"field_contrast.png")
