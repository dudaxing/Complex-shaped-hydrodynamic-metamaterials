"""Spatial intervention and paired risk audit of the circular cloak."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from .bridge_cloak import DATA, BITS, STATES, MESHES, read
from .bridge_cloak_segment import NOM, SPEED, pencil, values

TEAL, ORANGE, ROSE, BLUE, INK = "#00796A", "#CD780A", "#BF4361", "#305AA8", "#22334C"


def layout(ax):
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 15., ec="#A4B1C4", fc="#EFF3F8"))
    ax.add_patch(Circle((0, 0), 7., ec="#A4B1C4", fc="white"))
    loc = lambda n: (np.asarray(divmod(n, 50)) - 24.5)*.8
    ax.plot(*zip(loc(563), loc(1936)), "--", color=TEAL, lw=1.1, zorder=1)
    for key, color in zip(BITS, (TEAL, TEAL, ORANGE, BLUE), strict=True):
        for n in BITS[key]:
            ax.add_patch(Rectangle(loc(n)-.4, .8, .8, fc=color, ec="white", lw=.45, zorder=3))
    for n, name, xy, color in ((563, "563", (-14, -14), TEAL), (1936, "1936", (14, 13.5), TEAL),
                               (1783, "A  1783 / 1784", (13, 2), ORANGE),
                               (632, "B  632 / 682", (-12, 11.5), BLUE)):
        ax.annotate(name, loc(n), xytext=xy, ha="center", color=color, fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .9})
    ax.set(xlim=(-19, 19), ylim=(-16, 16), xticks=range(-15, 16, 5), yticks=range(-15, 16, 5),
           xlabel="x  (mm)", ylabel="y  (mm)")
    ax.set_title("a    Two opposite cells (P) and local edits", loc="left")


def split(ax):
    f = {r["method"]: r for r in read(DATA/"bridge_cloak_metrics.csv")
         if r["mesh"] == "40" and r["scenario"] == "plus2_shell"}
    keys = ("M3", "fix7", "lift11", "R15", "fix15")
    for i, (col, name, color) in enumerate((("mean", "Outer mean", BLUE), ("split", "Outer split", ORANGE),
                                             ("J2", "Core", TEAL), ("L2", "Sum", INK))):
        y = [1.e6*(float(f[x][col])-float(f["R0"][col])) for x in keys]
        ax.bar(np.arange(5)+.195*(i-1.5), y, .18, color=color, label=name)
    ax.axhline(0., color=INK, lw=.7)
    ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=8)
    ax.set_xticks(np.arange(5), ["P\nMAC", "PA\nfix", "PB\nlift", "PAB\nsingle", "PAB\nfix"])
    ax.set(ylabel=r"$10^6\,(L^2-L_H^2)$", ylim=(-2.36, 1.25))
    ax.set_title("b    M40, shell bias of +2 µm", loc="left")


def trajectory(ax, archive):
    for key, name, color, xy in (("M12", "AB", INK, (4, -4)), ("fix7", "PA", ORANGE, (4, 3)),
                                 ("fix15", "PAB", ROSE, (3, -10)), ("lift11", "PB", BLUE, (-15, -12)),
                                 ("R15", "PAB, single", TEAL, (6, 1))):
        p = pencil(archive, key)
        obs = np.stack([values(p, t)[:, 0] for t in np.linspace(0., 1., 121)])
        y = obs.max(axis=1)
        x = obs[:, NOM].max(axis=1)
        x, y = 1.e6*(x-x[0]), 1.e6*(y-y[0])
        ax.plot(x, y, color=color, lw=1.7, ls="--" if key == "R15" else "-")
        ax.scatter(x[-1], y[-1], color=color, s=25)
        ax.annotate(name, (x[-1], y[-1]), xytext=xy, textcoords="offset points", color=color, fontsize=9)
    ax.axvline(0., lw=.7, color=INK)
    ax.axhline(0., lw=.7, color=INK)
    ax.scatter(0., 0., s=20, color=INK)
    ax.annotate("P", (0., 0.), xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.set(xlim=(-39, 56), ylim=(-137, 18), xlabel=r"$10^6\,(N-N_P)$", ylabel=r"$10^6\,(W-W_P)$")
    ax.set_title("c    Interpolated responses, two meshes", loc="left")


def paired(fig, ax, archive):
    p = pencil(archive, "lift11")
    d = SPEED[:, None]*(values(p, 1.)-values(p, 0.))
    d = d.reshape(len(MESHES), len(STATES), 2).transpose(0, 2, 1).reshape(4, -1)
    limit = np.ceil(np.max(abs(d))*100)/100
    image = ax.imshow(d, vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto")
    labels = ("Ref", "−5", "+5", "−56g", "−56", "20", "40", "80", "160", "−64",
              "+20", "+40", "+80", "+160", "+64", "+56g", "Shell")
    ax.set_xticks(np.arange(len(STATES)), labels, rotation=65, ha="right", fontsize=8)
    ax.set_yticks(np.arange(4), ["M30   L", "M30   E", "M40   L", "M40   E"])
    ax.axhline(1.5, color="white", lw=1.2)
    for i in (2.5, 4.5, 8.5, 9.5, 13.5, 15.5):
        ax.axvline(i, color="white", lw=.6)
    fig.colorbar(image, ax=ax, orientation="horizontal", pad=.23, aspect=30, shrink=.9,
                 label="Equivalent difference PB − P  (µm/s)")
    ax.set_title("d    Predicted PB by process and mesh", loc="left")


def plot():
    plt.rcParams.update({"font.size": 9.5, "axes.titleweight": "bold", "axes.titlepad": 10,
                         "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A4B1C4", "axes.labelcolor": INK, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), layout="constrained")
    a, b, c, d = axes.ravel()
    layout(a)
    split(b)
    with np.load(DATA/"bridge_cloak_gram.npz") as data:
        trajectory(c, data)
        paired(fig, d, data)
    folder = DATA.parent/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/"bridge_cloak.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
