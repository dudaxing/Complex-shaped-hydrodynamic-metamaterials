"""Draw historical field attributions, active points and same-plane controls."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .active_mech import DATA, read, EPS, CLOAK, ROTOR, CHECKS, TRAIN, MESHES
from .active_mech_fields import A2

INK, MUTED, TEAL, RUST, PURPLE = "#182d40", "#52677c", "#007e75", "#b34c19", "#704fa0"


def selected(rows, **args):
    return [q for q in rows if all(str(v) == q[k] for k, v in args.items())]


def draw():
    effects = read(DATA / "active_mech_effects.csv")
    transfer = read(DATA / "active_mech_transfer.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#cfd9dd",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(13.1, 8.7))
    fig.subplots_adjust(top=0.83, bottom=0.105, left=0.085, right=0.98, wspace=0.28, hspace=0.48)
    fig.text(0.045, 0.95, "Why one allowance misses two different effects", fontsize=17, weight="bold")
    fig.text(
        0.045,
        0.91,
        "Paired changes in functional error     •     Incumbent and candidate at the same mesh and process",
        color=MUTED,
        fontsize=11,
    )
    for a in ax.flat:
        a.set_axisbelow(True)
        a.grid(axis="y", lw=0.6, color="#dce5e9")

    g = selected(effects, device=CLOAK, mesh=30, variant=A2)
    events = ("expand50", "plus2_random3", "plus2")
    w = [selected(g, scenario=s)[0] for s in events]
    vec = lambda key: np.array([float(q[key]) for q in w])
    x = np.arange(3)
    labels = ["Expand 0.5%", "Pattern +2 / #3", "Uniform +2"]
    a = ax[0, 0]
    a.set_title("a   Complex cloak A2 at M30", loc="left", pad=12)
    a.axhline(EPS, color=RUST, lw=1.0, ls="--", label="Allowance")
    a.vlines(x, vec("pred"), vec("pred") + vec("allowance"), lw=2.1, color=PURPLE)
    a.scatter(x, vec("pred") + vec("allowance"), s=95, marker="_", color=PURPLE, label="With reserve")
    a.scatter(x, vec("pred"), s=33, color=PURPLE, label="Nominal anchor")
    a.scatter(x + 0.14, vec("direct"), s=32, color=TEAL, marker="D", label="MAC")
    a.set(ylabel="Change (μm/s)", xticks=x, xticklabels=labels, ylim=(0, 0.16), xlim=(-0.45, 2.4))
    a.legend(
        ncol=2,
        fontsize=8.5,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.355),
        columnspacing=1.2,
    )
    a = ax[0, 1]
    a.set_title("b   Source of the signed forecast error", loc="left", pad=12)
    a.axhline(0, color=MUTED, lw=0.7)
    for i, (name, label, color) in enumerate(
        [
            ("common", "Reference field", TEAL),
            ("increment", "Layout increment", RUST),
            ("background", "Background", PURPLE),
        ]
    ):
        a.bar(x + (i - 1) * 0.22, vec(name), width=0.203, color=color, label=label)
    a.set(ylabel="Contribution (μm/s)", xticks=x, xticklabels=labels, ylim=(-0.055, 0.01))
    a.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.26),
        fontsize=8.5,
        columnspacing=1.2,
    )

    a = ax[1, 0]
    a.set_title("c   Circular rotator under the same wall changes", loc="left", pad=12)
    g = selected(effects, device=ROTOR)
    names = (CHECKS[0], CHECKS[1], "mix_minus_1640_0", TRAIN, CHECKS[2])
    x = np.arange(5)
    for m, col in zip(MESHES, (TEAL, RUST), strict=True):
        r = selected(g, mesh=m)
        z = np.array(
            [
                [float(selected(r, key=q["key"], scenario=s)[0]["residual"]) for s in names]
                for q in selected(r, scenario=TRAIN)
            ]
        )
        a.plot(x, z.T, lw=1.0, alpha=0.36, color=col)
        a.plot(x, z.mean(axis=0), "-o", color=col, label=f"M{m} mean", lw=2.0, ms=4.0)
    a.axhline(0, color=MUTED, lw=0.75)
    reserve = float(g[0]["allowance"])
    a.axhline(reserve, color=PURPLE, lw=1.2, ls="--", label="Historical reserve")
    a.set(
        ylabel="MAC minus forecast (μm/s)",
        xticks=x,
        xticklabels=["1560 / 0", "1600 / 0", "1640 / 0", "1640 / 80", "1720 / 80"],
        xlabel="Total depth / top gap (μm)",
        ylim=(-0.13, 0.12),
    )
    a.legend(frameon=False, ncol=3, loc="upper center", columnspacing=1.0, fontsize=8.5)

    a = ax[1, 1]
    a.set_title("d   Transfer from the 1640 / 80 training plane", loc="left", pad=12)
    modes = ("pred", "controls", "normalized", "field")
    x = np.arange(len(modes))
    for k, (label, col) in enumerate((("Other wall changes", RUST), ("Same wall changes", TEAL))):
        r = selected(transfer, same_plan=k)
        y = [np.mean([float(q[v + "_ae"]) for q in r]) for v in modes]
        a.bar(x + 0.18 * (1 - 2 * k), y, width=0.33, color=col, label=label)
    a.set(
        yscale="log",
        ylabel="Mean absolute error (μm/s)",
        xticks=x,
        xticklabels=["Nominal\nanchor", "MAC\ncontrols", "Scaled\nresidual", "Field\ntransfer"],
        ylim=(0.0007, 0.28),
    )
    a.legend(frameon=False, ncol=2, loc="upper center", columnspacing=1.0, fontsize=8.5)
    fig.text(
        0.5,
        0.016,
        "Thin lines are individual layouts. Tests of transfer use 48 matched and 32 deliberately mismatched cases.",
        color=MUTED,
        ha="center",
        fontsize=9.0,
    )
    fig.savefig(DATA.parent / "figures" / "active_mech.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
