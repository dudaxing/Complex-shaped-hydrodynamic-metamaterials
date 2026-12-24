"""Offline signed extrapolation errors for preselected critical manufacturing challenges."""
import numpy as np
from .reserve_critical import LOCK
from .reserve_model import (ARMS, SLOTS, STARTS, MESHES, DATA, ORDER, read, write_table,
                            EPS, TOL, scale, equiv, calibration)

METRICS = ("L", "F")
MODES = ("pred", "reserved", "observed")
LABELS = STARTS+tuple(a+"_"+t for a in ARMS for t in SLOTS)


def matched(dest=DATA):
    def collect(name, expected):
        out = {}
        for q in read(dest/("reserve_"+name+".csv")):
            d, v, m = idx = q["device"], q["variant"], int(q["mesh"])
            if q["scenario"] != LOCK[d]:
                if expected is None:
                    raise ValueError("Unregistered challenge")
                continue
            if q.get("method") != expected or idx in out:
                raise ValueError("Unmatched support")
            out[idx] = dict(key=q["key"], **{k: float(q[k]) for k in ("E", "J", "L", "F")})
            x = out[idx]
            if abs(x["L"]-np.hypot(x["E"], x["J"])) > 1.e-10 or x["L"] <= 0:
                raise ArithmeticError("Observation drift")
        if set(out) != {(d, v, m) for d in ORDER for v in LABELS for m in MESHES}:
            raise ValueError("Incomplete critical observations")
        return out
    estimate, actual = collect("matched", "prediction"), collect("critical", None)
    for idx in estimate:
        if estimate[idx]["key"] != actual[idx]["key"]:
            raise ValueError("Cross-layout comparison")
    return estimate, actual


def terms(d, v, m, estimate, actual):
    """A signed increment and its error. Positive error means underestimated degradation."""
    speed = scale(LOCK[d])
    allowance = calibration(d)[0]
    x, ref = (d, v, m), (d, "inc", m)
    for i, k in enumerate(METRICS):
        def value(q):
            return equiv(d, q[k]) if k == "F" else q[k]
        pred, obs = (speed*(value(a[x])-value(a[ref])) for a in (estimate, actual))
        direct, shared = (speed*(value(actual[j])-value(estimate[j])) for j in (x, ref))
        if abs(obs-pred-direct+shared) > 1.e-10:
            raise ArithmeticError("Unpaired error")
        row = dict(device=d, variant=v, mesh=m, scenario=LOCK[d], key=actual[x]["key"], metric=k,
                   speed=speed, pred=pred, observed=obs, direct=direct, shared=shared,
                   residual=obs-pred, allowance=allowance[i], reserved=pred+allowance[i],
                   uncovered=max(0., obs-pred-allowance[i]), E_term="", J_term="")
        if k == "L":
            def part(j, name):
                a, b = actual[j], estimate[j]
                return speed*(a[name]-b[name])*(a[name]+b[name])/(a["L"]+b["L"])
            for name in ("E", "J"):
                row[name+"_term"] = part(x, name)-part(ref, name)
            if abs(row["residual"]-row["E_term"]-row["J_term"]) > 1.e-10:
                raise ArithmeticError("Signed loss split")
        for mode in MODES:
            row[mode+"_pass"] = int(row[mode] <= EPS+10*TOL)
        yield row


def cross_grid(rows):
    """Four inequalities per label, two meshes and two metrics. No full-device selection."""
    if len({q["key"] for q in rows}) != 1 or {(q["mesh"], q["metric"]) for q in rows} != {
            (m, k) for m in MESHES for k in METRICS}:
        raise ValueError("Mismatched layout or grid")
    result = {k: rows[0][k] for k in ("device", "variant", "scenario", "key")}
    for mode in MODES:
        top = max(rows, key=lambda q: q[mode])
        result[mode] = top[mode]
        result[mode+"_active"] = str(top["mesh"])+"_"+top["metric"]
        result[mode+"_pass"] = int(top[mode] <= EPS+10*TOL)
    for k in METRICS:
        low, high = sorted((x for x in rows if x["metric"] == k), key=lambda r: r["mesh"])
        result[k+"_mixed"] = high["residual"]-low["residual"]
        result[k+"_uncovered"] = max(low["uncovered"], high["uncovered"])
    return result


def tables(dest=DATA):
    estimate, actual = matched(dest)
    pairs, profiles = [], []
    unique = set()
    for d in ORDER:
        for v in LABELS[1:]:
            group = [q for m in MESHES for q in terms(d, v, m, estimate, actual)]
            row = cross_grid(group)
            first = int((d, row["key"]) not in unique)
            unique.add((d, row["key"]))
            pairs.extend(dict(q, first=first) for q in group)
            profiles.append(dict(row, first=first))
    return pairs, profiles


def draw(pairs, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    names = ["Complex concentrator", "Circular cloak", "Complex cloak",
             "Circular concentrator", "Circular rotator", "Complex rotator"]
    colors = ("#185f81", "#b14f26")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    for ax, d, name in zip(axes.flat, ORDER, names, strict=True):
        local = [r for r in pairs if r["device"] == d and r["first"]]
        for j, k in enumerate(METRICS):
            for i, m in enumerate(MESHES):
                data = [r for r in local if r["metric"] == k and r["mesh"] == m]
                xx = j+(i-.5)*.34
                yy = sorted(q["residual"] for q in data)
                ax.scatter(xx+np.linspace(-.081, .081, len(yy)), yy, s=23, marker=("o", "^")[i],
                           color=colors[i], alpha=.85, linewidths=0, zorder=3)
            delta = next(r["allowance"] for r in local if r["metric"] == k)
            ax.plot([j-.33, j+.33], [delta, delta], c="#8b3158", lw=1.6)
        ax.axhline(0., c="#8799a8", lw=.9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e8ed", lw=.6)
        ax.set_xlim(-.47, 1.47)
        ax.set_xticks([0, 1], ["Combined loss", "Function"])
        ax.text(0., 1.02, LOCK[d], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.5, color="#536a7e")
        ax.set_title(name, fontsize=12, weight="bold", loc="left", pad=21)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("MAC minus R6 (μm/s)")
    fig.subplots_adjust(left=.09, right=.98, top=.79, bottom=.17, wspace=.30, hspace=.52)
    fig.text(.065, .949, "Transfer of the historical one-sided allowance", fontsize=18, weight="bold")
    fig.text(.065, .905, "Each marker is a paired change relative to the incumbent. Values above the bar exceed the allowance.",
             fontsize=11, color="#536a7e")
    marks = [Line2D([], [], marker=k, color=c, label="M"+str(m), ls="")
             for m, c, k in zip(MESHES, colors, ("o", "^"), strict=True)]
    marks.append(Line2D([], [], color="#8b3158", label="Historical allowance", lw=1.6))
    fig.legend(handles=marks, ncol=3, loc="lower center", bbox_to_anchor=(.5, .067), frameon=False)
    fig.text(.5, .038, "Distinct non-reference layouts     •     Vertical scales differ     •     Positive = underestimated degradation",
             fontsize=10, color="#536a7e", ha="center")
    file.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(file, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    pairs, profiles = tables()
    write_table(DATA/"reserve_critical_transfer.csv", pairs)
    write_table(DATA/"reserve_critical_screen.csv", profiles)
    draw(pairs, DATA.parent/"figures"/"reserve_critical.png")
