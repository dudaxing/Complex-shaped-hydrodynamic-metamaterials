"""Decode and visualize a frozen finite-change study independently of the solver."""
import numpy as np
from .bridge_model import grade, observed, write_table
from .reserve_block_study import ARMS, DATA, GOAL, GROUP, METHODS, STARTS, D, history


def compare(z, truth):
    y, e, _ = observed(D, z, GOAL)
    y0, e0, _ = observed(D, truth, GOAL)
    a = grade(D, "bridge", z, GOAL)
    b = grade(D, "bridge", truth, GOAL)
    return dict(max_z=np.max(abs(z-truth)), mae_L=np.mean(abs(y-y0)), max_L=np.max(abs(y-y0)),
                mae_E=np.mean(abs(e-e0)), max_E=np.max(abs(e-e0)), gate=a["gate"], true_gate=b["gate"],
                pass_est=a["feasible"], passed=b["feasible"], DL=a["DL"], DF=a["DF"],
                DL_error=abs(a["DL"]-b["DL"]), DF_error=abs(a["DF"]-b["DF"]))


def decode(data, truth):
    table, check = [], []
    for v in STARTS:
        edits = data["edits_"+v]
        for k, g in enumerate(GROUP):
            for i, method in enumerate(METHODS):
                z = data[v][k, i]
                cells = edits[list(g), 0]
                dist = 0. if len(g) != 2 else .8*np.linalg.norm(np.diff(
                    np.array([divmod(c, 50) for c in cells]), axis=0))
                table.append(dict(start=v, group=k, count=len(g), method=method, distance_mm=dist,
                                  cells=" ".join(map(str, cells)), **compare(z, data[v][k, 0])))
        for a in ARMS:
            pair = history(v)[a]
            hist = truth[f"{a}_{v}"]
            for seq, op in zip(((pair[0],), (pair[1],), pair), ("a", "b", "ab"), strict=True):
                q = hist[("a", "b", "ab").index(op)+1]
                k = GROUP.index(seq)
                pred = dict(zip(METHODS, data[v][k], strict=True))
                if op == "ab":
                    pred["tangent"] = hist[-1]
                for method, z in pred.items():
                    check.append(dict(start=v, arm=a, group=k, count=len(seq), method=method, part=op,
                                      **compare(z, q)))
    return table, check


def plot(rows, check):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink = "#132b45"
    colors = ["#db7838", "#367aa5", "#008377", "#9f568a"]
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold", "axes.titlepad": 10,
                         "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9CADBD", "axes.labelcolor": ink, "text.color": ink})
    fig, (l, m, h) = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax in (l, m, h):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9e2eb", lw=.55)
    l.set_title("a    First paired move", loc="left")
    for k, name in enumerate(("tangent", "one", "two", "three")):
        z = np.array([q["mae_L"] for q in check if q["part"] == "ab" and q["method"] == name])*1.e6
        l.scatter(k+np.linspace(-.16, .16, len(z)), z, color=colors[k], s=29, alpha=.85)
        l.plot([k-.24, k+.24], [np.median(z)]*2, color=ink, lw=1.5)
    l.set_xticks(range(4), ["Tangent", "1", "2", "3"])
    l.set(xlabel="Krylov layers", ylabel="Mean absolute loss error (ppm)", yscale="log", xlim=(-.55, 3.55))
    m.set_title("b    Six-cell menu", loc="left")
    for method, label, color in zip(("one", "two", "three"), ("1 layer", "2 layers", "3 layers"),
                                    colors[1:], strict=True):
        score = [np.mean([q["mae_L"] for q in rows if q["method"] == method and q["count"] == k])*1.e6
                 for k in range(1, 7)]
        m.plot(range(1, 7), score, "o-", ms=4, color=color, label=label)
    m.set_xticks(range(1, 7))
    m.set(xlabel="Number of substituted cells", ylabel="Mean absolute loss error (ppm)", yscale="log")
    m.legend(frameon=False, fontsize=8)
    h.set_title("c    Omitting interaction", loc="left")
    for method, name, color in (("separate", "Sum of single fields", colors[0]),
                                ("three", "Joint, 3 layers", colors[3])):
        q = [r for r in rows if r["method"] == method and r["count"] == 2]
        h.scatter([x["distance_mm"] for x in q], [x["mae_L"]*1.e6 for x in q], s=24, alpha=.8,
                  label=name, color=color)
    h.set(xlabel="Pair separation (mm)", ylabel="Mean absolute loss error (ppm)", yscale="log")
    h.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Finite substitutions in the circular cloak", size=15, weight="bold")
    fig.savefig(DATA.parent/"figures"/"reserve_block.png", dpi=180)
    plt.close(fig)


def render():
    with np.load(DATA/"reserve_block.npz") as data, np.load(DATA/"bridge_local_gram.npz") as truth:
        results, history_rows = decode(data, truth)
    write_table(DATA/"reserve_block_metrics.csv", results)
    write_table(DATA/"reserve_block_history.csv", history_rows)
    plot(results, history_rows)
