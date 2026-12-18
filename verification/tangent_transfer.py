"""Mixed layout/mesh differences on the locked limit panel. No flow solves.

Run python -B -m verification.tangent_transfer from the repository root.
Only M20, M25 and M30 are read. A device fold excludes both of its arms.
"""
import argparse
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm


DATA = Path(__file__).resolve().parent/"data"
MESH = (20, 25, 30)
ZONES = ("shell", "inner", "outer", "rest")
METRICS = ("E", "J", "L")
FEATURES = ("darcy", "port20", "drift_shell", "drift_inner", "drift_outer", "drift_rest",
            "mix", "mix_shell", "mix_inner", "mix_outer", "mix_rest")
MODELS = {
    "darcy": ("darcy", "drift_shell"),
    "bands": ("darcy", "drift_inner", "drift_outer", "drift_rest"),
    "port20": ("port20", "drift_shell"),
    "scaled": ("mix",),
    "scaled_shell": ("mix", "mix_shell"),
    "scaled_bands": ("mix", "mix_inner", "mix_outer", "mix_rest"),
}


def mixed(field):
    """Rows are meshes and columns are ordered layouts with a common anchor."""
    rel = field[:, 1:]-field[:, :1]
    return rel[1:]-rel[:1]


def blocks(y):
    return y[..., :-2, :], y[..., -2:, :]


def scores(field, goal):
    w, c = blocks(field)
    e, j = (np.linalg.svd(x, compute_uv=False)[..., 0] for x in (w, c-goal))
    return np.stack((e, j, np.hypot(e, j)), axis=-1)


def product(a, b):
    return np.sum(a*b, axis=(-2, -1))


def neighbors(mask):
    """Non-periodic face adjacency."""
    x = np.zeros_like(mask)
    x[1:] |= mask[:-1]
    x[:-1] |= mask[1:]
    x[:, 1:] |= mask[:, :-1]
    x[:, :-1] |= mask[:, 1:]
    return x


def geometry(name, keys, db):
    x, y = unit_centroids_mm()
    core, shell, out = device_region_masks(x, y, name.rsplit("_", 1)[0])
    np.testing.assert_array_equal(db[name+"_shell"], shell)
    inner, outer = shell & neighbors(core), shell & neighbors(out)
    if np.any(inner & outer):
        raise ValueError("overlapping contact bands")
    obs = out & (abs(x) < 1.84) & (abs(y) < 1.84)
    bands = [shell, inner, outer, shell & ~(inner | outer)]
    ids, indices = db["ids"], db[name]
    loc = np.searchsorted(ids, indices)
    np.testing.assert_array_equal(ids[loc], indices)
    sid, param = db["shape_id"][loc], db["params"][loc]
    changed = (sid[1:] != sid[0]) | np.any(param[1:] != param[0], axis=-1)
    fractions = {k: changed[:, b[shell]].mean(1) for k, b in zip(ZONES, bands, strict=True)}
    contact = []
    for i, key in enumerate(keys):
        s = np.zeros((50, 50), dtype="<i4")
        p = np.zeros((50, 50, 9), dtype="<f8")
        p[..., :2] = .56
        s[shell], p[shell] = sid[i], param[i]
        if hashlib.sha256(s.tobytes()+p.tobytes()).hexdigest() != key:
            raise ValueError("layout digest mismatch")
        if i:
            mask = np.zeros_like(shell)
            mask[shell] = changed[i-1]
            contact.append(neighbors(mask)[obs])
    first = neighbors(shell)[obs]
    return dict(fractions=fractions, counts={k: int(b.sum()) for k, b in zip(ZONES, bands)},
                first=first, contact=np.asarray(contact))


def archive(data=DATA):
    report = json.loads((data/"limit_results.json").read_text(encoding="utf8"))
    if tuple(report["mesh"]) != MESH:
        raise ValueError("wrong grids")
    seen, arms = set(), {}
    with (np.load(data/"limit_layouts.npz") as db, np.load(data/"limit_ports.npz") as ports,
          np.load(data/"limit_mac.npz") as mac):
        for name, rec in report["cases"].items():
            keys = rec["keys"]
            if len(set(keys)) != len(keys) or seen.intersection(keys):
                raise ValueError("non-unique geometry")
            seen.update(keys)
            geom = geometry(name, keys, db)
            goal = np.asarray(rec["goal"])
            z, h = (np.stack([a[f"{name}_{m}"] for m in MESH]) for a in (ports, mac))
            expected = (3, len(keys), 2*len(geom["first"])+2, 2)
            if z.shape != expected or h.shape != expected or not np.isfinite(z+h).all():
                raise ValueError("invalid response archive")
            costs = scores(h, goal)
            for g, m in enumerate(MESH):
                labels = rec["metrics"][str(m)]
                if [r["key"] for r in labels] != keys:
                    raise ValueError("wrong MAC ordering")
                np.testing.assert_allclose(costs[g], [[r[k] for k in METRICS] for r in labels],
                                           rtol=1.e-10, atol=2.e-11)
            menus = {}
            darcy = np.full_like(h[0], np.nan)
            for stage, obj in rec["stages"].items():
                idx = obj["index"]
                fields = db[f"{stage}_{name}_D"]
                stored = darcy[idx]
                keep = np.isfinite(stored[:, 0, 0])
                np.testing.assert_allclose(fields[keep], stored[keep], atol=1.e-13, rtol=0.)
                if idx[0] != 0 or [r["key"] for r in obj["search"]["rows"]] != [keys[i] for i in idx]:
                    raise ValueError("inconsistent menu")
                darcy[idx] = fields
                menus[stage] = idx
            if not np.isfinite(darcy).all():
                raise ValueError("menu union incomplete")
            clips = {(r["mesh"], r["key"]): r["altered_cells"] for r in rec["ports"] if r["order"] == 6}
            arms[name] = dict(device=name.rsplit("_", 1)[0], keys=keys, h=h, z=z, goal=goal, d=darcy,
                              ids=db[name],
                              clips=np.array([[clips[m, k] for k in keys] for m in MESH]),
                              menus=menus, **geom)
    return arms


def predictors(arm):
    """Only geometry, Darcy and R6 inputs. These values do not access MAC fields."""
    z, d = arm["z"], arm["d"]
    y = mixed(z)
    drift = z[1:, :1]-z[0, 0]
    f = dict(darcy=np.broadcast_to(d[1:]-d[0], y.shape),
             port20=np.broadcast_to(z[0, 1:]-z[0, 0], y.shape), mix=y)
    for zone, v in arm["fractions"].items():
        f["drift_"+zone] = v[None, :, None, None]*drift
        f["mix_"+zone] = v[None, :, None, None]*y
    return f


def moments(arm):
    """Normal equations per response block, grid and feature. Sum layouts within arm."""
    f = predictors(arm)
    x = [mixed(arm["h"]), *(f[k] for k in FEATURES)]
    result = []
    for block in zip(*(blocks(y) for y in x), strict=True):
        a = np.stack([b.reshape(len(b), -1) for b in block], axis=1)
        result.append(a @ a.swapaxes(-2, -1))
    return np.stack(result)


def training(arms):
    sums = {n: moments(a) for n, a in arms.items()}
    out = {}
    for dev in sorted({a["device"] for a in arms.values()}):
        train = [k for k, a in arms.items() if a["device"] != dev]
        q = sum(sums[k] for k in train)
        fit = {}
        for m, names in MODELS.items():
            idx = [FEATURES.index(k)+1 for k in names]
            # Two blocks x two meshes x p predictors, no intercept.
            fit[m] = np.linalg.solve(q[..., idx, :][..., idx], q[..., idx, 0, None])[..., 0].tolist()
        out[dev] = dict(arms=train, layouts=sum(len(arms[k]["keys"])-1 for k in train), fit=fit)
    return out


def estimate(f, model, coeff):
    y = np.zeros_like(f["mix"])
    for j, key in enumerate(MODELS[model]):
        for b, (u, x) in enumerate(zip(blocks(y), blocks(f[key]), strict=True)):
            u += np.asarray(coeff)[b, :, j, None, None, None]*x
    return y


def projection(x, y):
    """Per-layout best scalar multiple in each response block. Uses the truth."""
    result = []
    for a, b in zip(blocks(x), blocks(y), strict=True):
        v = product(b, b)
        t = np.divide(product(a, b), v, out=np.zeros_like(v), where=v > 0)
        result.append(t[..., None, None]*b)
    return np.concatenate(result, axis=-2)


def pilot_weights(ids, d, mode="joint"):
    """Every pair of distinct non-anchor pilots excluding each target.

    Return non-anchor indices (offset by one from the stored union), weights
    and the relative length of the unrepresented layout direction.
    """
    if mode not in ("joint", "identity", "darcy"):
        raise ValueError(mode)
    a = (d[1:]-d[0]).reshape(len(d)-1, -1)
    v = a @ a.T
    k = (ids[:, None] == ids[None, :]).mean(axis=-1)
    h = k[1:, 1:]-k[1:, :1]-k[:1, 1:]+k[0, 0]
    candidates = np.arange(len(a))
    pairs = np.array([list(combinations(candidates[candidates != i], 2)) for i in candidates])
    i = candidates[:, None]
    left, right = pairs[..., 0], pairs[..., 1]
    scale = np.maximum(1.e-16, (v[left, left]+v[right, right])/2.)

    def entry(p, q):
        return (mode != "darcy")*h[p, q] + (mode != "identity")*v[p, q]/scale

    a11, a12, a22 = entry(left, left), entry(left, right), entry(right, right)
    mat = np.stack([a11, a12, a12, a22], axis=-1).reshape(*scale.shape, 2, 2)
    rhs = np.stack([entry(left, i), entry(right, i)], axis=-1)
    w = (np.linalg.pinv(mat, hermitian=True, rcond=1.e-12) @ rhs[..., None])[..., 0]
    denom = entry(i, i)
    if np.min(denom) <= 0:
        raise ValueError("a layout direction vanishes")
    residual = 1.-(rhs*w).sum(axis=-1)/denom
    if residual.min() < -1.e-8:
        raise ArithmeticError("negative squared projection residual")
    return pairs, w, np.sqrt(np.maximum(0., residual))


def pilot_errors(arm):
    """Quadratic forms avoid storing a full field per pilot draw."""
    x, y = (mixed(arm[k]) for k in ("h", "z"))
    a, b = (f.reshape(*f.shape[:2], -1) for f in (x, y))
    xy, yy = a @ b.swapaxes(-1, -2), b @ b.swapaxes(-1, -2)
    xx = product(x, x)
    data = {}
    for mode in ("identity", "darcy", "joint"):
        pairs, w, residual = pilot_weights(arm["ids"], arm["d"], mode)
        p, q = pairs[..., 0], pairs[..., 1]
        i = np.arange(len(p))
        u, v = w[..., 0], w[..., 1]
        err = (xx[..., None]+u*u*yy[:, p, p]+v*v*yy[:, q, q]+2*u*v*yy[:, p, q]
               -2*(u*xy[:, i[:, None], p]+v*xy[:, i[:, None], q]))
        best = residual.argmin(axis=-1)
        data[mode+"_mean2"] = err.mean(-1)
        data[mode+"_nearest2"] = err[:, i, best]
        data[mode+"_radius"] = residual[i, best]
        data[mode+"_p"] = 1+p[i, best]
        data[mode+"_q"] = 1+q[i, best]
    data["draws"] = p.shape[1]
    return data


def corrections(h, z, scaled):
    """Return (anchor, trial) per method, broadcasting over trial layouts."""
    h0, z0 = h[0, 0], z[0, 0]
    an = h0+z[1:, :1]-z0
    dz = z[1:, :1]-z0
    base = h[0, 1:]+dz
    exact = h[1:, :1]+h[0, 1:]-h0
    return dict(raw=(z[1:, :1], z[1:, 1:]),
                shared=(an, h0+z[0, 1:]-z0+dz),
                one=(an, h0+z[1:, 1:]-z0),
                pair_shared=(an, base),
                pair=(an, base+mixed(z)),
                pair_scaled=(an, base+scaled),
                fine_zero=(h[1:, :1], exact),
                fine_one=(h[1:, :1], h[1:, :1]+z[1:, 1:]-z[1:, :1]),
                fine_pair=(h[1:, :1], exact+mixed(z)),
                fine_scaled=(h[1:, :1], exact+scaled))


def panel(name, arm, fit):
    h, z, goal = arm["h"], arm["z"], arm["goal"]
    f, x, y = predictors(arm), mixed(h), mixed(z)
    values = dict(r6=y, oracle=projection(x, y))
    values.update({k: estimate(f, k, fit[k]) for k in MODELS})
    cost = scores(h, goal)
    gap = cost[1:, 1:]-cost[1:, :1]
    regret = (cost[..., 2]-cost[..., 2].min(axis=1, keepdims=True)).max(axis=0)
    data = {}

    def put(key, val):
        data[key] = np.broadcast_to(val, x.shape[:2])

    def error(key, a):
        sw, sc, mag = scores(a, 0.).transpose(2, 0, 1)
        for k, v in zip(("W", "C", "field"), (sw, sc, mag)):
            put(key+"_"+k, v)
        for k, b in zip(("W2", "C2"), blocks(a), strict=True):
            put(key+"_"+k, product(b, b))

    for k, v in arm["fractions"].items():
        put(k, v)
    for k, v in pilot_errors(arm).items():
        put("pilot_"+k, v)
    put("regret", regret[1:])
    put("anchor_clip20", arm["clips"][0, 0])
    put("clip20", arm["clips"][0, 1:])
    put("clip_fine", arm["clips"][1:, 1:])
    put("first_fraction", arm["first"].mean())
    put("contact_fraction", arm["contact"].mean(axis=1))
    error("true", x)
    error("pred", y)
    for tag, a in (("true", x), ("r6", y-x)):
        w = blocks(a)[0].reshape(*a.shape[:2], -1, 4)
        en = np.sum(w*w, axis=-1)
        put(tag+"_first_W2", (en*arm["first"]).sum(axis=-1))
        put(tag+"_contact_W2", (en*arm["contact"]).sum(axis=-1))
    for k, pred in values.items():
        error(k, pred-x)
    for idx, (a, b) in enumerate(zip(blocks(x), blocks(y), strict=True)):
        put(("cross_W", "cross_C")[idx], product(a, b))
    t = mixed(cost)
    delta = mixed(scores(z, goal))-t
    for j, k in enumerate(METRICS):
        put("mix_"+k, t[..., j])
        put("raw_mix_error_"+k, delta[..., j])
        put("gap_"+k, gap[..., j])
    for key, (ref, pred) in corrections(h, z, values["scaled"]).items():
        diff = pred-h[1:, 1:]
        err = scores(pred, goal)-cost[1:, 1:]
        gap_err = err-(scores(ref, goal)-cost[1:, :1])
        put(key+"_abs", scores(diff, 0.)[..., 2])
        put(key+"_rel", scores(diff-(ref-h[1:, :1]), 0.)[..., 2])
        for j, k in enumerate(METRICS):
            put(key+"_"+k, err[..., j])
            put(key+"_gap_"+k, gap_err[..., j])
    np.testing.assert_allclose(data["pair_rel"], data["r6_field"], rtol=0., atol=2.e-14)
    np.testing.assert_allclose(data["pair_shared_rel"], data["true_field"], rtol=0., atol=2.e-14)
    for g, i in np.ndindex(x.shape[:2]):
        membership = "+".join(s for s, idx in arm["menus"].items() if i+1 in idx)
        yield dict(arm=name, device=arm["device"], mesh=MESH[g+1], i=i+1, member=membership,
                   key=arm["keys"][i+1], **{k: float(v[g, i]) for k, v in data.items()})


def rank(x):
    """Midranks including ties, zero based."""
    _, ix, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum()-.5*(n+1))[ix]


def association(records):
    """Descriptive Spearman correlations and correlations of arm-centered midranks."""
    groups = np.array([a["arm"] for a in records])
    names = (*ZONES, "true_field", "true_W", "true_C", "r6_field", "r6_W", "r6_C",
             "mix_E", "mix_J", "mix_L", "fine_pair_E", "fine_pair_J", "fine_pair_L")
    x = np.abs([[r[k] for k in names] for r in records])
    out = {}
    for tag in ("pooled", "within"):
        y = np.empty_like(x)
        for g in (np.unique(groups) if tag == "within" else [None]):
            mask = groups == g if g is not None else np.ones(len(groups), dtype=bool)
            y[mask] = np.apply_along_axis(rank, 0, x[mask])-.5*(mask.sum()-1)
        corr = np.corrcoef(y, rowvar=False)
        out[tag] = {k: dict(zip(names[4:], corr[j, 4:].tolist())) for j, k in enumerate(ZONES)}
    return out


def summary(records, detailed=False):
    a = {k: np.array([r[k] for r in records]) for k in records[0]}
    mean = lambda v: float(np.mean(v))
    mae = lambda v: mean(abs(v))
    mixed_results = {}
    for b in ("W", "C", "both"):
        use = ("W", "C") if b == "both" else (b,)

        def energy(k):
            return float(sum(a[k+"_"+t+"2"].sum() for t in use))

        xx, yy = energy("true"), energy("pred")
        xy = float(sum(a["cross_"+t].sum() for t in use))
        mixed_results[b] = dict(true2=xx, pred2=yy, cross=xy, slope=xy/yy,
                                cosine=xy/np.sqrt(xx*yy),
                                explained={k: 1.-energy(k)/xx for k in ("r6", *MODELS, "oracle")})
    contact = {}
    for k in ("first", "contact"):
        contact[k] = dict(mean_fraction=mean(a[k+"_fraction"]), **{
            t+"_W2_share": float(a[t+"_"+k+"_W2"].sum()/a[t+"_W2"].sum()) for t in ("true", "r6")})
    methods = {}
    for name in ("raw", "shared", "one", "pair_shared", "pair", "pair_scaled", "fine_zero",
                 "fine_one", "fine_pair", "fine_scaled"):
        err = a[name+"_gap_L"]
        gap = a["gap_L"]
        evaluable = abs(gap) > 1.e-12
        item = dict(field=mean(a[name+"_abs"]), relative=mean(a[name+"_rel"]),
                    loss_mae=mae(a[name+"_L"]), gap_mae=mae(err),
                    comparisons=int(evaluable.sum()),
                    sign_hits=int((evaluable & (gap*(gap+err) > 0.)).sum()))
        if detailed:
            for k in METRICS:
                u, v = a[name+"_"+k], a[name+"_gap_"+k]
                item[k] = dict(mae=mae(u), bias=mean(u), gap_mae=mae(v), gap_bias=mean(v))
        methods[name] = item
    details = {k: dict(mae=mae(a["mix_"+k]), raw_error=mae(a["raw_mix_error_"+k]),
                       exact_base_error=mae(a["fine_pair_"+k])) for k in METRICS}
    result = dict(n=len(records), mixed=mixed_results, corrections=methods,
                  field={t: mean(a[t+"_field"]) for t in ("true", "pred", "r6", *MODELS, "oracle")},
                  improved=int(np.sum(a["r6_field"] < a["true_field"])), contact=contact,
                  scalar_mixed=details)
    pilots = {}
    for mode in ("identity", "darcy", "joint"):
        fields = {k: 1.-float(a[f"pilot_{mode}_{k}2"].sum())/mixed_results["both"]["true2"]
                  for k in ("mean", "nearest")}
        fields["median_relative_radius"] = float(np.median(a[f"pilot_{mode}_radius"]))
        pilots[mode] = fields
    result["pilots"] = dict(pairs=int(a["pilot_draws"].sum()), **pilots)
    if detailed:
        result["association"] = association(records)
    return result


def analyze(arms):
    fits = training(arms)
    rows, cases, base = [], {}, {}
    for name, arm in arms.items():
        sample = list(panel(name, arm, fits[arm["device"]]["fit"]))
        rows.extend(sample)
        case = dict(cells=arm["counts"], menus=arm["menus"], anchor=arm["keys"][0])
        for m in MESH[1:]:
            case[str(m)] = summary([r for r in sample if r["mesh"] == m])
        cases[name] = case
    for g, m in enumerate(MESH):
        diff = np.concatenate([scores(a["z"][g], a["goal"])-scores(a["h"][g], a["goal"])
                               for a in arms.values()])
        err = np.concatenate([scores(a["z"][g]-a["h"][g], 0.)[:, 2] for a in arms.values()])
        base[str(m)] = dict(n=len(diff), field=float(err.mean()),
                            mae=dict(zip(METRICS, np.abs(diff).mean(axis=0).tolist())),
                            bias=dict(zip(METRICS, diff.mean(axis=0).tolist())),
                            clipped=sum(int(np.count_nonzero(a["clips"][g])) for a in arms.values()))
    overall = {str(m): summary([r for r in rows if r["mesh"] == m], detailed=True) for m in MESH[1:]}
    return dict(grids=MESH, raw_all=base, features=MODELS, held_out=fits,
                overall=overall, cases=cases), rows


def plot(result, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, gray = "#1C3548", "#52697B"
    teal, rust, blue = "#007F79", "#BC5026", "#2C5D99"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": gray, "ytick.color": gray})
    fig = plt.figure(figsize=(13, 9.5))
    fig.text(.048, .941, "How much of the mesh response depends on the layout?",
             fontsize=19, weight="bold")
    fig.text(.048, .901, "140 distinct challengers, each compared with its own anchor.   "
             "The mixed response subtracts the layout change at M20.", fontsize=11, color=gray)
    ax = [fig.add_axes([x, y, .341, .276]) for y in (.554, .115) for x in (.132, .606)]
    a, b, c, d = ax
    for g, title in zip(ax, ("a    Mixed response magnitude at M30",
                             "b    Fraction of squared change explained at M30",
                             "c    Explaining change with two R6 pilots",
                             "d    Pilot coverage and prediction error at M30")):
        g.set_title(title, loc="left", weight="bold", pad=13, fontsize=11.5)
        g.spines[:].set_visible(False)
        g.set_axisbelow(True)
        g.grid(axis="x" if g in (b, c) else "both", color="#DFE7EB", lw=.7)
        g.tick_params(length=0, pad=6, labelsize=9.5)
    lim = 16.
    a.plot([0, lim], [0, lim], "--", lw=1., color=gray)
    d.axhline(1., color=ink, ls="--", lw=1.)
    subset = [r for r in rows if r["mesh"] == 30]
    for label, color, mark, group in (("Other devices", "#9CABBA", "o", "other"),
                                       ("Circular rotator", rust, "^", "circ_rot"),
                                       ("Complex cloak", teal, "s", "comp_cloak")):
        data = [r for r in subset if (r["device"] if r["device"] in ("circ_rot", "comp_cloak")
                                      else "other") == group]
        for g, x, y in ((a, [r["true_field"]*1.e3 for r in data], [r["pred_field"]*1.e3 for r in data]),
                        (d, [r["pilot_joint_radius"] for r in data],
                         [np.sqrt(r["pilot_joint_nearest2"]/(r["true_W2"]+r["true_C2"])) for r in data])):
            g.scatter(x, y, marker=mark, color=color, s=25, alpha=.83, linewidths=0., label=label)
    a.set(xlim=(0., lim), ylim=(0., lim), xlabel="MAC  (×10⁻³)", ylabel="R6  (×10⁻³)")
    a.legend(ncol=1, loc="upper left", frameon=False, fontsize=9, handletextpad=.15)
    d.set(xlim=(0., 1.), ylim=(0., 2.), xlabel="Relative projection residual in the joint features",
          ylabel="Relative field error  (Frobenius)")
    d.text(.015, 1.06, "Zero-mix reference", color=ink, fontsize=9)
    labels = [f"{dev}   {arm}" for dev in ("Circ. cloak", "Circ. conc.", "Circ. rot.",
                                            "Comp. cloak", "Comp. conc.", "Comp. rot.") for arm in "FM"]
    for j, row in enumerate(result["cases"].values()):
        v = [row["30"]["mixed"][k]["explained"]["r6"] for k in ("W", "C")]
        b.plot(v, [j]*2, color="#CAD6DE", lw=2., zorder=1)
        for x, l, s, color in zip(v, ("Outer field", "Core"), ("o", "D"), (blue, rust)):
            b.scatter(x, j, s=26, marker=s, color=color, label=l if j == 0 else None, zorder=2)
    b.set(yticks=range(12), yticklabels=labels, ylim=(11.6, -.6), xlim=(0., 1.025))
    b.legend(loc="lower left", frameon=False, fontsize=9, handletextpad=.1)
    labels = []
    i = 0
    for mode, name in (("identity", "Cell ID"), ("darcy", "Darcy"), ("joint", "Joint")):
        for stat, suffix in (("mean", "random"), ("nearest", "closest")):
            labels.append(name+" · "+suffix)
            for j, (m, color) in enumerate((("25", teal), ("30", blue))):
                x = result["overall"][m]["pilots"][mode][stat]
                c.barh(i+(j-.5)*.34, x, height=.31, color=color, label="M"+m if i == 0 else None)
            i += 1
    c.axvline(0., color=gray, lw=.8)
    c.set(yticks=range(i), yticklabels=labels, ylim=(5.6, -.6), xlim=(-.22, 1.),
          xlabel="Fraction of squared change explained")
    c.legend(frameon=False, loc="lower right", fontsize=9)
    for g in (b, c):
        g.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    fig.text(.048, .026, "Closest uses the smallest relative feature projection residual for each target.   "
             "F = free, M = matched.   Pilots exclude the target.", color=gray, fontsize=9.5)
    fig.savefig(DATA.parent/"figures"/"tangent_transfer.png", dpi=160)
    plt.close(fig)


def main(make_plot=False):
    result, rows = analyze(archive())
    (DATA/"tangent_transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                              encoding="utf8")
    with (DATA/"tangent_transfer.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if make_plot:
        plot(result, rows)
    for m, r in result["overall"].items():
        print(m, r["n"], r["mixed"]["both"]["explained"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="also regenerate the PNG")
    main(parser.parse_args().plot)
