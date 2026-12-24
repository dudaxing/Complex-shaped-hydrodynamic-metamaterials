"""Nominal vs. additive-short-pillar tension in the circular cloak.
Compute response-space certificates and the four-region factorial decomposition.
"""
import argparse
from itertools import permutations
from pathlib import Path
import hashlib
import numpy as np
from reproduction import geometry
from .balance_model import field, limits, SPECIAL
from .balance_nom import score, SCENARIOS, COLS
from .floor_cloak_fields import (ROOT, SOURCES, NAMES, MESHES, DATA, layouts, geometry_id,
                                  fingerprint, tiers, load)
from .fab_panel import control, read
from .neighbor_fields import masks, observation
from .tol_response import write_table, couple

DEVICE = "circ_cloak"
PROBES = ((40, "nominal"), (30, SPECIAL))
ARMS = ("update", "local")
COLUMNS = ("L", "E", "J", "L2", "E2", "J2", "scale", "phase", "skew", "mean", "split")


def gram(y):
    return np.stack([p.T@p for p in (y[:-2], y[-2:])])


def compact(a, b):
    """Pencils X(t)^T X(t) for outer and core, including cross Grams."""
    d = b-a
    g0, g2 = gram(a), gram(d)
    return np.stack([g0, gram(b)-g0-g2, g2])


def value(coeff, t):
    c0, c1, c2 = coeff
    vals, V = np.linalg.eigh(c0+t*(c1+t*c2))
    v = V[:, :, -1]
    loss = np.sqrt(vals[:, -1].sum())
    if not loss > 0:
        raise ValueError("Zero support cannot separate the two references")
    # The chosen principal vector yields a subgradient even at equality of eigenvalues.
    deriv = np.einsum("ij,ijk,ik->", v, c1+2*t*c2, v)/(2*loss)
    return loss, deriv, min(vals[:, 1]-vals[:, 0])


def certificate(coeff, caps):
    def both(t):
        return np.array([value(a, t) for a in coeff])
    def residual(t):
        return both(t)[:, 0]/caps-1
    lo, hi = 0., 1.
    if not (residual(lo)[0] > residual(lo)[1] and residual(hi)[0] < residual(hi)[1]):
        raise ValueError("No bracketing pair")
    for _ in range(46):
        t = (lo+hi)/2
        if residual(t)[0] >= residual(t)[1]:
            lo = t
        else:
            hi = t
    t = (lo+hi)/2
    slopes = both(t)[:, 1]/caps
    if not slopes[0] < 0 < slopes[1]:
        raise ArithmeticError("Invalid active support directions")
    alpha = slopes[1]/(slopes[1]-slopes[0])
    w = np.array([alpha, 1-alpha])
    b0 = w@residual(t)
    b1 = w@slopes
    lower = min(b0-t*b1, b0+(1-t)*b1)
    upper = max(residual(t))
    if not 0 < lower <= upper+1.e-14 or upper-lower > 1.e-11:
        raise ArithmeticError("Unresolved response tradeoff")
    return dict(t=t, left=lo, right=hi, normal_weight=alpha, lower=lower, upper=upper,
                nominal_slope=slopes[0], joint_slope=slopes[1], nominal_cap=caps[0], joint_cap=caps[1])


def support(vec, query):
    """Linear support pairing at a nonzero response vector with two operator blocks."""
    scale, result = 0., 0.
    for sl in (slice(-2), slice(-2, None)):
        x = vec[sl]
        v = np.linalg.eigh(x.T@x)[1][:, -1]
        result += (x@v)@(query[sl]@v)
        scale += (x@v)@(x@v)
    return result/np.sqrt(scale)


def contrasts(rows):
    out = []
    for m in MESHES:
        for anchor in ("MAC", *ARMS):
            group = [q for q in rows if q["mesh"] == m and q["model"] == anchor]
            obs = {(q["scenario"], q["arm"]): q for q in group}
            for k in COLUMNS:
                a, b = ARMS if anchor == "MAC" else (0, 15)
                z = [obs[s, b][k]-obs[s, a][k] for s in SCENARIOS]
                base, short, plus, cross = z
                out.append(dict(mesh=m, model=anchor, metric=k, total=cross, nominal=base,
                                growth=plus-base, short=short-base, interaction=cross-plus-short+base))
    return out


def allocation(cube):
    """Exact group contributions, including interaction and order ranges."""
    means = []
    for i in range(4):
        marginals = []
        for order in permutations(range(4)):
            mask = sum(1 << j for j in order[:order.index(i)])
            marginals.append(cube[mask+(1 << i)]-cube[mask])
        means.append((np.mean(marginals), min(marginals), max(marginals)))
    if abs(sum(v[0] for v in means)-cube[-1]+cube[0]) > 1.e-12:
        raise ArithmeticError("Inconsistent regional totals")
    return means


def model_fields(root, mesh, source, cases):
    with np.load(root/f"{DEVICE}_{mesh}_{source}.npz", allow_pickle=False) as f:
        u = f["fields"]
        if (u.shape != (16, 50, 50, 2, 2) or not np.isfinite(u).all() or
                f["signature"] != fingerprint(DEVICE, mesh, source, cases)
                or f["field_sha"] != hashlib.sha256(u.tobytes()).hexdigest()):
            raise ValueError("Stale fields")
        logs = []
        for i, pair in cases.items():
            r = {k: f[k][i] for k in ("residual", "flux", "reciprocity", "seconds", "sealed")}
            if not all(0 <= r[k] < 1.e-7 for k in ("residual", "flux", "reciprocity")) or r["seconds"] <= 0:
                raise ArithmeticError("Unconverged response")
            logs.append(dict(mesh=mesh, source=source, mask=i, key=geometry_id(*pair),
                             field_sha=hashlib.sha256(u[i].tobytes()).hexdigest(), **r,
                             blocks=int(f["nblocks"]) if i == 0 else 0, read_s=float(f["read_s"]) if i == 0 else 0.))
    return u, logs


def pencils(vectors):
    bounds = np.array(limits(DEVICE)[1:3])
    obs = [[vectors[m, s, "MAC", tag] for tag in ARMS] for m, s in PROBES]
    coeff = [compact(*xy) for xy in obs]
    cert = certificate(coeff, bounds)
    t, lam = cert["t"], cert["normal_weight"]
    mid = [x+t*(y-x) for x, y in obs]
    co, values = [], []
    for (mesh, scenario), g in zip(PROBES, coeff, strict=True):
        for i, k in enumerate(("outer", "core")):
            for j in range(3):
                co.append(dict(mesh=mesh, scenario=scenario, region=k, degree=j,
                               xx=g[j,i,0,0], xy=g[j,i,0,1], yy=g[j,i,1,1]))
    for (m, s, model, tag) in vectors:
        if (m, s) != PROBES[0]:
            continue
        x = [vectors[mm, ss, model, tag] for mm, ss in PROBES]
        w = np.array([lam, 1-lam])
        level = np.array([support(u, q) for u, q in zip(mid, x, strict=True)])/bounds
        ratio = np.array([value(compact(y, y), 0.)[0] for y in x])/bounds
        if np.max(level-ratio) > 1.e-10:
            raise ArithmeticError("Invalid separating function")
        values.append(dict(model=model, arm=tag, nominal=ratio[0], joint=ratio[1],
                           nominal_support=level[0], joint_support=level[1], gap=w@level-1))
    return co, [cert], values


def gram_hull(root):
    """Retain all column cross-products needed for mixtures of 11 matched residual fields."""
    from .balance_model import CASES, state
    pairs = {tag: pair for (d, tag), pair in load(DATA/"balance_shortlist.npz").items() if d == DEVICE}
    core, _, outer = masks(geometry, DEVICE)
    old = {(r["tag"], int(r["mesh"]), r["scenario"]): r
           for r in read(DATA/"balance_direct.csv") if r["device"] == DEVICE}
    hashes = {(q["tag"], int(q["mesh"]), q["state"]): q["field_sha256"]
              for q in read(DATA/"balance_mac.csv") if q["role"] == "trials" and q["device"] == DEVICE}
    data = {}
    for m, s in CASES:
        src, h, g = state(s)
        bg = couple(control(root.parent, m, src), (h+g)/800, g/800)
        rows = []
        for t, pair in pairs.items():
            f = field(root.parent/"Balance1", DEVICE, t, pair, m, src)
            if (t, m, src) in hashes and str(f["field_sha256"]) != hashes[t, m, src]:
                raise ValueError("Unrecognized saved MAC solution")
            y = couple(f["fields"], (h+g)/800, g/800)
            v = observation(y, bg, core, outer)
            v[-2:] -= np.exp(-1.)*np.eye(2)
            rows.append(v)
            e, j = np.sqrt(np.linalg.eigvalsh(gram(v))[:, 1])
            ref = old.pop((t, m, s))
            if (ref["key"] != geometry_id(*pair) or abs(float(ref["E"])-e) > 1.e-10
                    or abs(float(ref["J"])-j) > 1.e-10):
                raise ArithmeticError("Mixture endpoint mismatch")
        a = np.concatenate(rows, axis=-1)
        data[f"M{m}_{s}"] = gram(a)
    if old:
        raise ValueError("Missing scenario")
    return dict(tags=np.array(list(pairs)), **data)


def mixture(hull, weights):
    """Per-point affine support lower bounds checked in the compressed coordinates."""
    from .balance_model import CASES
    size = len(hull["tags"])
    if len(weights) != size or min(weights) < 0 or not np.isclose(sum(weights), 1., rtol=0., atol=1.e-14):
        raise ArithmeticError("Invalid weights")
    W = np.kron(np.reshape(weights, (-1, 1)), np.eye(2))
    predictions, supports = [], {}
    for m, s in CASES:
        G = hull[f"M{m}_{s}"]
        eig, v = np.linalg.eigh(W.T@G@W)
        e, j = np.sqrt(eig[:, -1])
        L = np.hypot(e, j)
        r = np.zeros(size)
        for i in range(2):
            u = v[i, :, -1]
            r += (G[i]@W@u).reshape(size, 2)@u/L
        supports[m, s] = r
        predictions.append(dict(mesh=m, scenario=s, E=e, J=j, L=L))
    return predictions, supports


def relaxation(hull):
    from .balance_model import CASES, components
    tags = hull["tags"].tolist()
    w0 = [dict(margin=.40, update=.53, local=.07).get(t, 0.) for t in tags]
    w1 = [dict(margin=.3995966, update=.5308904, local=.0695130).get(t, 0.) for t in tags]
    caps, n, w, *_ = limits(DEVICE)
    old = {(int(r["mesh"]), r["scenario"]): r for r in read(DATA/"balance_direct.csv")
           if r["device"] == DEVICE and r["tag"] == "local"}
    records, stats, dual = [], [], []
    for name, weights in zip(("rounded", "refined"), (w0, w1), strict=True):
        rows, supports = mixture(hull, weights)
        L, E = [np.array([q[k] for q in rows]) for k in ("L", "E")]
        a, b = [supports[key]/limit for key, limit in zip(PROBES, (n, w), strict=True)]
        # The best lower bound induced by this pair of supports is a 1D concave envelope.
        c = a-b
        trial = [0., 1.]
        for i in range(len(tags)):
            for j in range(i):
                if abs(c[i]-c[j]) > 1.e-14:
                    trial.append(np.clip((b[j]-b[i])/(c[i]-c[j]), 0., 1.))
        lower, lam = max((min(b+t*c), t) for t in trial)
        u = max(max(L[[0,6]])/n, max(L)/w)
        ratio = max(components(L, E, None)/caps)
        short = max(r["E"]/float(old[m, s]["E"]) for r, (m, s) in zip(rows, CASES, strict=True)
                    if s == "short160")
        stats.append(dict(name=name, N=max(L[[0,6]]), W=max(L), upper=u, lower=lower,
                          weight=lam, max_functional=ratio, short_ratio=short))
        records.extend(dict(name=name, **r) for r in rows)
        dual.extend(dict(name=name, tag=t, weight=weights[i],
                         normal_support=a[i], joint_support=b[i], dual=b[i]+lam*c[i])
                    for i, t in enumerate(tags))
    return {"mixture": records, "relax": stats, "dual": dual}


def study(root):
    cases = layouts(DEVICE)
    a, b = cases[0], cases[15]
    core, _, outer = masks(geometry, DEVICE)
    old = {(r["tag"], int(r["mesh"]), r["scenario"]): r for r in read(DATA/"balance_direct.csv")
           if r["device"] == DEVICE and r["scenario"] in SCENARIOS}
    keys = {(r["tag"], int(r["mesh"]), r["state"]): r["field_sha256"] for r in read(DATA/"balance_mac.csv")
            if r["device"] == DEVICE and r["role"] == "trials"}
    pairs = {tag: pair for (d, tag), pair in load(DATA/"balance_shortlist.npz").items() if d == DEVICE}
    if (len(pairs) != 11 or geometry_id(*pairs["local"]) != geometry_id(*b)
            or geometry_id(*pairs["update"]) != geometry_id(*a)):
        raise ValueError("Different archived endpoints")
    vectors = {}
    rows, effects, logs, changes = [], [], [], []
    for name, region in zip(NAMES, tiers(DEVICE), strict=True):
        count = lambda x: int((region & x).sum())
        changed = ((a[0] != b[0]) | (a[1] != b[1]).any(axis=-1)) & region
        changes.append(dict(region=name, cells=region.sum(), changed=changed.sum(),
                            family=count(a[0] != b[0]), angle=count(a[1][..., 2] != b[1][..., 2]),
                            extent=count(a[1][..., 0] != b[1][..., 0]),
                            first_um=800*(b[1][changed, 0]-a[1][changed, 0]).mean(),
                            second_um=800*(b[1][changed, 1]-a[1][changed, 1]).mean()))
    for m in MESHES:
        for j, source in enumerate(SOURCES):
            base, diary = model_fields(root, m, source, cases)
            logs.extend(diary)
            bg = control(root.parent, m, source)
            mac = {}
            for t, pair in pairs.items():
                f = field(root.parent/"Balance1", DEVICE, t, pair, m, source)
                if (t, m, source) in keys and str(f["field_sha256"]) != keys[t, m, source]:
                    raise ValueError("MAC identity mismatch")
                mac[t] = f["fields"]
            for gap, state in zip((0., .2), SCENARIOS[2*j:2*j+2], strict=True):
                u0 = couple(bg, 2., gap)

                def record(raw, key, model, tag):
                    y = couple(raw, 2., gap)
                    v = observation(y, u0, core, outer)
                    v[-2:] -= np.exp(-1.)*np.eye(2)
                    vectors[m, state, model, tag] = v
                    met = score(DEVICE, y, u0)
                    rows.append(dict(mesh=m, scenario=state, model=model, arm=tag, key=key, **met))
                    return met

                for t, pair in pairs.items():
                    r = record(mac[t], geometry_id(*pair), "MAC", t)
                    ref = old.pop((t, m, state))
                    if (geometry_id(*pair) != ref["key"] or
                            any(abs(float(ref[k])-r[k]) > 1.e-10 for k in ref.keys() & r.keys())):
                        raise ArithmeticError("Direct archive mismatch")
                for tag, a0 in zip(ARMS, (0, 15), strict=True):
                    cube = [record(mac[tag]+(base[i]-base[a0]), geometry_id(*pair), tag, i)
                            for i, pair in cases.items()]
                    for k in COLS:
                        f = np.array([r[k] for r in cube])
                        for region, part in zip(NAMES, allocation(f), strict=True):
                            avg, lo, hi = part
                            effects.append(dict(mesh=m, scenario=state, anchor=tag, metric=k,
                                                region=region, mean=avg, lo=lo, hi=hi, total=f[15]-f[0]))
    if old:
        raise ValueError("Unused historical measurements")
    coeff, cert, gates = pencils(vectors)
    return dict(metrics=rows, cost=logs, changes=changes, effects=effects, contrasts=contrasts(rows),
                pencils=coeff, certificate=cert, support=gates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--qa", action="store_true")
    a = p.parse_args()
    hull = gram_hull(a.root.resolve())
    np.savez_compressed(DATA/"floor_cloak_hull.npz", **hull)
    for key, rows in {**study(a.root.resolve()), **relaxation(hull)}.items():
        write_table(DATA/f"floor_cloak_{key}.csv", rows)
    if a.qa:
        from .fab_qa import evaluate
        designs = {(DEVICE, str(m)): pair for m, pair in layouts(DEVICE).items()}
        write_table(DATA/"floor_cloak_qa.csv", evaluate(designs, workers=2))
