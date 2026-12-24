"""Factorial subgroups of the circular cloak bottleneck and a neighboring four-cell orbit."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np

from reproduction import geometry
from .floor_cloak import model_fields, DEVICE, allocation, gram
from .balance_model import limits
from .floor_model import source as direct_source
from .balance_nom import score, SCENARIOS
from .coop_cloak_fields import ROOT, SOURCES, NAMES, DATA, layouts, geometry_id, partition as zones
from .coop_cloak_fields import frozen, different, MESHES, load
from .fab_panel import control, read
from .neighbor_fields import masks, observation
from .tol_response import write_table, couple

METRICS = ("L2", "E2", "J2", "scale", "phase", "skew", "mean", "split", "gain")
STATES = tuple((m, s) for m in MESHES for s in SCENARIOS)


def region():
    g, b, h, f = frozen()
    groups, dist, shell = zones(g, b, h, f)
    designs = load(DATA/"floor_winners.npz")
    changed = dict(changed_guard=different(g,f), changed_margin=different(h,f),
                   free_diff=different(f, designs[DEVICE, "free"]),
                   five_diff=different(f, designs[DEVICE, "five"]))
    rows = []
    for i, j in zip(*np.nonzero(shell & (dist <= 2)), strict=True):
        bit = sum(1 << k for k, mask in enumerate(groups) if mask[i,j])
        donor = h if bit == 8 else g if bit else f
        row = dict(cell=50*i+j, i=i, j=j, distance=dist[i,j], bit=bit,
                   changed_guard=int(changed["changed_guard"][i,j]),
                   changed_margin=int(changed["changed_margin"][i,j]))
        for name, pair in (("full", f), ("donor", donor)):
            row.update({name+"_sid": pair[0][i,j], **{name+f"_p{k}": v for k, v in enumerate(pair[1][i,j])}})
        for k in ("free", "five"):
            row[k+"_diff"] = int(changed[k+"_diff"][i,j])
        rows.append(row)
    return rows


def split_cross(raw, y, bg, gap, obs, mask, i, j):
    p, a, b, c = mask, mask+i, mask+j, mask+i+j
    # First add increments after closure, then before closure, then use the actual coupled field.
    sum_q = score(DEVICE, y[a]+y[b]-y[p], bg)
    sum_u = score(DEVICE, couple(raw[a]+raw[b]-raw[p], 2., gap), bg)
    out = []
    for k in ("L2", "E2", "J2"):
        z = [obs[l][k] for l in (p, a, b, c)]
        nominal = z[1]+z[2]-z[0]
        out.append(dict(context=p, bit1=i, bit2=j, metric=k, mixed=z[3]-nominal,
                        score=sum_q[k]-nominal, gap=sum_u[k]-sum_q[k], field=z[3]-sum_u[k],
                        additive_depth=sum_q[k], additive_plane=sum_u[k]))
    return out


def response(grams, weights):
    """Norm and subgradient on all 16 vertices for a common mixture over the 8 states."""
    w = np.asarray(weights, float)
    if (w.shape != (16,) or not np.isfinite(w).all() or np.min(w) < 0 or abs(w.sum()-1.) > 1.e-14):
        raise ValueError("Weights must be convex")
    W = np.kron(w[:, None], np.eye(2))
    vals, vec = np.linalg.eigh(W.T@grams@W)
    e, j = np.sqrt(vals[:, :, -1]).T
    loss = np.hypot(e, j)
    if not np.all(loss > 0):
        raise ArithmeticError("Degenerate support")
    slopes = np.zeros((len(loss), 16))
    for k in range(2):
        v = vec[:, k, :, -1, None]
        slopes += ((grams[:, k]@W@v).reshape(len(loss), 16, 2)@v)[:, :, 0]
    return e, j, loss, slopes/loss[:, None]


def lower_pair(first, second):
    """Maximize the minimum of the 16 affine supports on a closed unit interval."""
    d = first-second
    trial = [0., 1.]
    for j, i in combinations(range(len(d)), 2):
        if abs(d[i]-d[j]) > 1.e-14:
            trial.append(np.clip((second[j]-second[i])/(d[i]-d[j]), 0., 1.))
    return max((np.min(second+t*d), t) for t in trial)


def certificates(grams):
    # Rounded primal witnesses from a preliminary minimax run. The proof does not rely on convergence.
    specs = (("full", 0, {4: .0548870342, 5: .00306107645}, (4, 5)),
             ("guard", 6, {7: .106338496, 15: .0516374462}, (3, 4)))
    stats, primal, dual = [], [], []
    for name, base, sparse, (a, b) in specs:
        caps = response(grams, np.eye(16)[0])[2]
        if name == "guard":
            caps[3] = limits(DEVICE)[2]
        w = np.array([sparse.get(i, 0.) for i in range(16)])
        w[base] = 1.-w.sum()
        e, j, loss, support = response(grams, w)
        first, second = (support[i]/caps[i] for i in (a, b))
        lower, alpha = lower_pair(first, second)
        upper = max(loss/caps)
        if not -1.e-13 < upper-lower < 1.e-8:
            raise ArithmeticError("Loose certificate")
        stats.append(dict(name=name, first=a, second=b, alpha=alpha,
                          lower=lower, upper=upper, gap=upper-lower))
        for i, (mesh, s) in enumerate(STATES):
            primal.append(dict(name=name, idx=i, mesh=mesh, scenario=s, E=e[i], J=j[i], L=loss[i],
                               cap=caps[i], ratio=loss[i]/caps[i]))
        for k in range(16):
            dual.append(dict(name=name, mask=k, weight=w[k], first=first[k], second=second[k],
                             support=alpha*first[k]+(1.-alpha)*second[k]))
    return dict(cert=stats, mixture=primal, dual=dual)


def study(root):
    records, interactions, attribution, cost = [], [], [], []
    cases = layouts(DEVICE)
    core, _, outer = masks(geometry, DEVICE)
    grams = []
    solved = {(int(q["mesh"]), q["state"]): q for q in read(DATA/"floor_mac.csv")
              if q["arm"] == "full" and q["device"] == DEVICE and q["tag"] == "refine"}
    old = {(int(q["mesh"]), q["scenario"]): q for q in read(DATA/"floor_direct.csv")
           if q["arm"] == "full" and q["device"] == DEVICE and q["tag"] == "refine"}
    for m in MESHES:
        for j, source in enumerate(SOURCES):
            u, logs = model_fields(root, m, source, cases)
            cost.extend(logs)
            bg = control(root.parent, m, source)
            ref = direct_source(root.parent/"Floor1_full", DEVICE, "refine", cases[0], m, source)
            if ref["field_sha256"] != solved[m, source]["field_sha256"]:
                raise ValueError("Stale reference field")
            raw = ref["fields"]+(u-u[0])
            for name, gap in zip(SCENARIOS[2*j:2*j+2], (0., .2), strict=True):
                meta = dict(mesh=m, scenario=name)
                y, y0 = [couple(x, 2., gap) for x in raw], couple(bg, 2., gap)
                obs = [score(DEVICE, q, y0) for q in y]
                vectors = [observation(q, y0, core, outer) for q in y]
                for v in vectors:
                    v[-2:] -= np.exp(-1.)*np.eye(2)
                grams.append(gram(np.concatenate(vectors, axis=-1)))
                refrow = old[m, name]
                if (refrow["key"] != geometry_id(*cases[0])
                        or any(abs(float(refrow[k])-obs[0][k]) > 1.e-10 for k in refrow.keys() & obs[0].keys())):
                    raise ArithmeticError("Anchor observation mismatch")
                for mask, q in enumerate(obs):
                    records.append(dict(**meta, mask=mask, key=geometry_id(*cases[mask]), **q))
                for col in METRICS:
                    z = np.array([r[col] for r in obs])
                    for bit, (avg, lo, hi) in enumerate(allocation(z)):
                        attribution.append(dict(**meta, metric=col, group=NAMES[bit], bit=1 << bit,
                                                mean=avg, lo=lo, hi=hi, total=z[15]-z[0]))
                for a, b in combinations((1, 2, 4, 8), 2):
                    for mask in range(16):
                        if mask & (a+b):
                            continue
                        for row in split_cross(raw, y, y0, gap, obs, mask, a, b):
                            interactions.append(dict(**meta, **row))
    return np.stack(grams), dict(region=region(), metrics=records, cross=interactions,
                                effects=attribution, cost=cost)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--qa", action="store_true")
    a = p.parse_args()
    H, tables = study(a.root.resolve())
    np.savez_compressed(DATA/"coop_cloak_hull.npz", grams=H, states=np.array(STATES),
                        keys=np.array([r["key"] for r in tables["metrics"][:16]]))
    for key, rows in {**tables, **certificates(H)}.items():
        write_table(DATA/f"coop_cloak_{key}.csv", rows)
    if a.qa:
        from .fab_qa import evaluate
        designs = {(DEVICE, str(m)): pair for m, pair in layouts(DEVICE).items()}
        write_table(DATA/"coop_cloak_qa.csv", evaluate(designs, workers=2))
