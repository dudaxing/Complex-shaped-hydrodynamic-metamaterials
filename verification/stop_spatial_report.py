"""Source, layout and joint holdouts plus finite spatial-law response checks."""
from collections import defaultdict
from functools import lru_cache
import numpy as np

from .active_model import DATA, ORDER, MESHES, NEW, rows, write_table, EPS, TOL
from .active_decision import number
from .stop_spatial import history, fit, SPATIAL, map_kernel, offsets, INDEX
from .stop_spatial_fields import ARCHIVE, mechanism

SPLITS = ("map", "geometry", "both")
METHODS = ("raw", "width", "constant", "white", "spatial")
MODES = ("gradient", "checker", "random0", "random1", "random2", "random3")
LAMBDAS = (-4., 0., 4.)


@lru_cache(None)
def fresh():
    q = frozenset(x["key"] for x in rows("train_front") if x["variant"] in NEW)
    if len(q) != 24:
        raise ValueError("Historical geometry pool")
    return q


def partition(samples, split, mode):
    if split not in SPLITS or (mode is None) != (split == "geometry"):
        raise ValueError("Invalid holdout")
    test, training = [], []
    for p in samples:
        same = p.mode == mode
        if split == "map":
            (test if same else training).append(p)
        elif split == "geometry":
            (test if p.key in fresh() else training).append(p)
        elif same and p.key in fresh():
            test.append(p)
        elif not same and p.key not in fresh():
            training.append(p)
    if split != "geometry" and any(p.mode == mode for p in training):
        raise ValueError("Map leaked")
    if split != "map" and any(p.key in fresh() for p in training):
        raise ValueError("Geometry leaked")
    return test, training


def holdouts():
    samples, base = history()
    for key, points in samples.items():
        d, m, j = key
        for split in SPLITS:
            modes = (None,) if split == "geometry" else sorted({q.mode for q in points})
            for mode in modes:
                test, train = partition(points, split, mode)
                if not test:
                    continue
                fits = {name: fit(d, train, base[key], name) for name in ("spatial", "white", "constant")}
                for name in METHODS:
                    reg, width = fits[name if name in fits else "spatial"]
                    for p in test:
                        delta, amp = reg.predict(p.source, p.predicted)
                        reference = p.predicted + p.error
                        drift = 0. if name in ("raw", "width") else delta
                        forecast = p.predicted + drift
                        lo, hi = base[key] if name == "raw" else amp * width
                        err = reference - forecast
                        tol = 10*TOL
                        yield dict(split=split, model=name, device=d, mesh=m, metric=j, source=p.source,
                                   key=p.key, tag=p.tag, origin=p.archive, training=len(train),
                                   train_maps=len({q.mode for q in train}), predicted=p.predicted, shift=drift,
                                   direct=reference, error=err, abs_error=abs(err), power=amp**2-1,
                                   lo=lo, hi=hi, below=int(err < -lo-tol), above=int(err > hi+tol),
                                   false_safe=int(forecast+hi <= EPS+tol < reference),
                                   false_reject=int(reference <= EPS+tol < forecast+hi))


def summarize(held):
    groups = defaultdict(list)
    for q in held:
        for sub in ("all", q["device"]):
            groups[q["split"], q["model"], sub].append(q)
    for (split, model, d), records in groups.items():
        err = np.array([q["abs_error"] for q in records])
        missing = [q for q in records if q["below"] or q["above"]]
        def block(q):
            return q["device"], q["mesh"], q["source"]
        yield dict(split=split, model=model, device=d, n=len(err), mae=err.mean(), worst=err.max(),
                   rmse=np.sqrt(np.mean(err**2)), mean_width=np.mean([q["lo"]+q["hi"] for q in records]),
                   covered=len(err)-len(missing), blocks=len(set(map(block, records))),
                   blocks_missed=len(set(map(block, missing))),
                   **{k: sum(q[k] for q in records) for k in ("below", "above", "false_safe", "false_reject")})


def roughness(x):
    """Fraction of unlike nearest-neighbour edges for a +/- one field."""
    return sum(np.sum(np.diff(x, axis=k)**2) for k in (0, 1)) / (4 * 2 * 49 * 50)


@lru_cache(None)
def modes_for(d):
    V = np.stack([offsets(d, "plus2_"+s)/2. for s in MODES])
    if (not np.all(np.abs(V) == 1) or np.any(V.sum(axis=(1, 2)))
            or not np.array_equal(-2*V, np.stack([offsets(d, "minus2_"+s) for s in MODES]))):
        raise ValueError("The fixed-RMS subfamily must be balanced and antithetic")
    U = 2*V.reshape(len(V), -1).T
    if np.linalg.matrix_rank(U) != len(MODES):
        raise ArithmeticError("Dependent maps")
    return U, np.array([roughness(x) for x in V])


def probabilities(rough, lam):
    z = -lam*rough
    z = np.exp(z-z.max())
    return z/z.sum()


def law_statistics(device, values, lam):
    """Two metrics, six modes, two signs. The kernel does not set these probabilities."""
    U, rough = modes_for(device)
    p = probabilities(rough, lam)
    p1 = -p*(rough-p@rough)
    center = values.mean(axis=2)
    odd = .5*(values[:, :, 0]-values[:, :, 1])
    mu = center@p
    scatter = center-mu[:, None]
    linear = U@np.linalg.solve(U.T@U, odd.T)
    modal = linear.T@U
    cov_odd = (modal*p)@modal.T
    cov_even = (scatter*p)@scatter.T
    var = cov_odd + cov_even
    delta = center@p1
    violation = ((values > EPS+10*TOL).any(axis=0)).mean(axis=1)
    direct = (values*p[None, :, None]).sum(axis=(1, 2))/2
    residual = (values-direct[:, None, None]).reshape(2, -1)
    covariance = (residual*np.repeat(p/2, 2)) @ residual.T
    h = 1.e-4
    fd = center@((probabilities(rough, lam+h)-probabilities(rough, lam-h))/(2*h))
    error = max(np.max(np.abs(covariance-var)), np.max(np.abs(mu-direct)), np.max(np.abs(modal-odd)))
    if error > 1.e-10 or np.max(np.abs(fd-delta)) > 1.e-8:
        raise ArithmeticError("Finite-law identity failed")
    out = dict(lam=lam, roughness=p@rough, corr=1-2*(p@rough), exceedance=violation@p,
               cov_LF=var[0, 1], identity_err=error, derivative_err=np.max(np.abs(fd-delta)))
    for i, j in enumerate("LF"):
        out.update({j+"_mean": mu[i], j+"_derivative": delta[i], j+"_sd": np.sqrt(var[i, i]),
                    j+"_odd_var": cov_odd[i, i], j+"_even_var": cov_even[i, i]})
    return out


def law():
    # Geometry-fold models only. No MAC data from the four Active nominations used here.
    samples, base = history()
    estimates = {(q["device"], int(q["mesh"]), q["scenario"], q["variant"]): q for q in rows("panel")}
    for d in ORDER:
        for m in MESHES:
            fits = []
            for j in "LF":
                train = partition(samples[d, m, j], "geometry", None)[1]
                fits.append(fit(d, train, base[d, m, j])[0])
            for v in NEW:
                raw = np.zeros((2, len(MODES), 2))
                corrected = raw.copy()
                for a, mode in enumerate(MODES):
                    for b, sign in enumerate(("plus2", "minus2")):
                        s = sign+"_"+mode
                        point, control = (estimates[d, m, s, k] for k in (v, "inc"))
                        if point["key"] not in fresh() or point["method"] != "prediction":
                            raise ValueError("Missing held-out R6 point")
                        for i, j in enumerate("LF"):
                            x = number(d, s, j, point[j])-number(d, s, j, control[j])
                            raw[i, a, b] = x
                            corrected[i, a, b] = x + fits[i].predict(s, x)[0]
                for model, y in (("raw", raw), ("spatial", corrected)):
                    for lam in LAMBDAS:
                        yield dict(device=d, mesh=m, variant=v, key=point["key"], model=model,
                                   **law_statistics(d, y, lam))


def patterns():
    for d in ORDER:
        _, v = modes_for(d)
        for s in SPATIAL:
            i = INDEX[s]
            z = offsets(d, s)/2.
            row = dict(device=d, source=s, mean=z.mean(), power=np.mean(z*z), roughness=roughness(z),
                       spatial=map_kernel(d)[i, i], white=map_kernel(d, "white")[i, i])
            mode = s.split("_", 1)[1]
            for lam in LAMBDAS:
                row[f"mass_{lam:g}"] = probabilities(v, lam)[MODES.index(mode)]/2 if mode in MODES else 0.
            yield row


def signed_pairs(held):
    # Only complete +/- pairs with the same geometry, mesh and split are used.
    groups = defaultdict(dict)
    for q in held:
        if q["model"] not in ("raw", "spatial"):
            continue
        label, mode = q["source"].split("_", 1)
        k = q["split"], q["model"], q["device"], q["mesh"], q["key"], mode, q["metric"]
        if label in groups[k]:
            raise ValueError("Duplicate signed support")
        groups[k][label] = q
    for (split, model, d, mesh, key, mode, metric), pair in groups.items():
        if set(pair) != {"plus2", "minus2"}:
            continue
        pos, neg = pair["plus2"], pair["minus2"]
        p = np.array([r["predicted"] + r["shift"] for r in (pos, neg)])
        y = np.array([r["direct"] for r in (pos, neg)])
        b = np.array([r["hi"] for r in (pos, neg)])
        yield dict(split=split, model=model, device=d, mesh=mesh, key=key, mode=mode, metric=metric,
                   tag=pos["tag"], mean_pred=p.mean(), mean_mac=y.mean(), mean_err=abs((p-y).mean()),
                   sd_pred=p.std(), sd_mac=y.std(), sd_err=abs(p.std()-y.std()),
                   odd_pred=(p[0]-p[1])/2, odd_mac=(y[0]-y[1])/2,
                   exceedance_pred=np.mean(p > EPS+10*TOL), exceedance_mac=np.mean(y > EPS+10*TOL),
                   exceedance_upper=np.mean(p+b > EPS+10*TOL))


def generate():
    held = list(holdouts())
    with np.load(ARCHIVE, allow_pickle=False) as witness:
        archived = list(mechanism(witness))
    return dict(cloak=archived, maps=list(patterns()), holdouts=held, summary=list(summarize(held)),
                pairs=list(signed_pairs(held)), law=list(law()))


if __name__ == "__main__":
    for name, result in generate().items():
        write_table(DATA / f"stop_spatial_{name}.csv", result)
        print(name, len(result))
