"""Small sufficient statistics for an independent reconstruction of all MAC observations."""
import argparse
from pathlib import Path
import numpy as np
from .reserve_critical import BG, DATA, PROFILES, LOCK, cases, geometry, masks, validate
from .reserve_model import read
from .tol_response import MU, PITCH, Q


def witness(base):
    moments = {}
    names, keys, hashes, average, center, gram = [], [], [], [], [], []
    for controls in (True, False):
        for path, _, meta in cases(base, controls):
            d, v, m = (meta[k] for k in ("device", "tag", "mesh"))
            with np.load(path) as f:
                validate(f, meta)
                u = f["fields"]
                hashes.append(f["field_sha256"].item())
            core, _, exterior = masks(geometry, d)
            names.append((d, v, str(m)))
            keys.append(meta["key"])
            average.append(u.mean(axis=(0, 1)))
            center.append(u[core].mean(axis=0))
            if v == BG:
                moments[d, m] = u[exterior]
            b = moments[d, m]
            # Center the nearly equal mobilities before forming products.
            stack = np.column_stack([(u[exterior]-b).reshape(-1, 2), b.reshape(-1, 2),
                                     np.tile(np.eye(2), (len(b), 1))])
            gram.append(stack.T@stack)
    if len(set(names)) != len(names) or len(names) != 120:
        raise ValueError("Missing or duplicated response")
    return dict(names=names, keys=keys, hashes=hashes, average=average, center=center, gram=gram)


def reconstruct(data, goal):
    """Use only means and Gram products. No raw field or production observation routines."""
    lookup = {(d, v, int(m)): i for i, (d, v, m) in enumerate(data["names"])}
    eye, zero = np.eye(2), np.zeros((2, 2))
    for (d, v, m), i in lookup.items():
        if v == BG:
            continue
        j = lookup[d, BG, m]
        height, gap = PROFILES[LOCK[d]][:2]
        h = (height+gap)/800.
        alpha = (gap/(height+gap))**3
        c = h**2/12.
        matrices = []
        for k in (i, j):
            P = (1-alpha)*np.linalg.inv(eye-alpha/c*data["average"][k])
            W = c*(eye-P)
            matrices.append((P, W, data["center"][k]@P+W))
        (P, W, U), (R, T, V) = matrices
        C = np.linalg.solve(V.T, U.T).T
        if np.linalg.det(C) <= 0:
            raise ArithmeticError("Invalid orientation")
        throughput = h*(data["average"][i]@P+W)
        err = np.vstack([P, P-R, W-T])
        ref = np.vstack([zero, R, T])
        gram = data["gram"][i]
        gram_e, gram_b = err.T@gram@err, ref.T@gram@ref
        L0 = np.linalg.inv(np.linalg.cholesky(gram_b))
        E = np.sqrt(np.linalg.eigvalsh(L0@gram_e@L0.T)[-1])
        core = C-goal[d]
        J = np.sqrt(np.linalg.eigvalsh(core.T@core)[-1])
        u = .5*complex(C.trace(), C[1, 0]-C[0, 1])
        b = abs(.5*complex(C[0, 0]-C[1, 1], C[0, 1]+C[1, 0]))
        gain = np.sqrt((abs(u)-b)*(abs(u)+b))
        target = complex(*goal[d][:, 0])
        F = (abs(np.angle(u/target, deg=True)) if d.endswith("rot")
             else abs(gain-abs(target)) if d.endswith("conc") else E)
        yield (d, v, m), dict(E=E, J=J, L=np.hypot(E, J), F=F, b=b, gain=gain,
                              angle_deg=np.angle(u, deg=True), dP_Pa=MU*Q/(PITCH**3*throughput[0, 0]),
                              **dict(zip(("Cxx", "Cxy", "Cyx", "Cyy"), C.ravel(), strict=True)))


def errors(data, dest=DATA):
    with np.load(DATA/"bridge_observations.npz") as archive:
        goal = {d: archive[d+"__goal"] for d in LOCK}
    ref = {(q["device"], q["variant"], int(q["mesh"])): q for q in read(dest/"reserve_critical.csv")}
    results = []
    for name, metrics in reconstruct(data, goal):
        row = ref.pop(name)
        results.append(max(abs(x-float(row[k])) for k, x in metrics.items()))
    if ref or len(results) != 108 or not (np.isfinite(results).all() and max(results) < 1.e-10):
        raise ArithmeticError("Independent reconstruction failed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    raw = witness(args.base.resolve())
    print("max absolute reconstruction error", max(errors(raw)))
    np.savez_compressed(DATA/"reserve_critical_moments.npz", **raw)
