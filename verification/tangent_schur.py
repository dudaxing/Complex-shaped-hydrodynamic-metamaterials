"""Frechet derivatives of true R6 tile replacements on small open patches.

No device solve. The default replay uses compact archived tile blocks. Optional
rebuilding takes a read-only copy of the pinned V6 geometry module as input.
"""
import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from scipy.linalg import cholesky, eigvalsh, lu_factor, lu_solve, null_space, solve_triangular

from . import grid_residual as gr
from . import port_operator as op
from .limit_wall import Wall, uniform
from .neighbor_fields import geometry_id, norms, observation

DATA = Path(__file__).resolve().parent/"data"
BLOCKS = DATA/"tangent_schur.npz"
RESULTS = DATA/"tangent_schur.json"
MICRO_SHA256 = "374fa122a34779fd7904442fbb9c10ce276efea44b59532a2ec2c4f2c69ffd07"
MESHES = (20, 25, 30)
ORDER = 6
STEPS = (1.e-2, 1.e-3, 1.e-4, 1.e-5)
FRACTIONS = (1./16, 1./8, 1./4, 1./2, 1.)
OUT = np.zeros((3, 3), dtype=bool)
OUT[::2, ::2] = True
CORE = np.zeros_like(OUT)
CORE[1, 1] = True


def samples():
    """Select deterministic 3x3 windows by geometry only."""
    report = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))
    out, unique = {}, {-1}
    with np.load(DATA/"limit_layouts.npz", allow_pickle=False) as f:
        ids, kind, params = (f[k] for k in ("ids", "shape_id", "params"))
        if not np.all(np.diff(ids) > 0):
            raise ValueError("catalog indices must be sorted")
        for name, case in report["cases"].items():
            ref, alt = case["stages"]["early"]["index"][:2]
            shell = f[name+"_shell"]
            layouts = np.full((2, 50, 50), -1, dtype=int)
            for row, rank in zip(layouts, (ref, alt), strict=True):
                row[shell] = f[name][rank]
                sid, p = uniform()
                ii = np.searchsorted(ids, row[shell])
                np.testing.assert_array_equal(ids[ii], row[shell])
                sid[shell], p[shell] = kind[ii], params[ii]
                if geometry_id(sid, p) != case["keys"][rank]:
                    raise ValueError("wrong geometry")
            changed = layouts[0] != layouts[1]
            count = np.lib.stride_tricks.sliding_window_view(changed, (3, 3)).sum(axis=(2, 3))
            eligible = np.argwhere(changed[1:-1, 1:-1] & (count >= 2))+1
            i, j = eligible[len(eligible)//2]
            view = layouts[:, i-1:i+2, j-1:j+2]
            a, b = view.reshape(2, 9)
            out[name] = dict(center=[int(i), int(j)], rank=alt, goal=case["goal"],
                             anchor=a.tolist(), window=b.tolist(), changed=int((a != b).sum()))
            unique.update(view.ravel())
    key = np.array(sorted(unique))
    ii = np.searchsorted(ids, key)
    k, p = kind[ii], params[ii]
    k[0], p[0] = 0, uniform(1)[1][0, 0]
    return out, key, k, p


def rebuild(micro_file):
    """Run op._block on 3x3 patch tile types only. No Git or scratch files."""
    if hashlib.sha256(micro_file.read_bytes()).hexdigest() != MICRO_SHA256:
        raise ValueError("expected unmodified V6 study_v6_tomas_micro.py")
    spec = importlib.util.spec_from_file_location("verification._pinned_micro", micro_file)
    micro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(micro)
    wall = Wall(micro)
    _, ids, kinds, params = samples()
    saved = dict(ids=ids, kinds=kinds, params=params, micro_sha256=MICRO_SHA256)
    for m in MESHES:
        tile = [op._block(wall, int(k), p, m, ORDER) for k, p in zip(kinds, params, strict=True)]
        S, F, H, flags, asym = map(np.stack, zip(*tile))
        i, j = np.triu_indices(len(S[0]))
        saved.update({f"{m}_{key}": v for key, v in
                      zip(("S", "F", "H", "flags", "asym"), (S[:, i, j], F, H, flags, asym))})
    np.savez_compressed(BLOCKS, **saved)


def load_blocks(m, ids, kinds, params):
    with np.load(BLOCKS, allow_pickle=False) as f:
        for label, values in zip(("ids", "kinds", "params", "micro_sha256"),
                                 (ids, kinds, params, MICRO_SHA256), strict=True):
            np.testing.assert_array_equal(f[label], values)
        flat, F, H, flags, asym = (f[f"{m}_{k}"] for k in ("S", "F", "H", "flags", "asym"))
    S = np.empty((len(F), F.shape[1], F.shape[1]))
    i, j = np.triu_indices(F.shape[1])
    S[:, i, j] = flat
    S[:, j, i] = flat
    if flags.any() or np.max(asym) >= 1.e-8:
        raise ValueError("unexpected tile correction or asymmetry")
    return dict(zip(ids, zip(S, F, H, flags, asym), strict=True))


def boundary_load(m, r=ORDER):
    """Normal trace moments for open tiles after eliminating affine pressure."""
    normal = op._basis(m, r)[0]
    j = np.arange(m)
    a, b = np.full(m, .5), np.full(m, m-.5)
    rhs = np.column_stack((np.r_[a, b, -j, j], np.r_[-j, j, a, b]))/(m*m)
    return normal.T @ rhs


def norm(x):
    return float(np.linalg.norm(x))


def field_norm(z):
    return float(np.hypot(np.linalg.norm(z[:-2], 2), np.linalg.norm(z[-2:], 2)))


def loss(z, target):
    return norms(z, target)["L"]


def loss_gradient(z, target):
    """Return dL/dZ in Frobenius pairing. Reject a nonzero tied top singular value."""
    L = loss(z, target)
    if L <= 1.e-13:
        raise ValueError("zero loss has no unique gradient")
    out, gaps = [], []
    for w in (z[:-2], z[-2:]-target):
        lam, v = np.linalg.eigh(w.T @ w)
        gap = float(lam[1]-lam[0])
        if gap <= 1.e-10*lam[1] and lam[1] > 0.:
            raise ValueError("multiple leading singular value")
        out.append((w @ v[:, 1:]) @ v[:, 1:].T/L)
        gaps.append(gap)
    return np.vstack(out), gaps


@dataclass
class System:
    A: np.ndarray
    F: np.ndarray
    C: np.ndarray  # row-major vectorization of both load columns
    H: np.ndarray

    def plus(self, other, scale=1.):
        return System(*(getattr(self, k)+scale*getattr(other, k) for k in ("A", "F", "C", "H")))

    def apply(self, x):
        return (self.C @ x.ravel()).reshape(-1, 2)

    def evaluate(self):
        return self.H+self.apply(lu_solve(lu_factor(self.A), self.F))


def assemble(tiles, bg, m):
    """Normalize the observation once per grid, with fixed background."""
    A, F, raw, h = gr._assemble(tiles, ORDER)
    # Pressure couples to constant normal traces with coefficients +/-sqrt(m).
    # Scale the nine multipliers and remove insignificant null-row noise.
    A[-9:, :] /= np.sqrt(m)
    A[:, -9:] /= np.sqrt(m)
    np.testing.assert_allclose(A[-9:], np.rint(A[-9:]), atol=5.e-13, rtol=0.)
    np.testing.assert_allclose(F[-9:], 0., atol=5.e-13)
    np.testing.assert_allclose(raw[:, -9:], 0., atol=5.e-13)
    A[-9:] = np.rint(A[-9:])
    A[:, -9:] = A[-9:].T
    F[-9:] = raw[:, -9:] = 0.
    b = bg[OUT].reshape(-1, 2)
    lam, v = np.linalg.eigh(b.T @ b)
    if lam[0] <= 0.:
        raise ValueError("rank deficient outer background")
    w, c = (v/np.sqrt(lam)) @ v.T, np.linalg.inv(bg[1, 1])
    rows = raw.reshape(3, 3, 2, -1)
    C = np.vstack([np.kron(rows[OUT].reshape(8, -1), w.T), np.kron(rows[1, 1], c.T)])
    H = observation(h.reshape(3, 3, 2, 2), bg, CORE, OUT)
    return System(A, F, C, H)


def derivative(base, d, goal):
    """Joint first derivative and adjoint split at the given base."""
    factor = lu_factor(base.A)
    y = lu_solve(factor, base.F)
    z = base.H+base.apply(y)
    rhs = d.F-d.A @ y
    dy = lu_solve(factor, rhs)
    dz = d.H+d.apply(y)+base.apply(dy)
    half_d2 = d.apply(dy)-base.apply(lu_solve(factor, d.A @ dy))
    grad, gaps = loss_gradient(z, goal)
    bar = lu_solve(factor, (base.C.T @ grad.ravel()).reshape(y.shape), trans=1)
    split = dict(A=float(-np.sum(bar*(d.A @ y))), F=float(np.sum(bar*d.F)),
                 C=float(np.sum(grad*d.apply(y))), H=float(np.sum(grad*d.H)))
    dl = float(np.sum(grad*dz))
    if abs(dl-sum(split.values())) > 1.e-10*(1.+abs(dl)):
        raise ArithmeticError("adjoint failed")
    return y, dy, z, dz, half_d2, dl, split, gaps


def reduced(base, d, y):
    """Constrained coercivity, exact remainder and a no-trial-solve bound."""
    if (np.any(d.A[-9:]) or np.any(d.F[-9:]) or np.any(d.C[:, -18:])):
        raise ValueError("inconsistent multiplier constraints")
    U = null_space(base.A[-9:, :-9])
    L = cholesky(U.T @ base.A[:-9, :-9] @ U, lower=True)
    T = np.vstack((solve_triangular(L, U.T, lower=True).T, np.zeros((9, len(L)))))
    G = T.T @ d.A @ T
    G = .5*(G+G.T)
    ell = eigvalsh(G)
    if ell[0] <= -1.:
        raise ValueError("endpoint loses coercivity")
    b = T.T @ (d.F-d.A @ y)
    V = np.kron(T, np.eye(2))
    rem = d.C @ V-(base.C @ V) @ np.kron(G, np.eye(2))
    amp = float(np.linalg.norm(rem, 2))*norm(b)
    end = (rem @ lu_solve(lu_factor(np.eye(len(G))+G), b).ravel()).reshape(-1, 2)
    return dict(min_eig=float(ell[0]), max_eig=float(ell[-1]), amp=amp), end


def radius(meta, t):
    if not 0. <= t <= 1.:
        raise ValueError("bound applies only on the segment")
    return t*t*meta["amp"]/(1.+t*meta["min_eig"])


def replacement(base, end, goal):
    d = end.plus(base, -1.)
    y, dy, z, dz, d2, dl, split, gaps = derivative(base, d, goal)
    meta, remainder = reduced(base, d, y)
    points = {}
    for h in STEPS:
        a, b = base.plus(d, -h).evaluate(), base.plus(d, h).evaluate()
        points[-h], points[h] = a, b
    for t in FRACTIONS:
        points[t] = base.plus(d, t).evaluate()
    np.testing.assert_allclose(points[1.], z+dz+remainder, rtol=1.e-9, atol=2.e-11)
    record = dict(stability=meta, adjoint=split, gaps=gaps, adjoint_error=abs(dl-sum(split.values())),
                  remainder_check=norm(points[1.]-z-dz-remainder))
    return dict(base=base, d=d, z=z, dz=dz, dl=dl, d2=d2, meta=meta, points=points, record=record)


def jet(two, one, goal, s=.5):
    """Mixed (continuous auxiliary bridge, replacement) derivative at t=0."""
    a = two["base"].plus(one["base"], -1.)
    at = two["d"].plus(one["d"], -1.)
    base = one["base"].plus(a, s)
    t = one["d"].plus(at, s)
    fac = lu_factor(base.A)
    x = lu_solve(fac, base.F)
    xs = lu_solve(fac, a.F-a.A @ x)
    xt = lu_solve(fac, t.F-t.A @ x)
    xst = lu_solve(fac, at.F-at.A @ x-a.A @ xt-t.A @ xs)
    z = base.H+base.apply(x)
    zs = a.H+a.apply(x)+base.apply(xs)
    zt = t.H+t.apply(x)+base.apply(xt)
    zst = at.H+at.apply(x)+a.apply(xt)+t.apply(xs)+base.apply(xst)
    grad, gaps = loss_gradient(z, goal)
    dl_s, L = np.sum(grad*zs), loss(z, goal)
    out = []
    for w, dw, gap in zip((z[:-2], z[-2:]-goal), (zs[:-2], zs[-2:]), gaps, strict=True):
        if gap <= 0.:
            raise ValueError("mixed loss derivative needs two simple eigenvalues")
        _, v = np.linalg.eigh(w.T @ w)
        p, q = v[:, :1], v[:, 1:]
        dq = p @ (p.T @ (w.T @ dw+dw.T @ w) @ q)/gap
        out.append((dw @ q @ q.T+w @ (dq @ q.T+q @ dq.T))/L)
    gs = np.vstack(out)-grad*dl_s/L
    lst = np.sum(gs*zt)+np.sum(grad*zst)
    checks = []
    for h in STEPS[:3]:
        zfd, lfd = np.zeros_like(z), 0.
        for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            u = base.plus(a, i*h).plus(t, j*h).plus(at, i*j*h*h).evaluate()
            zfd += i*j*u
            lfd += i*j*loss(u, goal)
        checks.append(dict(h=h, Z=norm(zst-zfd/(4*h*h)), L=abs(float(lst-lfd/(4*h*h)))))
    return dict(bridge=checks, bridge_dZ=norm(zst), bridge_dL=float(lst))


def assess(x, goal, ref=None):
    """Fixed-grid result, or the grid-dependent change relative to ref."""
    direct = ref is None
    z = x["z"]
    dz = x["dz"] if direct else x["dz"]-ref["dz"]
    d2 = x["d2"] if direct else x["d2"]-ref["d2"]
    dl = x["dl"] if direct else x["dl"]-ref["dl"]
    grad, _ = loss_gradient(z, goal)
    # Calibrated field is Z_m(t) - [Z_20(t)-Z_20(0)], with baseline Z_m(0).
    calibrated = float(np.sum(grad*dz))

    def at(t):
        p = x["points"][t]
        change = loss(p, goal)-loss(z, goal)
        if direct:
            return p, change
        return p-(ref["points"][t]-ref["z"]), change-(loss(ref["points"][t], goal)-loss(ref["z"], goal))

    fd = []
    for h in STEPS:
        a, p = at(h)
        b, q = at(-h)
        fd.append(dict(h=h, Z=norm((a-b)/(2*h)-dz), L=abs((p-q)/(2*h)-dl),
                       calibrated=abs((loss(a, goal)-loss(b, goal))/(2*h)-calibrated)))
    fractions = []
    for t in FRACTIONS:
        actual, delta = at(t)
        pred = z+t*dz
        err = field_norm(actual-pred)
        upper = radius(x["meta"], t)+(0. if direct else radius(ref["meta"], t))
        loss_bound = upper+abs(loss(pred, goal)-loss(z, goal)-t*calibrated)
        if err > upper+1.e-10 or abs(loss(actual, goal)-loss(z, goal)-t*calibrated) > loss_bound+1.e-10:
            raise ArithmeticError("field or calibrated loss outside envelope")
        def nonlinear(q):
            return abs(loss(q["z"]+t*q["dz"], goal)-loss(q["z"], goal)-t*q["dl"])
        dl_bound = upper+nonlinear(x)+(0. if direct else nonlinear(ref))
        if abs(delta-t*dl) > dl_bound+1.e-10:
            raise ArithmeticError("loss difference outside envelope")
        fractions.append(dict(t=t, Z=field_norm(actual-z), err_Z=err, err_Z2=field_norm(actual-pred-t*t*d2),
                              bound_Z=upper, change_L=delta, err_L=abs(delta-t*dl), bound_L=dl_bound,
                              change_cal=loss(actual, goal)-loss(z, goal),
                              err_cal=abs(loss(actual, goal)-loss(z, goal)-t*calibrated),
                              bound_cal=loss_bound, change_field_first=loss(pred, goal)-loss(z, goal)))
    record = dict(dZ=field_norm(dz), dL=dl, d_cal=calibrated, L0=loss(z, goal), fd=fd, fractions=fractions)
    if direct:
        record.update(x["record"])
    else:
        record.update(jet(x, ref, goal))
    return record


def prepare(tiles, ids, bg, m):
    blocks = [tiles[k] for k in ids]
    system = assemble(blocks, bg, m)
    independent = op._global(blocks, 3, ORDER)[0]
    expected = observation(independent, bg, CORE, OUT)
    mismatch = norm(system.evaluate()-expected)
    if mismatch > 1.e-10:
        raise ArithmeticError("normalization, constraint or assembly mismatch")
    return system, mismatch


def benchmark():
    panel, ids, kinds, params = samples()
    archive = {m: load_blocks(m, ids, kinds, params) for m in MESHES}
    bg = {m: op._global([tiles[-1]]*9, 3, ORDER)[0] for m, tiles in archive.items()}
    identities = {}
    for m, rows in archive.items():
        exact = boundary_load(m)
        identities[str(m)] = dict(max_load=max(norm(x[1]-exact) for x in rows.values()),
                                  max_base=max(norm(x[2]) for x in rows.values()),
                                  max_asymmetry=max(float(x[4]) for x in rows.values()))
    direct, mixed = {}, {}
    for name, case in panel.items():
        goal = np.asarray(case["goal"])
        anchor = np.asarray(case["anchor"])
        window = np.asarray(case["window"])
        single = anchor.copy()
        single[4] = window[4]
        start = {m: prepare(tiles, anchor, bg[m], m) for m, tiles in archive.items()}
        for action, idx in (("single", single), ("window", window)):
            ref = None
            for m in MESHES:
                base, err0 = start[m]
                endpoint, err1 = prepare(archive[m], idx, bg[m], m)
                x = replacement(base, endpoint, goal)
                tag = f"{name}_{action}_{m}"
                direct[tag] = dict(**assess(x, goal), assembly=max(err0, err1))
                if m == 20:
                    ref = x
                else:
                    mixed[tag] = assess(x, goal, ref)
    return dict(meshes=MESHES, r=ORDER, shapes=np.bincount(kinds).tolist(), examples=panel,
                micro_sha256=MICRO_SHA256, identities=identities, direct=direct, mixed=mixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, metavar="V6_MICRO_PY")
    args = parser.parse_args()
    if args.rebuild is not None:
        rebuild(args.rebuild)
    data = benchmark()
    RESULTS.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(len(data["direct"]), "fixed-grid and", len(data["mixed"]), "mixed cases")


if __name__ == "__main__":
    main()
