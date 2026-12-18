"""Audit the mixed-coordinate conservation rule on fixed port6 map parameters.

Only local target tensors are evaluated. No catalogue matching, search, or device
solves. Run with python -B -m verification.check_band_conserve.
"""
import json
from pathlib import Path

import numpy as np

from reproduction.geometry import device_region_masks, get_device_boundaries, unit_centroids_mm
from .band_conserve import balance, corrected, groups
from .band_laminate import mixed
from .band_rule import FACE_COST, QUAD, average
from .lattice_coupling import matrices
from .port_maps import kfunc

DATA = Path(__file__).resolve().parent / "data"
DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
I = np.array([1., 0., 1.])
D = np.array([1., 2., 1.])


def objective(z, t, rho):
    return float(np.sum(D*((z-t)**2+rho[:, None]*(z-I)**2))/2.)


def kkt(t, rho):
    """Independent equality-only solve via a dense saddle system for one group."""
    n = len(t)
    M = np.ones((n+1, n+1))
    M[:n, :n] = np.diag(1.+rho)
    M[-1, -1] = 0.
    rhs = np.vstack([t+rho[:, None]*I, t.sum(axis=0)])
    return np.linalg.solve(M, rhs)[:-1]


def reference(t, g, rho):
    """Compute full KKT steps, then intersect each line with the diagonal floors."""
    raw = np.empty_like(t)
    alpha = np.ones(g.max()+1)
    for j in range(len(alpha)):
        indices = np.flatnonzero(g == j)
        raw[indices] = kkt(t[indices], rho[indices])
        for i in indices:
            for d in (0, 2):
                if raw[i, d] < t[i, d]/2:
                    alpha[j] = min(alpha[j], t[i, d]/(2*(t[i, d]-raw[i, d])))
    return raw, alpha, t+alpha[g, None]*(raw-t)


def floor_example():
    """Exact bounded optimum for the two-cell example, unconstrained shear."""
    t = np.array([[.2, 1., .2], [.1, 0., .1]])
    rho = np.array([.25, 0.])
    raw = kkt(t, rho)
    guarded, step = balance(t, np.zeros(2, int), rho)
    bounded = np.array([[.25, 8/9, .25], [.05, 1/9, .05]])
    points = dict(initial=t, equality=raw, guarded=guarded, bounded=bounded)
    return dict(alpha=float(step[0]), rho=rho.tolist(),
                points={name: z.tolist() for name, z in points.items()},
                costs={name: objective(z, t, rho) for name, z in points.items()})


def _count(mask):
    """No wrap across the domain. A shared Cartesian face counts once."""
    a = np.pad(mask.astype(int), 1)
    return a[:-2, 1:-1]+a[2:, 1:-1]+a[1:-1, :-2]+a[1:-1, 2:]


def _normal(dev, edge, p):
    """Physical outward normal from a centered difference of the boundary curve."""
    angle = np.arctan2(p[:, 1], p[:, 0])
    r = get_device_boundaries(dev)[edge]

    def curve(a):
        return r(a)[:, None]*np.stack((np.cos(a), np.sin(a)), axis=-1)
    tangent = curve(angle+1.e-5)-curve(angle-1.e-5)
    normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=1)
    return normal/np.linalg.norm(normal, axis=1, keepdims=True)


def geometry(dev):
    X, Y = unit_centroids_mm()
    i, j = np.indices(X.shape)
    np.testing.assert_allclose(X, (-1960+80*i)*.001, rtol=0., atol=1.e-14)
    np.testing.assert_allclose(Y, (-1960+80*j)*.001, rtol=0., atol=1.e-14)
    coords = np.stack([X, Y], axis=-1)
    core, shell, outer = device_region_masks(X, Y, dev)
    first = [shell & (_count(s) > 0) for s in (core, outer)]
    taken = first[0] | first[1]
    result = {}
    for edge, (use, g, normal, rho, distance) in enumerate(groups(dev)):
        side = (core, outer)[edge]
        f = first[edge]
        # Two steps in the full grid, including paths through nonshell vertices.
        reached = side | (_count(side) > 0)
        admissible = shell & ~taken & (_count(reached) > 0) & ~reached
        z, p = coords[admissible], coords[f]
        pos = use & ~f
        if np.any(pos & ~admissible):
            raise ValueError("partner not at Manhattan depth two")
        taken |= pos
        np.testing.assert_array_equal(use, f | pos)
        is_first = f[use]
        np.testing.assert_array_equal(rho, _count(side)[use]*FACE_COST)
        np.testing.assert_array_equal(np.bincount(g[~is_first]), np.ones(pos.sum(), int))
        gp = np.empty((pos.sum(), 2))
        gp[g[~is_first]] = coords[pos]
        q = gp[g[is_first]]
        n0 = _normal(dev, edge, p)
        check = _normal(dev, edge, gp)[g]
        np.testing.assert_allclose(check, normal, rtol=0., atol=2.e-9)
        # Independently score candidates in physical coordinates, allowing
        # roundoff-scale geometric ties at exact reflection symmetries.
        v = (q-p)/.08
        all_v = (z[None]-p[:, None])/.08
        lengths = np.linalg.norm(v, axis=-1)
        lengths_all = np.linalg.norm(all_v, axis=-1)
        np.testing.assert_allclose(distance, lengths, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(lengths, lengths_all.min(axis=1), atol=1.e-12, rtol=0.)
        sign = 1-2*edge
        proj = sign*np.sum(v*n0, axis=1)
        near = abs(lengths_all-lengths[:, None]) < 1.e-12
        all_proj = sign*np.sum(all_v*n0[:, None], axis=-1)
        best = np.max(np.where(near, all_proj, -np.inf), axis=1)
        np.testing.assert_allclose(proj, best, rtol=0., atol=2.e-9)
        ties = near & (abs(all_proj-best[:, None]) < 2.e-9)
        common = normal[is_first]
        cos = sign*np.sum(v*common, axis=1)/lengths
        shift = np.rad2deg(np.arccos(np.sum(n0*common, axis=1).clip(-1, 1)))
        counts = np.bincount(g)
        sizes = {str(k): int((counts == k).sum()) for k in np.unique(counts)}
        result[("inner", "outer")[edge]] = dict(
            first=int(f.sum()), available=int(admissible.sum()), partners=int(pos.sum()),
            sizes=sizes, max_distance_um=float(lengths.max()*80.),
            beyond_one=int(np.sum(lengths > 1.+1.e-12)),
            projection_ties=int(np.sum(ties.sum(axis=1) > 1)),
            min_cos_first=float(np.min(proj/lengths)), min_cos_common=float(cos.min()),
            max_normal_shift_deg=float(shift.max()))
    if np.any(groups(dev)[0][0] & groups(dev)[1][0]):
        raise ValueError("inner and outer groups overlap")
    return result


def _group_sum(delta, g):
    mass = np.zeros((g.max()+1, 3))
    np.add.at(mass, g, delta)
    return mass


def _compact(K, n):
    T = mixed(K, n)
    return np.stack((T[..., 0, 0], T[..., 1, 0], T[..., 1, 1]), axis=-1)


def target(dev, x):
    """Check corrected() before matching, including its sampling and frame choices."""
    X, Y = unit_centroids_mm()
    base = kfunc(None, dev, x)
    K = matrices(*corrected(None, dev, x)(X, Y))
    untouched = np.ones(X.shape, bool)
    result = {}
    for edge, (use, g, n, rho, _) in enumerate(groups(dev)):
        untouched[use] = False
        t = average(base, X, Y, use, n, QUAD)
        z, alpha = balance(t, g, rho)
        raw, expected_alpha, expected = reference(t, g, rho)
        np.testing.assert_allclose(alpha, expected_alpha, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(z, expected, atol=1.e-12, rtol=0.)
        real = _compact(K[use], n)
        np.testing.assert_allclose(real, z, rtol=1.e-11, atol=1.e-12)
        # Reconstruct every subcell midpoint independently in mm.
        d = .08*((np.arange(QUAD)+.5)/QUAD-.5)
        sample = matrices(*base(X[use, None, None]+d[None, :, None],
                                Y[use, None, None]+d[None, None, :]))
        ref = _compact(sample, n[:, None, None]).mean(axis=(1, 2))
        np.testing.assert_allclose(ref, t, rtol=1.e-11, atol=1.e-12)
        shift = _group_sum(real-ref, g)
        np.testing.assert_allclose(shift, 0., atol=1.e-10, rtol=0.)
        initial, final = objective(t, t, rho), objective(z, t, rho)
        curvature = ((1.+rho[:, None])*D*(raw-t)**2).sum(axis=1)
        predicted = np.dot(alpha[g]*(1.-alpha[g]/2.), curvature)
        np.testing.assert_allclose(initial-final, predicted, rtol=1.e-11, atol=1.e-12)
        # A change of coordinate convention need not conserve group responses.
        own = _normal(dev, edge, np.stack((X[use], Y[use]), axis=1))
        own_target = _compact(sample, own[:, None, None]).mean(axis=(1, 2))
        frame_drift = _group_sum(_compact(K[use], own)-own_target, g)
        result[("inner", "outer")[edge]] = dict(
            groups=len(alpha), limited=int((alpha < 1.-1.e-12).sum()), min_step=float(alpha.min()),
            min_diag_ratio=float(np.min(z[:, [0, 2]]/t[:, [0, 2]])),
            kkt_ray_error=float(np.max(abs(z-expected))),
            max_group_error=float(np.max(abs(shift))),
            max_own_frame_error=float(np.max(abs(frame_drift))),
            initial_cost=initial, final_cost=final)
    np.testing.assert_array_equal(K[untouched], matrices(*base(X, Y))[untouched])
    np.testing.assert_allclose(np.linalg.det(K), 1., atol=1.e-10, rtol=0.)
    if np.min(np.linalg.eigvalsh(K)) <= 0.:
        raise ValueError("loss of positive definiteness")
    return result


def check():
    source = json.loads((DATA/"port_mfdco_results.json").read_text(encoding="utf8"))
    out = dict(geometry={}, fixed_port6={}, example=floor_example(), q=QUAD, penalty=FACE_COST)
    for dev in DEVICES:
        out["geometry"][dev] = geometry(dev)
        for arm in ("free", "matched"):
            name = f"{dev}_{arm}"
            case = source["cases"][name]
            ix = case["validation"]["selected"]["port6"]
            row = case["search"]["rows"][ix]
            out["fixed_port6"][name] = dict(index=ix, key=row["key"], **target(dev, row["x"]))
    return out


if __name__ == "__main__":
    path = DATA/"band_conserve_checks.json"
    path.write_text(json.dumps(check(), allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(path)
