"""An exact two-state adjoint split for the finite change in six-mode loss."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_cdt
from scipy import sparse

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .neighbor_fields import (DATA, archived_workflow, geometry_id, masks, norms,
                              observation, target)
from .port_operator import _block, _indices, solve
from .replay_neighbors import recover
from .study_lattice_mfdco import dump


def secant(u, v):
    """A symmetric discrete gradient of ||u||_2^2 for two-column real matrices."""
    a, b = u.T@u, v.T@v
    def traceless(x):
        return np.array([(x[0, 0]-x[1, 1])/2., x[0, 1]])
    x, y = traceless(a), traceless(b)
    den = np.linalg.norm(x)+np.linalg.norm(y)
    s, t = (x+y)/den if den else (0., 0.)
    p = .5*np.array([[1.+s, t], [t, 1.-s]])
    return (v+u)@p


def pullback(u, v, bg, mask, goal):
    """Return cell weights for exterior and core squared errors, stacked as 2 RHS each."""
    core, _, outer = mask
    w = secant(u[:-2], v[:-2])
    c = secant(u[-2:]-goal, v[-2:]-goal)
    b = bg[outer].reshape(-1, 2)
    eig, vec = np.linalg.eigh(b.T@b)
    G = np.zeros(bg.shape[:3]+(4,))
    G[outer, :, :2] = (w@((vec/np.sqrt(eig))@vec.T)).reshape(-1, 2, 2)
    G[core, :, 2:] = (c@np.linalg.inv(bg[core].mean(axis=0)).T)/core.sum()
    return G.reshape(-1, 2, 4)


def solve_symmetric(upper, f):
    import pypardiso
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    try:
        u = solver.solve(upper, np.asfortranarray(f))
    finally:
        solver.free_memory(everything=True)
    res = upper@u+upper.T@u-upper.diagonal()[:, None]*u-f
    if np.linalg.norm(res) > 1.e-7*np.linalg.norm(f):
        raise ArithmeticError("inaccurate augmented interface solve")
    return u


def scatter(ids, values, dim):
    answer = np.zeros((dim, values.shape[-1]))
    np.add.at(answer, ids, values)
    return answer


def state(micro, layout, cache):
    sid, params = layout
    n, m, r = 50, 20, 6
    items = []
    for ij in np.ndindex(n, n):
        k, p = int(sid[ij]), params[ij]
        key = (m, r, k, p.tobytes())
        if key not in cache:
            cache[key] = _block(micro, k, p, m, r)
        items.append(cache[key])
    s, d, h = [np.stack([row[j] for row in items]) for j in range(3)]
    ids, i, j, size = _indices(n, r)
    # Use precisely the local entries kept by the production assembly.
    local = np.zeros_like(s)
    local[:, i, j] = local[:, j, i] = s[:, i, j]
    a, b = ids[:, i], ids[:, j]
    upper = sparse.coo_matrix((s[:, i, j].ravel(), (np.minimum(a, b).ravel(),
                              np.maximum(a, b).ravel())), shape=(size, size)).tocsr()
    y = solve_symmetric(upper, scatter(ids, d, size))[ids]
    q = h+d.transpose(0, 2, 1)@y
    return upper, local, d, h, y, q.reshape(n, n, 2, 2)


def attribute(old, new, gradient):
    """Separate changes by their source tile, including downstream interactions."""
    _, s0, d0, h0, y0, _ = old
    upper, s1, d1, h1, _, _ = new
    ids = _indices(50, 6)[0]
    adj = solve_symmetric(upper, scatter(ids, d1@gradient, upper.shape[0]))[ids]
    local = h1-h0+(d1-d0).transpose(0, 2, 1)@y0
    rhs = d1-d0-(s1-s0)@y0
    values = []
    for a in (slice(0, 2), slice(2, 4)):
        values.append((gradient[:, :, a]*local).sum(axis=(1, 2))
                      +(adj[:, :, a]*rhs).sum(axis=(1, 2)))
    return np.stack([*values, values[0]+values[1]], axis=-1).reshape(50, 50, 3)


def regions(dev):
    x, y = unit_centroids_mm()
    core, shell, out = device_region_masks(x, y, dev)
    a, b = [distance_transform_cdt(~m, metric="taxicab") for m in (core, out)]
    return dict(inner1=shell & (a == 1), inner2=shell & (a == 2) & (b > 1),
                central=shell & (a > 2) & (b > 2), outer2=shell & (b == 2) & (a > 2),
                outer1=shell & (b == 1))


def main():
    dev = "comp_cloak"
    with TemporaryDirectory() as work:
        micro, _, cap = archived_workflow(Path(work))
        cases = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"]
        cache = {}
        p0 = np.zeros((50, 50, 9))
        p0[..., :2] = .56
        bg, _ = solve(micro, np.zeros((50, 50), int), p0, 20, 6, cache)
        mask = masks(cap, dev)
        g = target(cap, dev)
        states, predictions, keys = [], [], []
        with np.load(DATA/"port_mfdco_layouts.npz") as geo, np.load(DATA/"port_mfdco_fields.npz") as ar:
            for name in (dev+"_free", dev+"_matched"):
                k = cases[name]["validation"]["selected"]["port6"]
                layout = recover(geo, name, k)
                key = geometry_id(*layout)
                assert cases[name]["search"]["rows"][k]["key"] == key
                keys.append(key)
                st = state(micro, layout, cache)
                states.append(st)
                z = observation(st[-1], bg, mask[0], mask[2])
                np.testing.assert_allclose(z, ar[name+"_Z6"][k], atol=1.e-10)
                if not predictions:
                    offset = ar[name+"_H"][k]-z
                predictions.append(z+offset)
        grad = pullback(*predictions, bg, mask, g)
        forward = attribute(states[0], states[1], grad)
        reverse = -attribute(states[1], states[0], grad)
        scores = [norms(z, g) for z in predictions]
        diff = np.array([scores[1][k]**2-scores[0][k]**2 for k in ("E", "J", "L")])
        groups = regions(dev)
        np.testing.assert_array_equal(sum(g.astype(int) for g in groups.values()), mask[1])
        result = dict(keys=keys, scores=scores, delta=diff.tolist(), order=["E2", "J2", "L2"])
        for name, field in [("forward", forward), ("reverse", reverse),
                            ("symmetric", .5*(forward+reverse))]:
            err = float(abs(field.sum((0, 1))-diff).max())
            assert err < 1.e-10
            result[name] = dict(max_abs_error=err, groups={k: dict(
                    cells=int(m.sum()), net=field[m].sum(0).tolist(),
                    absolute=np.abs(field[m]).sum(0).tolist()) for k, m in groups.items()})
        print(result["symmetric"], flush=True)
        np.savez_compressed(DATA/"band_adjoint.npz", forward=forward, reverse=reverse, **groups)
        dump(DATA/"band_adjoint.json", result)


if __name__ == "__main__":
    main()
