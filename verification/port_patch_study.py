"""Reproduce reduced Stokes trace checks on open patches and audit their inputs."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import splu

from . import study_v2
from .neighbor_fields import DATA, DEVICES, archived_workflow, geometry_id
from .neighbor_schur import _means, mac, relative
from .neighbor_schur_gap import equal_squares
from .port_operator import _basis, _indices, distances, solve
from .replay_neighbors import recover
from .study_lattice_mfdco import REV

M = 20
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
OUTPUT = DATA/"port_patch_results.json"


def survey(micro):
    """Select three archived windows using geometry and cut status only."""
    with np.load(DATA/"neighbor_mfdco_layouts.npz", allow_pickle=False) as buf:
        a = dict(buf)
    info = json.loads((DATA/"neighbor_mfdco_results.json").read_text(encoding="utf-8"))["devices"]
    report = []
    tags = []
    issues = []
    for key, k, p in zip(a["ids"], a["shape_id"], a["params"]):
        _, flags = distances(micro, int(k), p, M)
        tags.append(flags)
        if any(flags):
            issues.append(dict(id=int(key), kind=int(k), params=p.tolist(), changes=flags))
    tags = np.array(tags)
    candidates = {}
    for dev in DEVICES:
        for stage in range(7):
            sid, p = recover(a, dev, stage)
            sha = geometry_id(sid, p)
            if sha != info[dev]["search"]["rows"][stage]["key"]:
                raise ValueError("archive geometry changed")
            marks = np.zeros((*sid.shape, 3), int)
            marks[a[dev+"_shell"]] = tags[np.searchsorted(a["ids"], a[dev][stage])]
            report.append(dict(device=dev, index=stage, key=sha,
                               altered_cells=int(marks[:, :, :2].any(axis=2).sum()),
                               changed_points=marks.sum(axis=(0, 1)).tolist()))
            windows = np.lib.stride_tricks.sliding_window_view

            def count(x):
                return windows(x, (3, 3)).sum(axis=(-1, -2))

            scores = {"mixed": sum(count(sid == k) > 0 for k in range(6)),
                      "clipped": count(marks[:, :, :2].any(axis=2)),
                      "sealed": count(marks[:, :, 2])}
            for tag, score in scores.items():
                best = int(score.max())
                if tag in candidates and best <= candidates[tag][0]:
                    continue
                i, j = map(int, np.unravel_index(score.argmax(), score.shape))
                candidates[tag] = (best, sid[i:i+3, j:j+3].copy(), p[i:i+3, j:j+3].copy(),
                                   dict(device=dev, index=stage, lower_corner=[i, j], score=best))
    summary = dict(catalog_rows=len(tags), per_kind=np.bincount(a["shape_id"]).tolist(),
                   clipped_rows=int(tags[:, :2].any(axis=1).sum()),
                   sealed_rows=int((tags[:, 2] > 0).sum()), issues=issues, layouts=report)
    return {tag: t[1:] for tag, t in candidates.items()}, summary


def controls():
    """Equal-K square arrays plus a six-family manufactured patch."""
    out = {}
    for tag, arr in equal_squares().items():
        p = np.zeros((2, 2, 9))
        p[..., :3] = np.array(arr)[..., 1:]
        out[tag] = np.zeros((2, 2), int), p, dict(width=.68)
    sid = np.array([[0, 1, 2], [3, 4, 5], [2, 0, 1]])
    p = np.zeros((3, 3, 9))
    p[:, :, :2] = (.69, .32)
    p[:, :, 2] = [[.41, -.26, .63], [-.70, .51, -.32], [.11, .91, -.56]]
    p[1, 0, 3], p[1, 1, 3] = 3.5, .34
    p[1, 2, 3:] = [1., .92, 6., 2., 3., 2.]
    out["six"] = sid, p, dict(synthetic=True)
    return out


def direct(micro, sid, p, m):
    """Monolithic uncondensed solve on exactly the same local wall samples."""
    n = len(sid)
    size = n*m
    shapes = ((size, size), (size+1, size), (size, size+1))
    grids = [np.full(shape, np.inf) for shape in shapes]
    for i, j in np.ndindex(sid.shape):
        local, _ = distances(micro, int(sid[i, j]), p[i, j], m)
        for dest, src in zip(grids, local):
            view = dest[i*m:i*m+src.shape[0], j*m:j*m+src.shape[1]]
            np.minimum(view, src, out=view)
    sys = mac(grids, 1./m, False)
    z = splu(sys.A, diag_pivot_thresh=.01).solve(sys.F)
    error = relative(sys.A@z, sys.F)
    if error > 1.e-8:
        raise ArithmeticError(f"direct residual {error}")
    return _means(sys.fields(z), m), dict(rel_res=error, ndof=len(z))


def original(cap, sid, p, m):
    """Separate the effect of sampling from V2's open-edge stencil and pressure term."""
    n = len(sid)
    sdf = cap.build_assembled_tomas_sdf(sid, p, M_cell=m, L_dom=n)
    with patch.object(study_v2, "N_UNITS", n):
        out = cap.solve_stokes_mac_two_basis(*sdf, mu=1., dP=n, L_dom=n)
    v = np.stack([out[k] for k in ("ux_x", "ux_y", "uy_x", "uy_y")], axis=-1)
    v = v.reshape(n, n, 2, 2)
    # A controlled second solve keeps the same 9-neighbor SDF but uses our
    # symmetric cut-link rule also at exterior normal velocities. Remove
    # components unreachable from the open perimeter, just as in V2.
    h, dp, du, dv = sdf
    sys = mac((dp, du, dv), h, False)
    idx = sys.pressure
    top = idx[idx >= 0].min()
    incidence = sys.A[top:, :top]
    _, label = sp.csgraph.connected_components(incidence@incidence.T, directed=False)
    perimeter = np.r_[idx[0], idx[-1], idx[:, 0], idx[:, -1]]
    outside = np.unique(label[perimeter[perimeter >= 0]-top])
    sealed = ~np.isin(label, outside)
    if np.any(sealed):
        dp = dp.copy()
        dp[np.where(idx >= 0)[0][sealed], np.where(idx >= 0)[1][sealed]] = 0.
        sys = mac((dp, du, dv), h, False)
    z = splu(sys.A, diag_pivot_thresh=.01).solve(sys.F)
    if relative(sys.A@z, sys.F) > 1.e-8:
        raise ArithmeticError("untrimmed reference residual too large")
    plain = _means(sys.fields(z), m)
    inward = np.r_[du[1], du[-2], dv[:, 1], dv[:, -2]]
    return v, float(out["rel_res"]), plain, int((inward < 0).sum())


def _embed(m, r):
    normal = np.arange(4*m).reshape(4, m)[:, :r].ravel()
    bubbles = np.arange(4*(m-1)).reshape(4, m-1)[:, :r-1].ravel()+4*m
    return np.r_[normal, bubbles, np.arange(8*m-4, 8*m+5)]


def _moment(m, r):
    """Geometry-independent normal-velocity moment from discrete incompressibility."""
    z = np.zeros(m)
    t = (np.arange(m)+.5)/m
    xy = np.column_stack((np.r_[z, z+1, t, t], np.r_[t, t, z, z+1]))
    normals = np.repeat([-1., 1., -1., 1.], m)
    return _basis(m, r)[0].T @ ((xy-.5/m)*normals[:, None]/m)


def _trace(blocks, n, r):
    """Recover test traces from independently scattering complete local matrices."""
    ids, _, _, size = _indices(n, r)
    S = np.stack([e[0] for e in blocks])
    ii = np.broadcast_to(ids[:, :, None], S.shape)
    jj = np.broadcast_to(ids[:, None, :], S.shape)
    A = sp.coo_matrix((S.ravel(), (ii.ravel(), jj.ravel())), shape=(size, size)).tocsc()
    F = np.zeros((size, 2))
    np.add.at(F, ids, np.stack([e[1] for e in blocks]))
    return splu(A).solve(F)[ids]


def evaluate(micro, cap, tag, sid, p, source, cache):
    n = len(sid)
    q, diag = direct(micro, sid, p, M)
    raw, raw_res, plain, inward = original(cap, sid, p, M)
    K = q.mean(axis=(0, 1))
    rows = []
    old = np.zeros((2, 2))

    def operators(r):
        return [cache[M, r, int(sid[ij]), p[ij].tobytes()] for ij in np.ndindex(sid.shape)]

    solve(micro, sid, p, M, M, cache)
    full = operators(M)
    S = np.stack([s[0] for s in full])
    traces = _trace(full, n, M)
    for r in ORDERS:
        pred, stats = solve(micro, sid, p, M, r, cache)
        blocks = operators(r)
        keep = _embed(M, r)
        proj = relative(np.stack([s[0] for s in blocks]), S[:, keep, :][:, :, keep])
        moment = _moment(M, r)
        moments = max(relative(s[1], moment) for s in blocks)
        test = _trace(blocks, n, r)
        error = traces.copy()
        error[:, keep] -= test
        diss = (error.transpose(0, 2, 1)@S@error).mean(axis=0)
        k = pred.mean(axis=(0, 1))
        identity = np.linalg.norm((K-k)-diss)/np.linalg.norm(K)
        eig = eigvalsh(K-k, K)
        step = eigvalsh(k-old, K)[0]
        old = k
        if (max(proj, moments, identity) > 1.e-8 or min(eig[0], step) < -1.e-8
                or (r == M and relative(pred, q) > 1.e-8)):
            raise ArithmeticError((tag, r, proj, moments, identity, eig, step))
        rows.append(dict(r=r, K=k.tolist(), field_rel=relative(pred, q), K_rel=relative(k, K),
                         original_field_rel=relative(pred, raw), max_direction_loss=eig[-1],
                         min_direction_loss=eig[0], min_increment=step, projection_rel=proj,
                         moment_rel=moments, energy_identity_rel=identity, diagnostics=stats))
    return dict(name=tag, source=source, sid=sid.tolist(), params=p.tolist(),
                direct=diag, direct_cells=q.tolist(), original_cells=raw.tolist(),
                original_residual=raw_res, preprocessing_rel=relative(q, raw),
                untrimmed_cells=plain.tolist(), sampling_rel=relative(q, plain),
                perimeter_inward_cuts=inward, v2_stencil_rel=relative(plain, raw), rows=rows)


def main():
    with TemporaryDirectory() as folder:
        micro, _, cap = archived_workflow(Path(folder))
        real, audit = survey(micro)
        print("Archive", audit["catalog_rows"], audit["clipped_rows"], audit["sealed_rows"], flush=True)
        studies = []
        cache = {}
        for tag, (sid, p, source) in (controls() | real).items():
            result = evaluate(micro, cap, tag, sid, p, source, cache)
            studies.append(result)
            print(tag, source, result["preprocessing_rel"],
                  [round(r["field_rel"], 6) for r in result["rows"]], flush=True)
    archive = dict(revision=REV, m=M, orders=ORDERS,
                   convention="unit pitch, viscosity and drives, array axes x-y-component-drive",
                   survey=audit, patches=studies)
    OUTPUT.write_text(json.dumps(archive, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
