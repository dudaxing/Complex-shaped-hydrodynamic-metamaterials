"""Separate mode truncation and open-edge constraints on small Stokes patches."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from .neighbor_fields import archived_workflow
from .neighbor_schur import relative
from .port_operator import _indices, solve
from .port_patch_study import M, OUTPUT, direct


def _select(n, m, normal, tangent, edge):
    """Keep face modes by direction, and all corner velocities and pressures."""
    ext_x, ext_y = np.zeros((n+1, n), bool), np.zeros((n, n+1), bool)
    ext_x[[0, -1]] = True
    ext_y[:, [0, -1]] = True
    boundary = np.r_[ext_x.ravel(), ext_y.ravel()][:, None]
    a = np.where(boundary & ("n" in edge), m, normal)
    b = np.where(boundary & ("t" in edge), m, tangent)
    return np.r_[(np.arange(m) < a).ravel(), (np.arange(1, m) < b).ravel(),
                 np.ones(2*(n+1)**2+n*n, bool)]


def _compare(micro, name, sid, params, cache):
    n = len(sid)
    q, _ = direct(micro, sid, params, M)
    k = q.mean(axis=(0, 1))
    solve(micro, sid, params, M, M, cache)
    ops = [cache[M, M, int(sid[ij]), params[ij].tobytes()] for ij in np.ndindex(sid.shape)]
    ids, _, _, size = _indices(n, M)
    S = np.stack([b[0] for b in ops])
    d = np.stack([b[1] for b in ops])
    base = np.stack([b[2] for b in ops])
    ii = np.broadcast_to(ids[:, :, None], S.shape)
    jj = np.broadcast_to(ids[:, None, :], S.shape)
    A = sp.coo_matrix((S.ravel(), (ii.ravel(), jj.ravel())), shape=(size, size)).tocsc()
    F = np.zeros((size, 2))
    np.add.at(F, ids, d)
    rows = {}
    for label, a, b, ext in (("r4", 4, 4, ""), ("normal", 5, 4, ""), ("tangent", 4, 5, ""),
                             ("shift_one", 5, 3, ""), ("shift_two", 6, 2, ""),
                             ("outer_tangent", 4, 4, "t"), ("outer_all", 4, 4, "nt"),
                             ("r5", 5, 5, ""), ("r6", 6, 6, ""), ("full", M, M, "")):
        keep = _select(n, M, a, b, ext)
        sol = np.zeros_like(F)
        sol[keep] = splu(A[keep][:, keep].tocsc()).solve(F[keep])
        v = (base + d.transpose(0, 2, 1)@sol[ids]).reshape(n, n, 2, 2)
        K = v.mean(axis=(0, 1))
        if label in ("r4", "r5", "r6", "full"):
            ref = solve(micro, sid, params, M, a, cache)[0]
            if relative(v, ref) > 1.e-8:
                raise ArithmeticError("projected system differs from the production solve")
        rows[label] = dict(ndof=int(keep.sum()), K=K.tolist(), field_rel=relative(v, q),
                           trace_loss=float(np.trace(k-K)/np.trace(k)))
    return dict(name=name, n=n, K_direct=k.tolist(), rows=rows)


def main():
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    samples = [(p["name"], np.array(p["sid"]), np.array(p["params"])) for p in data["patches"]]
    for n in (2, 6):
        params = np.zeros((n, n, 9))
        params[..., :2] = .56
        samples.append((f"background_{n}", np.zeros((n, n), int), params))
    results, cache = [], {}
    with TemporaryDirectory() as folder:
        micro, _, _ = archived_workflow(Path(folder))
        for name, sid, p in samples:
            sample = _compare(micro, name, sid, p, cache)
            results.append(sample)
            print(name, [round(row["trace_loss"], 7) for row in sample["rows"].values()], flush=True)
    archive = dict(m=M, revision=data["revision"], patches=results)
    output = OUTPUT.with_name("port_patch_modes.json")
    output.write_text(json.dumps(archive, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", output)


if __name__ == "__main__":
    main()
