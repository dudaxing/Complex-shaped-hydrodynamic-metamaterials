"""Small, open-boundary tests of the archived 3D Galerkin assembly.

Default: replay the stored evidence without archived Python or MKL.
--recompute: extract the pinned Git sources and solve with SciPy.
--write: replace the evidence after a checked recomputation.
"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .conc_inputs import ARCHIVE, DATA

FILE = DATA / "conc3d" / "bench.json"
SIGNATURE = "7a703db72953e9321a7de39519e43d2459e468ff3b53876317e9cb85d0c6668f"
CASES = ((1600, 0), (1600, 80), (1680, 80), (1600, 160), (1760, 160))
MESH = {"plate": 4, "post": 8}
N = 80


def geometry(kind, m):
    """One pitch with no pillar or a rotated 0.48 x 0.31 rectangular pillar."""
    a = np.arange(m + 1) / m - .5
    c = (a[1:] + a[:-1]) / 2

    def distance(x, y):
        x, y = np.meshgrid(x, y, indexing="ij")
        if kind == "plate":
            return np.ones_like(x)
        cs, sn = np.cos(.29), np.sin(.29)
        u = abs(cs*x + sn*y) - .24
        v = abs(cs*y - sn*x) - .155
        return np.hypot(u.clip(0), v.clip(0)) + np.minimum(np.maximum(u, v), 0)

    return distance(c, c), distance(a, c), distance(c, a)


@lru_cache(None)
def legendre(n):
    """Differentiate tabulated polynomials via the nodal barycentric weights."""
    x, w = np.polynomial.legendre.leggauss(n)
    b = (-1.)**np.arange(n) * np.sqrt((1-x*x)*w)
    mat = (b[None, :]/b[:, None]) / (x[:, None]-x[None, :] + np.eye(n))
    np.fill_diagonal(mat, 0.)
    np.fill_diagonal(mat, -mat.sum(axis=1))
    return x, w, mat


def field(tab, y, flow, level):
    """Recover unshifted U, W at new z nodes and differentiate each independently."""
    t, b, h = tab["depth"], tab["gap"], tab["h"]
    _, blocks = flow.profile(b, level, N, t)
    x, w, derivative = legendre(N)
    modes = np.split(y, np.cumsum([p.shape[1] for p in tab["pressure"]]))[:-1]
    coeff = np.zeros((len(modes), len(tab["g"]), 2))
    for i, v in enumerate(modes):
        coeff[i, tab["fj"] if i < tab["reg"] else slice(None)] = v
    div = np.stack([tab["E"] @ v for v in coeff])/h
    pieces = []
    for k, (_, phi, _, primitive, _) in enumerate(blocks):
        lo, hi = (t-b, t) if k else (0., t-b)
        z = lo + (hi-lo)*(1+x)/2
        u = np.tensordot(phi.T, coeff, axes=1)
        v = np.tensordot(primitive.T, div, axes=1)
        du, dv = [np.tensordot(2*derivative/(hi-lo), a, axes=1) for a in (u, v)]
        diff = dv - np.stack([tab["E"] @ q for q in u])/h
        exact = tab["g"] > 0
        blank = .5*(z*(t-z))[:, None, None]*exact
        pieces.append((w*(hi-lo)/2, u, du, v, dv,
                       np.max(abs(diff)), np.max(abs(u-blank))))
    return pieces


def energy(tab, pieces, previous=None):
    """Integrate all four viscous terms directly, without the assembled mode blocks."""
    q = np.zeros((2, 2))
    for k, (weights, *terms) in enumerate(pieces):
        u, du, v, dv = terms[:4]
        if previous is not None:
            u, du, v, dv = [a-b for a, b in zip(terms[:4], previous[k][1:5], strict=True)]
        faces = slice(None) if k else tab["fj"]
        cols = slice(None) if k else tab["pi"]
        # Vertical derivatives are zero on inactive sites in the lower layer.
        for vals, matrix, dz, mass in (
                (u[:, faces], tab["U" if k else "V"], du, tab["g"].sum(axis=1)),
                (v[:, cols], tab["J" if k else "B"], dv, tab["h"]**2)):
            lat = np.stack([matrix @ profile for profile in vals])
            q += np.einsum("z,zai,zaj->ij", weights, vals, lat)
            q += np.einsum("z,zai,zaj->ij", weights, dz, dz*np.asarray(mass)[..., None])
    return q


def series(flow):
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    for kind, m in MESH.items():
        for depth, gap in CASES:
            grids = geometry(kind, m)
            if flow._connected(grids):
                raise ArithmeticError("sealed cell")
            previous = None
            for level in (1, 2, 3):
                tab = flow.forms(grids, m, gap/800, level, depth/800)
                upper = flow.assembly(tab)
                matrix = (upper + upper.T - diags(upper.diagonal())).tocsc()
                rhs = tab["rhs"]
                y = spsolve(matrix, rhs, use_umfpack=False)
                result = flow.outputs(tab, y)
                pieces = field(tab, y, flow, level)
                row = dict(kind=kind, M=m, depth=depth, gap=gap, Z=level, ndof=len(y),
                           K=result["fields"][0, 0].tolist(), upper=result["upper"][0, 0].tolist(),
                           work=(rhs.T @ y).tolist(), diss=energy(tab, pieces).tolist(),
                           residual=float(np.linalg.norm(matrix@y-rhs)/np.linalg.norm(rhs)),
                           flux=float(max(result["flux"])),
                           continuity=float(max(p[5] for p in pieces)),
                           vertical_rms=result["vertical_rms"].tolist())
                if previous is not None:
                    row["delta_energy"] = energy(tab, pieces, previous).tolist()
                if kind == "plate":
                    row.update(velocity_error=float(max(p[6] for p in pieces)),
                               pressure_error=float(abs(y[-m*m:]).max()*m))
                yield row
                previous = pieces


def worker():
    from . import lid_full as flow
    import scipy
    if flow.signature() != SIGNATURE:
        raise ValueError("3D assembly identity")
    print(json.dumps(dict(archive=ARCHIVE, signature=flow.signature(), quadrature=N,
                          numpy=np.__version__, scipy=scipy.__version__, rows=list(series(flow))),
                     allow_nan=False))


def recompute():
    # Run in a fresh process with the archive's own verification package.
    from .conc_bundle import build
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(root)
        (root/"verification"/"conc_bench.py").write_bytes(Path(__file__).read_bytes())
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        cmd = [sys.executable, "-B", "-c", "from verification.conc_bench import worker; worker()"]
        return json.loads(subprocess.check_output(cmd, cwd=root, env=env))


def check(obj):
    if (obj["archive"], obj["signature"], obj["quadrature"]) != (ARCHIVE, SIGNATURE, N):
        raise ValueError("benchmark source")
    rows = obj["rows"]
    points = [(kind, m, t, g, z) for kind, m in MESH.items() for t, g in CASES for z in (1, 2, 3)]
    if [tuple(r[k] for k in ("kind", "M", "depth", "gap", "Z")) for r in rows] != points:
        raise ValueError("benchmark coverage")
    stats = {}

    def record(key, value, tol=1.e-9):
        high = float(np.max(np.abs(value)))
        if not high <= tol:
            raise ValueError(f"{key} exceeds tolerance: {high}")
        stats[key] = max(high, stats.get(key, 0.))

    for r in rows:
        t, b = r["depth"]/800, r["gap"]/800
        if not 0 < r["ndof"] < 2000 or (r["Z"] > 1) != ("delta_energy" in r):
            raise ValueError("benchmark dimensions")
        for key in ("K", "work", "diss", "upper", "vertical_rms", "delta_energy"):
            if key == "delta_energy" and r["Z"] == 1:
                continue
            x = np.asarray(r[key])
            if x.shape != ((2,) if key == "vertical_rms" else (2, 2)) or not np.isfinite(x).all():
                raise ValueError(f"invalid {key}")
        k = np.array(r["K"])
        if np.linalg.eigvalsh(k)[0] <= 0:
            raise ValueError("global mobility")
        for key in ("residual", "flux", "continuity"):
            if not 0 <= r[key]:
                raise ValueError(f"invalid {key}")
            record(key, r[key])
        record("symmetry", k-k.T)
        record("work", k-r["work"])
        record("dissipation", k-r["diss"])
        if r["kind"] == "plate":
            record("velocity", r["velocity_error"])
            record("pressure", r["pressure_error"])
            record("vertical", r["vertical_rms"])
            record("total", k-t**3/12*np.eye(2))
            record("upper", np.array(r["upper"])-(t*b*b/4-b**3/6)*np.eye(2))
        else:
            if not np.all(np.array(r["vertical_rms"]) > 1.e-10):
                raise ValueError("inactive vertical test")
            if not b:
                record("no_gap_upper", r["upper"])
            elif np.min(np.diag(r["upper"])) <= 0:
                raise ValueError("inactive gap flow")
        if r["Z"] > 1:
            inc = k-prev
            floor = 1.e-9 if r["kind"] == "post" else -1.e-11
            if np.linalg.eigvalsh(inc)[0] < floor:
                raise ValueError("mobility lost on enrichment")
            record("enrichment", inc-r["delta_energy"])
        prev = k
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--recompute", action="store_true")
    group.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    data = recompute() if (opts.write or opts.recompute) else json.loads(FILE.read_bytes())
    print(json.dumps(check(data), indent=2))
    if opts.write:
        FILE.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    if opts.recompute:
        stored = json.loads(FILE.read_bytes())
        check(stored)
        for fresh, old in zip(data["rows"], stored["rows"], strict=True):
            if old["ndof"] != fresh["ndof"]:
                raise ValueError("unknown count")
            for key in ("K", "upper", "vertical_rms", "diss", "work", "delta_energy"):
                if key in fresh:
                    np.testing.assert_allclose(fresh[key], old[key], rtol=1.e-8, atol=1.e-11)
