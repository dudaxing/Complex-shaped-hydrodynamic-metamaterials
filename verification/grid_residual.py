"""Full-space residual identities on heterogeneous 3x3 patches only.

The Schur complement on omitted modes requires the full trace system. This is
a diagnostic calculation, not an inexpensive online estimator for a device.
Run with python -B -m verification.grid_residual.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for _thread in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_thread] = "1"

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve, solve_triangular

from reproduction.em_solver import rect_sdf
from . import port_operator as op
from .grid_alignment import _World

ORD = 6
MESHES = (20, 25, 30)
DATA = Path(__file__).resolve().parent / "data"
N = 3
OUTER = np.array([0, 2, 6, 8])
CORE = 4
PHASES = ("background", "anchor", "trial")


class _Geometry:
    """Closed-form distances for the two synthetic shapes; lengths in mm."""
    @staticmethod
    def eval_shape_sdf_world(x, y, cx, cy, kind, p, poly):
        width, height, angle = p[:3]
        if kind == 0:
            return rect_sdf(x, y, cx, cy, width, height, angle)
        if kind != 2 or width < height:
            raise ValueError("expected rectangle or capsule")
        c, s = np.cos(angle), np.sin(angle)
        u = c*(x-cx)+s*(y-cy)
        v = c*(y-cy)-s*(x-cx)
        return np.hypot(np.maximum(abs(u)-(width-height)/2., 0.), v)-height/2.


def fixture(phase):
    """Corner cells observe the exterior, center observes the core."""
    if phase not in PHASES:
        raise ValueError(phase)
    kind = np.zeros((N, N), int)
    p = np.zeros((N, N, 9))
    p[..., :2] = .56
    if phase != "background":
        kind[1, 0] = kind[2, 1] = 2
        p[0, 1, :3] = (.61, .25, .24)
        p[1, 0, :3] = (.73, .34, -.56)
        p[1, 2, :3] = (.69, .29, .40)
        p[2, 1, :3] = (.60, .27, .88)
    if phase == "trial":
        p[1, 2, :3] = (.63, .32, .64)
    return kind, p


def embedding(n, m, r):
    """Indices of normal, tangent-interior, vertex and pressure coefficients."""
    if not 1 <= r <= m:
        raise ValueError("non-nested orders")
    nf = 2*n*(n+1)
    normal = np.arange(nf*m).reshape(nf, m)[:, :r]
    bubble = np.arange(nf*m, nf*(2*m-1)).reshape(nf, m-1)[:, :r-1]
    other = nf*(2*m-1)+np.arange(2*(n+1)**2+n*n)
    return np.r_[normal.ravel(), bubble.ravel(), other]


def _blocks(phase, m, r, cache):
    kind, params = fixture(phase)
    blocks = []
    for i, j in np.ndindex(N, N):
        k, p = int(kind[i, j]), params[i, j]
        key = (i, j, m, r, k, p.tobytes())
        if key not in cache:
            # Keep the same global sampling position at every order.
            world = _World(_Geometry, N, m, 4., i, j)
            cache[key] = op._block(world, k, p, m, r)
        block = cache[key]
        if any(block[3]):
            raise ValueError("unexpected edge clipping or disconnected pocket")
        blocks.append(block)
    return blocks


def _assemble(blocks, order):
    """Dense patch-only matrix, two drives, and linear/constant observation parts."""
    ids, a, b, size = op._indices(N, order)
    S = np.zeros((size, size))
    F = np.zeros((size, 2))
    C = np.zeros((2*N*N, size))
    H = np.zeros((2*N*N, 2))
    for k, (cols, (local, d, base, _, _)) in enumerate(zip(ids, blocks, strict=True)):
        np.add.at(S, (cols[a], cols[b]), local[a, b])
        F[cols] += d
        C[2*k:2*k+2, cols] = d.T
        H[2*k:2*k+2] = base
    return S+S.T-np.diag(S.diagonal()), F, C, H


def _rel(delta, ref):
    return float(np.linalg.norm(delta)/np.linalg.norm(ref))


def _op(x):
    return float(np.linalg.norm(x, 2))


@dataclass
class Response:
    full: np.ndarray
    reduced: np.ndarray
    left: np.ndarray
    right: np.ndarray
    checks: dict

    def sector(self, field, zone):
        y = field.reshape(N*N, 2, -1)
        if zone == "outer":
            return y[OUTER].reshape(2*len(OUTER), -1)
        if zone == "core":
            return y[CORE]
        raise ValueError(zone)


def patch(phase, m, cache):
    """Galerkin error from the omitted-mode residual and constrained extension."""
    blocks = _blocks(phase, m, m, cache)
    coarse = _blocks(phase, m, ORD, cache)
    S, F, C, H = _assemble(blocks, m)
    Sr, Fr, Cr, Hr = _assemble(coarse, ORD)
    p = embedding(N, m, ORD)
    q = np.setdiff1d(np.arange(len(S)), p)
    A = S[np.ix_(p, p)]
    B = S[np.ix_(p, q)]
    # y solves the r-mode system. Extension of unit omitted coefficients is
    # J = Q - P T, where P,Q are selections and T = A^{-1} B.
    result = solve(A, np.column_stack((F[p], B)), assume_a="sym")
    y, T = result[:, :2], result[:, 2:]
    full = solve(S, F, assume_a="sym")
    residual = F-S[:, p] @ y
    R = residual[q]
    K = S[np.ix_(q, q)]-B.T @ T
    asym = _rel(K-K.T, K)
    K = .5*(K+K.T)
    L = cholesky(K, lower=True)
    # M=CJ, left=M L^{-T}, right=L^{-1}R.
    M = C[:, q]-C[:, p] @ T
    left = solve_triangular(L, M.T, lower=True).T
    right = solve_triangular(L, R, lower=True)
    coeff = solve_triangular(L.T, right, lower=False)
    recovered = np.empty_like(full)
    recovered[q] = coeff
    recovered[p] = y-T @ coeff
    reduced = H+C[:, p] @ y
    exact = H+C @ full
    diff = exact-reduced
    energy = right.T @ right
    mean_delta = diff.reshape(-1, 2, 2).sum(axis=0)
    expected = left @ right
    raw_bound = _op(left)*_op(right)
    # Independent sparse solves use the original production assembly.
    sparse_r, diag_r = op._global(coarse, N, ORD)
    sparse_m, diag_m = op._global(blocks, N, m)
    sparse_r, sparse_m = sparse_r.reshape(-1, 2), sparse_m.reshape(-1, 2)
    pressure = np.arange(len(S)-N*N, len(S))
    flux = S[np.ix_(pressure, q)]-S[np.ix_(pressure, p)] @ T
    if np.any(S[np.ix_(pressure, pressure)]) or np.any(C[:, pressure]):
        raise ArithmeticError("expected unregularized pressure multipliers")
    checks = dict(
        nested_matrix=_rel(Sr-A, A), nested_load=_rel(Fr-F[p], Fr),
        nested_observation=_rel(Cr-C[:, p], Cr), constant_max=float(abs(H-Hr).max()),
        sparse_r=_rel(sparse_r-reduced, reduced), sparse_m=_rel(sparse_m-exact, exact),
        reduced_linear=float(diag_r["rel_res"]), full_linear=float(diag_m["rel_res"]),
        residual_kept=_rel(residual[p], F[p]), extension_flux=float(abs(flux).max()),
        complement_asymmetry=asym, trace_recovery=_rel(full-recovered, full),
        energy_identity=_rel(energy-mean_delta, energy),
        output_identity=_rel(expected-diff, diff))
    if max(checks.values()) > 1.e-8 or _op(diff) > raw_bound+1.e-12:
        raise ArithmeticError(checks)
    record = dict(checks=checks, reduced=len(p), full=len(S), omitted=len(q),
                  residual_omitted_over_full_load=_rel(R, F),
                  complement_lambda_min=float(eigvalsh(K, subset_by_index=[0, 0])[0]),
                  energy_trace=float(np.trace(energy)), raw_error=_op(diff), raw_bound=raw_bound)
    return Response(exact, reduced, left, right, record)


def _normalize(background, field):
    b = background.sector(field, "outer")
    w, v = np.linalg.eigh(b.T @ b)
    if w.min() <= 0.:
        raise ArithmeticError("singular tangential excitation")
    return {"outer": (v/np.sqrt(w)) @ v.T, "core": np.linalg.inv(background.sector(field, "core"))}


def _block_norm(field):
    return np.array([_op(field[:-2]), _op(field[-2:])])


def _loss(field):
    d = field.copy()
    d[-2:] -= np.eye(2)
    return float(np.linalg.norm(_block_norm(d)))


@dataclass
class Error:
    full: np.ndarray
    reduced: np.ndarray
    identity: np.ndarray
    bounds: np.ndarray
    checks: dict


def response_error(first, background, second=None):
    """Residual representation for one observation or a same-grid increment."""
    high = _normalize(background, background.full)
    low = _normalize(background, background.reduced)
    exact, reduced, represented, bounds, check = [], [], [], [], {}
    for zone in ("outer", "core"):
        # The exterior subtracts its background. The core does not.
        terms = [(1., first)]
        if second is not None:
            terms.append((-1., second))
        elif zone == "outer":
            terms.append((-1., background))
        X = sum(s*z.sector(z.full, zone) for s, z in terms)
        Y = sum(s*z.sector(z.reduced, zone) for s, z in terms)
        parts = [(s*z.sector(z.left, zone), z.right @ high[zone]) for s, z in terms]
        trace = sum(a @ b for a, b in parts)
        normalization = Y @ (high[zone]-low[zone])
        bound = sum(_op(a)*_op(b) for a, b in parts)+_op(normalization)
        exact.append(X @ high[zone])
        reduced.append(Y @ low[zone])
        represented.append(trace+normalization)
        bounds.append(bound)
        check[zone] = dict(trace=_op(trace), normalization=_op(normalization),
                           actual=_op(exact[-1]-reduced[-1]), bound=bound)
    truth, forecast, diff = map(np.vstack, (exact, reduced, represented))
    check["identity_max"] = float(abs(truth-forecast-diff).max())
    if check["identity_max"] > 1.e-10 or np.any(_block_norm(truth-forecast) > np.array(bounds)+1.e-11):
        raise ArithmeticError(check)
    return Error(truth, forecast, diff, np.array(bounds), check)


def _measure(full, forecast, represented, bounds):
    diff = full-forecast
    absolute = _block_norm(diff)
    signed = np.linalg.norm(_block_norm(represented))
    gap = abs(_loss(full)-_loss(forecast))
    mismatch = float(abs(diff-represented).max())
    if (mismatch > 1.e-10 or (absolute > bounds+1.e-10).any()
            or gap > signed+1.e-10 or signed > np.linalg.norm(bounds)+1.e-10):
        raise ArithmeticError("cross-grid propagation mismatch")
    return dict(loss=_loss(full), predicted_loss=_loss(forecast), abs_loss_error=gap,
                error_outer=float(absolute[0]), error_core=float(absolute[1]),
                bound_outer=float(bounds[0]), bound_core=float(bounds[1]),
                exact_field_bound=float(np.linalg.norm(absolute)), signed_bound=float(signed),
                residual_bound=float(np.linalg.norm(bounds)), identity_max=mismatch)


def mesh_errors(m):
    cache = {}
    states = {k: patch(k, m, cache) for k in PHASES}
    b, a, t = [states[k] for k in PHASES]
    errors = dict(anchor=response_error(a, b), trial=response_error(t, b),
                  increment=response_error(t, b, a))
    np.testing.assert_allclose(errors["trial"].full-errors["anchor"].full,
                               errors["increment"].full, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(errors["trial"].reduced-errors["anchor"].reduced,
                               errors["increment"].reduced, rtol=0., atol=1.e-12)
    return errors, dict(patches={k: v.checks for k, v in states.items()},
                        errors={k: v.checks for k, v in errors.items()})


def cross_grid(base, current):
    a, t, step = [current[k] for k in ("anchor", "trial", "increment")]
    out = {}
    # Full response at the same grid's anchor. Additional high-fidelity cost.
    out["same_mesh"] = _measure(t.full, a.full+step.reduced, step.identity, step.bounds)
    # Simply reusing the M20 anchor misses its change under refinement.
    drift = a.full-base["anchor"].full
    out["fixed_anchor"] = _measure(t.full, base["anchor"].full+step.reduced,
                                    drift+step.identity, _block_norm(drift)+step.bounds)
    # Proposal: M20 anchor. Audit: M20 trial. Both transfer the change of Z.
    for key, tag in (("anchor", "proposal"), ("trial", "trial_update")):
        start = base[key]
        out[tag] = _measure(t.full, start.full+(t.reduced-start.reduced),
                            t.identity-start.identity, t.bounds+start.bounds)
    return out


def study():
    result = dict(n=N, r=ORD, target=np.eye(2).tolist(), meshes={})
    for m in MESHES:
        errors, row = mesh_errors(m)
        if m == 20:
            base = errors
        row["forecasts"] = cross_grid(base, errors)
        result["meshes"][str(m)] = row
    return result


if __name__ == "__main__":
    path = DATA/"grid_residual.json"
    path.write_text(json.dumps(study(), indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(path)
