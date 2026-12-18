"""Analytic Stokes shape derivatives on the periodic circular reference mesh.

All coefficients include the inverse factorial: e.g. K2 = K''(0)/2.
Only the validation routines solve at finite ellipticity.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from .lattice_coupling import coordinates, distance, permeability
from .lattice_fem import assemble_mixed, mesh, solve, system


DATA = Path(__file__).with_name("data")


def _motion(topology, layers, theta, extension):
    """First and second triangle-coordinate coefficients at fixed polar rays."""
    wall, quad, tri = topology
    t = np.linspace(0., 1., layers+1)
    if extension == "linear":
        weight = 1-t
    elif extension == "quadratic":
        weight = (1-t)**2
    else:
        raise ValueError("use linear or quadratic extension")
    c = np.cos(2*(np.arctan2(wall[:, 1], wall[:, 0])-theta))
    # R(s)/R(0) = [cosh(2s) - c sinh(2s)]^(-1/2)
    for scale in (c, 1.5*c*c-1):
        rings = (weight[:, None, None]*(wall*scale[:, None])).reshape(-1, 2)
        yield np.vstack((rings, rings[quad].mean(axis=1)))[tri]


def _element_series(xyz, motion, order):
    """Analytic derivatives of volume, stiffness and weak divergence.

    In 2D the cofactor matrix is linear in the triangle edge matrix.
    Area-weighted gradients therefore require no matrix inversions.
    """
    d = [x[:, 1:]-x[:, :1] for x in (xyz, *motion)][:order+1]
    det, inv_det = [], []
    for j in range(order+1):
        det.append(sum(a[:, 0, 0]*b[:, 1, 1] - a[:, 0, 1]*b[:, 1, 0]
                       for a, b in zip(d[:j+1], d[j::-1])))
        inv_det.append((float(j == 0) - sum(det[i]*inv_det[j-i] for i in range(1, j+1))) / det[0])

    # det(D) times the barycentric gradients (D has edge vectors in rows).
    grad = []
    for edge in d:
        cof = edge[:, ::-1, ::-1].copy()
        cof[:, 0, 1] *= -1
        cof[:, 1, 0] *= -1
        grad.append(np.concatenate((-cof.sum(axis=1, keepdims=True), cof), axis=1))

    stiff = [np.zeros((len(xyz), 6, 6)) for _ in range(order)]
    div = [np.zeros((len(xyz), 3, 6, 2)) for _ in range(order)]
    for lam in ((.5, .5, 0.), (0., .5, .5), (.5, 0., .5)):
        l = np.array(lam)[None, :, None]
        h = [np.concatenate(((4*l-1)*g, 4*(l*np.roll(g, -1, axis=1)
                                           + np.roll(l, -1, axis=1)*g)), axis=1) for g in grad]
        products = [sum(h[i] @ h[j-i].transpose(0, 2, 1) for i in range(j+1))
                    for j in range(order+1)]
        for j in range(1, order+1):
            stiff[j-1] += sum((inv_det[j-i]/6)[:, None, None]*products[i] for i in range(j+1))
            div[j-1] -= l[:, :, None, :]*h[j][:, None, :, :]/6
    return zip((a/2 for a in det[1:]), stiff, div)


def _components(matrix, theta):
    """Trace-half and the two co-rotating traceless log coefficients."""
    c, t = np.cos(2*theta), np.sin(2*theta)
    u = (matrix[0, 0]-matrix[1, 1])/2
    v = (matrix[0, 1]+matrix[1, 0])/2
    return np.array([np.trace(matrix)/2, c*u+t*v, c*v-t*u])


class Circle:
    """One LU for the circular unit cell, shared by all directions and extensions."""

    def __init__(self, n, fraction, level):
        self.n, self.fraction, self.level = n, fraction, level
        self.layers = level*5//8
        self.xyz, self.vel, self.pres, self.topology = mesh(
            n, fraction, 0., 0., level, self.layers, with_topology=True)
        self.A, self.F = system(self.xyz, self.vel, self.pres)
        self.lu = splu(self.A, diag_pivot_thresh=.01)
        self.U, self.residual = self._solve(self.F)
        k = self.F.T @ self.U
        self.kc = np.trace(k)/2
        self.isotropy = np.linalg.norm(k-self.kc*np.eye(2))/self.kc
        if not (self.kc > 0 and self.isotropy < 1e-9):
            raise ArithmeticError("circular reference failed isotropy check")

    def _solve(self, rhs):
        u = self.lu.solve(rhs)
        residual = np.linalg.norm(self.A@u-rhs)/np.linalg.norm(rhs)
        if not residual < 1e-8:
            raise ArithmeticError(f"Stokes residual {residual:g}")
        return u, float(residual)

    def coefficients(self, theta, extension="linear", *, order=2, energy_only=False):
        """Compute K1,K2 and the co-rotating logarithm, optionally by stationarity."""
        if order not in (1, 2):
            raise ValueError("supported derivative orders are 1 and 2")
        motion = _motion(self.topology, self.layers, theta, extension)
        local = _element_series(self.xyz, motion, order)
        a, f, u = [self.A], [self.F], [self.U]
        residual, energy_error, reciprocity = self.residual, 0., 0.
        k, z = [], []
        for j, terms in enumerate(local, 1):
            aj, fj = assemble_mixed(self.vel, self.pres, *terms)
            a.append(aj)
            f.append(fj)
            cross = self.U.T @ fj
            energy = cross + cross.T - self.U.T @ (aj @ self.U)
            if j == 2:
                energy += u[1].T @ (self.A @ u[1])
            if energy_only and j == order:
                kj = energy
            else:
                rhs = fj - sum(a[i] @ u[j-i] for i in range(1, j+1))
                uj, res = self._solve(rhs)
                u.append(uj)
                residual = max(residual, res)
                kj = sum(f[i].T @ u[j-i] for i in range(j+1))
                energy_error = max(energy_error, np.linalg.norm(kj-energy)/self.kc)
            reciprocity = max(reciprocity, np.linalg.norm(kj-kj.T)/self.kc)
            k.append((kj+kj.T)/2)
            log_j = k[-1]/self.kc
            if j == 2:
                log_j -= .5*(k[0] @ k[0])/self.kc**2
            z.append(_components(log_j, theta))
        if not (energy_error < 1e-8 and reciprocity < 1e-8 and np.isfinite(z).all()):
            raise ArithmeticError("invalid shape derivative or failed energy check")
        return dict(K=np.array(k), log=np.array(z), residual=residual,
                    energy_error=energy_error, reciprocity=reciprocity)


def beta(n, fraction, level=16):
    """Leading lattice harmonic from a circle. D4 needs only the base state."""
    circle = Circle(n, fraction, level)
    order = n//2-1
    ends = [circle.coefficients(t, order=order, energy_only=True)["log"][-1, 1]
            for t in (0., np.pi/n)]
    return float((ends[0]-ends[1])/2)


def _log_series(row, theta):
    """Co-rotating log K Taylor terms at arbitrary angles, through order two."""
    theta = np.atleast_1d(theta)
    n = row["n"]
    first = np.zeros((len(theta), 3))
    second = np.zeros_like(first)
    first[:, 1] = row["alpha"]
    second[:, 0] = row["log2_mean"] + row["log2_cos"]*np.cos(n*theta)
    anis = first if n == 4 else second
    anis[:, 1] += row["beta"]*np.cos(n*theta)
    anis[:, 2] -= row["beta"]*np.sin(n*theta)
    return first, second


def predict_tensor(row, s, theta):
    """Predict permeability from the circular state and two shape derivatives."""
    first, second = _log_series(row, theta)
    z = s*first+s*s*second
    z[:, 0] += np.log(row["k_c"])
    return permeability(z, theta)


def _study(job):
    n, fraction, level = job
    circle = Circle(*job)
    rows = []
    for extension in ("linear", "quadratic"):
        # Third direction checks the symmetry projection independently.
        phases = np.array([0., 1., .35])
        angles = phases*np.pi/n
        results = [circle.coefficients(theta, extension) for theta in angles]
        log = np.stack([r["log"] for r in results])
        delta = (log[0]-log[1])/2
        mean = (log[0]+log[1])/2
        row = dict(n=n, fraction=fraction, level=level, extension=extension,
                   k_c=circle.kc, n_dof=len(circle.U), isotropy=circle.isotropy,
                   beta=delta[n//2-2, 1], alpha=mean[0, 1], log2_mean=mean[1, 0],
                   log2_cos=delta[1, 0] if n == 4 else 0.,
                   max_residual=max(r["residual"] for r in results),
                   max_energy_error=max(r["energy_error"] for r in results),
                   max_reciprocity=max(r["reciprocity"] for r in results),
                   coefficients=[dict(phase=phase, K1=r["K"][0].tolist(), K2=r["K"][1].tolist(),
                                      log1=r["log"][0].tolist(), log2=r["log"][1].tolist())
                                 for phase, r in zip(phases, results)])
        row["angular_check"] = np.max(np.abs(log - np.stack(_log_series(row, angles), axis=1)))
        if row["angular_check"] > 1e-8:
            raise ArithmeticError("shape harmonics violate discrete symmetry")
        rows.append(row)
    return rows


def _new_reference(job):
    """Independent direct solves for validation only, separate from _study."""
    n, fraction, level, s, phase = job
    k, diag = solve(n, fraction, s, phase*np.pi/n, level, level*5//8)
    if not (diag["residual"] < 1e-8 and diag["reciprocity"] < 1e-8):
        raise ArithmeticError("invalid independent Stokes solve")
    return dict(n=n, fraction=fraction, level=level, s=s, phase=phase,
                Kxx=k[0, 0], Kxy=k[0, 1], Kyy=k[1, 1], **diag)


def _tensor(r):
    return np.array([[r["Kxx"], r["Kxy"]], [r["Kxy"], r["Kyy"]]])


def _validate_fd(rows, checks):
    """Check both signed radial Taylor coefficients along a non-anchor direction."""
    out = []
    for row in rows:
        if row["extension"] != "linear" or row["level"] != 8:
            continue
        n, fraction = row["n"], row["fraction"]
        k0 = np.eye(2)*row["k_c"]
        k1, k2 = (np.array(row["coefficients"][2][name]) for name in ("K1", "K2"))
        direct = {r["s"]: _tensor(r) for r in checks if r["n"] == n and r["fraction"] == fraction}
        for h in sorted((h for h in direct if h > 0), reverse=True):
            fd1 = (direct[h]-direct[-h])/(2*h)
            fd2 = (direct[h]+direct[-h]-2*k0)/(2*h*h)
            out.append(dict(n=n, fraction=fraction, level=8, phase=.35, h=h,
                            K1_rel=np.linalg.norm(fd1-k1)/np.linalg.norm(k1),
                            K2_rel=np.linalg.norm(fd2-k2)/np.linalg.norm(k2),
                            remainder=np.linalg.norm(direct[h]-k0-h*k1-h*h*k2)/row["k_c"]))
    return out


def _predictions(rows, samples):
    """Compare with out-of-sample PDE solutions without refitting any parameters."""
    out = []
    for row in rows:
        if row["extension"] != "linear":
            continue
        n, phi, level = row["n"], row["fraction"], row["level"]
        subset = [r for r in samples if (r["n"], r["fraction"], r["level"]) == (n, phi, level)]
        for s in sorted({r["s"] for r in subset if r["s"] > 0}):
            group = sorted((r for r in subset if r["s"] == s), key=lambda r: r["phase"])
            if group[0]["phase"] != 0 or group[-1]["phase"] != 1:
                raise ValueError("missing direct validation endpoints")
            phase = np.array([r["phase"] for r in group])
            theta = phase*np.pi/n
            k = np.stack([_tensor(r) for r in group])
            # The finite-s tensors appear only on the validation side.
            z = coordinates(k, theta)
            measured = distance(k, permeability(z[0], theta))
            scale = s**(n//2-1)
            beta_fd = (z[0, 1]-z[-1, 1])/(2*scale)
            leading = 2*np.sqrt(2)*abs(row["beta"])*scale*np.abs(np.sin(phase*np.pi/2))
            d = distance(k, predict_tensor(row, s, theta))
            out.append(dict(n=n, fraction=phi, level=level, s=s, aspect=np.exp(2*s),
                            beta_endpoint=beta_fd, beta_rel_error=abs(beta_fd/row["beta"]-1),
                            mismatch_rel_L2=np.linalg.norm(leading-measured)/np.linalg.norm(measured),
                            tensor_mean_d_AI=np.mean(d), tensor_max_d_AI=np.max(d),
                            phases=phase.tolist(), mismatch_measured=measured.tolist(),
                            mismatch_predicted=leading.tolist(), tensor_d_AI=d.tolist()))
    return out


def _mesh_checks(rows):
    out = []
    prev = {}
    for row in rows:
        if row["extension"] != "linear":
            continue
        n, phi, level = row["n"], row["fraction"], row["level"]
        alt = next(r for r in rows if (r["n"], r["fraction"], r["level"], r["extension"])
                   == (n, phi, level, "quadratic"))
        b = row["beta"]
        old = prev.get((n, phi))
        out.append(dict(n=n, fraction=phi, level=level, beta=b,
                        beta_extension_rel=abs(alt["beta"]/b-1),
                        beta_mesh_rel=None if old is None else abs(old/b-1)))
        prev[n, phi] = b
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    grids = [(n, phi, level) for n in (4, 6) for phi in (.05, .15, .30) for level in (8, 16, 24)]
    # Evaluation uses a new axis ratio 1.25, plus signed finite differences
    # at a coarser level. No evaluation solution enters the circular derivatives.
    new = [(n, phi, l, .5*np.log(1.25), phase) for n, phi, l in grids if l == 24
           for phase in (0., .23, .71, 1.)]
    signed = [(n, phi, l, h, .35) for n, phi, l in grids if l == 8
              for h in (.04, -.04, .02, -.02, .01, -.01)]
    reference = json.loads((DATA/"lattice_fem_results.json").read_text(encoding="utf-8"))["rows"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for group in pool.map(_study, grids):
            rows.extend(group)
            r = group[0]
            print(f"D{r['n']} phi={r['fraction']} L={r['level']} beta={r['beta']:.8f}", flush=True)
        checks = list(pool.map(_new_reference, signed))
        samples = list(pool.map(_new_reference, new))
    results = dict(
        convention="unit cell area and viscosity 1, phase=n*theta/pi, s=log(aspect)/2",
        coefficients="Taylor coefficients in s including 1/j!, log_j is co-rotating [m,u,v]",
        rows=rows, mesh_checks=_mesh_checks(rows),
        finite_difference_checks=_validate_fd(rows, checks),
        predictions=_predictions(rows, reference+samples),
        direct_new_aspect=samples, direct_signed=checks,
    )
    path = DATA/"lattice_shape_derivative_results.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    main()
