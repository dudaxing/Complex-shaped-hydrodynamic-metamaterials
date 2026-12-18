"""Single-process refinement of the dilute D6 shape derivative.

Run with python -m verification.refine_lattice_beta. No finite deformations
enter the calculation. One circular LU is retained at a time.
"""
import argparse
import json
import os

if __name__ == "__main__":
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from scipy.optimize import brentq

from .lattice_fem import assemble_mixed
from .lattice_shape_derivative import DATA, Circle, _components, _element_series, _motion


def _energy_terms(cell, theta, extension):
    """Resolve signed contributions to co-rotating u2 before their summation."""
    motion = _motion(cell.topology, cell.layers, theta, extension)
    series = _element_series(cell.xyz, motion, 2)
    a1, f1 = assemble_mixed(cell.vel, cell.pres, *next(series))
    u1, residual = cell._solve(f1-a1@cell.U)
    k1 = f1.T @ cell.U + cell.F.T @ u1
    a2, f2 = assemble_mixed(cell.vel, cell.pres, *next(series))
    terms = dict(load=f2.T @ cell.U + cell.U.T @ f2,
                 matrix=-cell.U.T @ (a2 @ cell.U),
                 state=u1.T @ (cell.A @ u1),
                 log_square=-.5*(k1 @ k1)/cell.kc)
    return {k: _components(v/cell.kc, theta)[1] for k, v in terms.items()}, residual


def _project(cell, extension):
    # The signed decomposition above uses the stationary identity. Cross-check
    # its sum against the ordinary flux recursion, including the full U2.
    contributions = []
    u2 = []
    residual = cell.residual
    for theta in (0., np.pi/6):
        terms, res = _energy_terms(cell, theta, extension)
        check = cell.coefficients(theta, extension)
        contributions.append(terms)
        u2.append(check["log"][1, 1])
        residual = max(residual, res, check["residual"])
    split = {k: (a-contributions[1][k])/2 for k, a in contributions[0].items()}
    value = (u2[0]-u2[1])/2
    error = abs(sum(split.values())-value)
    if error > 1.e-8 or abs(sum(u2)) > 1.e-8:
        raise ArithmeticError("disagreement between the two projections")
    return dict(beta=value, u2=u2, terms=split, split_abs_error=error,
                sum_abs_over_abs=sum(abs(t) for t in split.values())/abs(value),
                max_residual=residual)


def _level(level):
    cell = Circle(6, .05, level)
    lin = _project(cell, "linear")
    quad = _project(cell, "quadratic")
    return dict(level=level, n_dof=len(cell.U), k_c=cell.kc,
                beta=lin["beta"], linear=lin, quadratic=quad,
                beta_extension_rel=abs(quad["beta"]/lin["beta"]-1))


def _order(rows):
    """Three-level diagnostic for beta(L) = b + c L**(-p), if applicable."""
    a, b, c = rows
    d1, d2 = b["beta"]-a["beta"], c["beta"]-b["beta"]
    if d1*d2 <= 0:
        return None
    x, y = b["level"]/a["level"], b["level"]/c["level"]

    def mismatch(p):
        return (x**p-1)/(1-y**p) - d1/d2

    if mismatch(.01)*mismatch(10) > 0:
        return None
    return brentq(mismatch, .01, 10.)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-level", type=int, choices=(32, 40, 48), default=48)
    args = ap.parse_args()
    old = json.loads((DATA/"lattice_shape_derivative_results.json").read_text(encoding="utf-8"))
    saved = {(r["level"], r["extension"]): r["beta"] for r in old["rows"]
             if r["n"] == 6 and r["fraction"] == .05}
    rows = []
    for level in range(8, args.max_level+1, 8):
        r = _level(level)
        for ext in ("linear", "quadratic"):
            if level <= 24 and abs(saved[level, ext]-r[ext]["beta"]) > 1.e-9:
                raise ArithmeticError("failed to reproduce original mesh")
        if rows:
            prev = rows[-1]
            delta = r["beta"]-prev["beta"]
            r.update(delta=delta, mesh_rel=abs(delta/r["beta"]),
                     extrapolated_p2=r["beta"] + delta/((level/prev["level"])**2-1))
        rows.append(r)
        if len(rows) >= 3:
            r["observed_order"] = _order(rows[-3:])
        print(f"L={level}  beta={r['beta']:.10f}  dofs={r['n_dof']}", flush=True)
    archive = dict(n=6, fraction=.05, convention="beta of s^2, s=log(aspect)/2",
                   diagnostics="observed_order uses three consecutive levels. "
                               "extrapolated_p2 assumes order two. Neither is an error bound.",
                   rows=rows)
    path = DATA/"lattice_beta_refinement_results.json"
    path.write_text(json.dumps(archive, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
