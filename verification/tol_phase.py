"""Grid phase of the 0.56-pitch background pillar under a signed wall bias.

Run python -B -m verification.tol_phase. The finest row is a numerical
comparison, not an extrapolation or a continuum bound.
"""
import argparse
import csv
import os
from pathlib import Path
import tempfile

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy import sparse

from reproduction.em_solver import _cutcell_alpha
from .limit_cell import linear
from .limit_wall import tile
from .neighbor_schur import mac
from .study_lattice_mfdco import DATA, archived_workflow


MESHES = (20, 30, 33, 35, 40, 50, 60, 80, 100, 120, 160)
BIASES = (-5., -2., 0., 2., 5.)
DRAG = 3.
SAMPLES = 2880
REPORT = DATA / "tol_phase.csv"


def _links(system, grids):
    weights, blocked, clipped, dropped = [], 0, 0, 0
    for faces, phi in zip(system.faces, grids[1:]):
        active = faces >= 0
        dropped += int(((~active) & (phi > 0)).sum())
        for axis in (0, 1):
            for sign in (1, -1):
                cut = active & ~np.roll(active, sign, axis)
                adj = np.roll(phi, sign, axis)[cut]
                blocked += int((adj >= 0).sum())
                clipped += int((_cutcell_alpha(phi[cut], adj, 0.) < .05).sum())
                weights.extend(1./_cutcell_alpha(phi[cut], adj, .05))
    return dict(dropped_faces=dropped, cut_links=len(weights), blocked_links=blocked,
                clamped_links=clipped, wall_weight_sum=float(np.sum(weights)),
                wall_weight_max=float(np.max(weights)))


def solve(micro, mesh, bias_um):
    """One full periodic MAC solve with two unit body forces and one pressure gauge."""
    from .tol_geometry import ProcessWall

    wall = ProcessWall(micro, bias_um=bias_um, samples=SAMPLES)
    params = np.array([.56, .56, 0., 0., 0., 0., 0., 0., 0.])
    pp, u, v = [g[1:-1, 1:-1] for g in tile(wall, mesh, 0, params)]
    grids = pp, u[:-1, :], v[:, :-1]
    system = mac(grids, 1./mesh, periodic=True)
    rhs = system.F
    matrix = system.A + sparse.diags(DRAG*rhs.sum(axis=1), format="csc")
    pressure = system.pressure[system.pressure >= 0]
    div = matrix[pressure, :pressure.min()]
    if pressure.max() != len(rhs)-1 or sparse.csgraph.connected_components(
            div@div.T, directed=False, return_labels=False) != 1:
        raise ArithmeticError("Expected one connected fluid component and a pressure gauge")
    # The existing cell solver uses SuperLU for tiny systems and the
    # symmetric-indefinite PARDISO path (mtype=-2) from 10000 unknowns.
    sol, _ = linear(matrix[:-1, :-1], rhs[:-1])
    sol = np.vstack([sol, [0., 0.]])
    residual = np.linalg.norm(matrix@sol-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
    k = rhs.T @ sol
    speed = sol[:pressure.min()]
    work = speed.T @ (matrix[:len(speed), :len(speed)] @ speed)
    defect = np.linalg.norm(k-work)/np.linalg.norm(k)
    anisotropy = np.linalg.norm(k-.5*np.trace(k)*np.eye(2))/np.linalg.norm(k)
    if not (np.all(residual < 1e-7) and defect < 1e-7 and anisotropy < 1e-7 and np.trace(k) > 0):
        raise ArithmeticError(f"Periodic cell failed at M{mesh}, {bias_um} um")
    return dict(mesh=mesh, bias_um=bias_um, samples=SAMPLES, drag=DRAG, ndof=len(rhs)-1,
                pressure_active=len(pressure), pressure_fraction=len(pressure)/mesh**2,
                u_active=int((system.faces[0] >= 0).sum()), v_active=int((system.faces[1] >= 0).sum()),
                u_weight=rhs[:, 0].sum(), v_weight=rhs[:, 1].sum(), **_links(system, grids),
                Kxx=k[0, 0], Kxy=k[0, 1], Kyx=k[1, 0], Kyy=k[1, 1],
                residual_max=residual.max(), energy_defect=defect, anisotropy=anisotropy)


def comparison(rows):
    lookup = {(r["mesh"], r["bias_um"]): r for r in rows}
    finest = max(r["mesh"] for r in rows)
    for row in rows:
        base = lookup[row["mesh"], 0.]
        reference = lookup[finest, row["bias_um"]]
        row["reference_mesh"] = finest
        for key in ("Kxx", "Kyy"):
            change = 100*(row[key]/base[key]-1)
            ref_change = 100*(reference[key]/lookup[finest, 0.][key]-1)
            row[key+"_rel_change_pct"] = change
            row[key+"_bias_vs_fine_pct"] = 100*(row[key]/reference[key]-1)
            row[key+"_change_error_pp"] = change-ref_change
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        micro = archived_workflow(Path(td))[0]
        for m in MESHES:
            rows.extend(solve(micro, m, bias) for bias in BIASES)
            print("periodic MAC", m, flush=True)
    comparison(rows)
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} background-cell records to {args.output}")


if __name__ == "__main__":
    main()
