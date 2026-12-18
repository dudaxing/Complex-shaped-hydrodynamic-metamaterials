"""Rebuild archived geometries or re-solve a locked design without any optimization."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .study_lattice_mfdco import (DATA, DEVICES, MODELS, FULL_MODELS, archived_workflow,
                                   background)


def geometry(case, archive):
    """Both iterations share the outer grid, square background and shell mask."""
    tag = case["device"]+"_"+case["model"]
    prefix = "full" if case["model"] in FULL_MODELS else "panel"
    shell = archive[case["device"]+"_shell"]
    ids = archive[prefix+"_ids"]
    rows = archive[tag]
    if shell.shape != (50, 50) or rows.shape != (2, shell.sum()):
        raise ValueError("Wrong layout shape")
    loc = np.searchsorted(ids, rows)
    np.testing.assert_array_equal(ids[loc], rows)
    for j, rec in enumerate(case["passes"]):
        if hashlib.sha256(rows[j].tobytes()).hexdigest() != rec["layout_sha256"]:
            raise ValueError("Layout digest differs")
    sid = np.zeros((2, 50, 50), dtype=int)
    p = np.zeros((2, 50, 50, 9))
    p[..., :2] = .56
    sid[:, shell] = archive[prefix+"_shape_id"][loc]
    p[:, shell] = archive[prefix+"_params"][loc]
    return sid, p, shell


def replay(device, model, m):
    report = json.loads((DATA/"lattice_mfdco_results.json").read_text(encoding="utf8"))
    case = report["cases"][device+"_"+model]
    stage = case["selected"]-1
    with np.load(DATA/"lattice_mfdco_layouts.npz", allow_pickle=False) as raw:
        sid, p, shell = geometry(case, raw)
    with TemporaryDirectory() as folder:
        _, _, cap = archived_workflow(Path(folder))
        np.testing.assert_array_equal(cap.device_region_masks(*cap.unit_centroids_mm(), device)[1], shell)
        bg = background(cap, m)
        sdf = cap.build_assembled_tomas_sdf(sid[stage], p[stage], M_cell=m)
        sol = cap.solve_stokes_mac_two_basis(*sdf)
        ev = cap.evaluate_continuous_omnidirectional(sol, bg, device)
    ev["L_comb"] = np.hypot(ev["E_worst"], ev["J_core_spectral"])
    expected = case["M25"] if m == 25 else case["passes"][stage]["M20"]
    for name in ("E_worst", "J_core_spectral", "L_comb", "Ep_worst_mPa",
                 "polar_rot_deg", "polar_iso_gain", "C_matrix"):
        np.testing.assert_allclose(ev[name], expected[name], atol=1e-7, rtol=1e-6, err_msg=name)
    if not max(sol["rel_res"], bg["rel_res"]) < 1e-8:
        raise ArithmeticError("Stokes residual too large")
    print(device, model, "pass", stage+1, "M", m, "L", ev["L_comb"], "residual", sol["rel_res"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("model", choices=(*MODELS, *FULL_MODELS))
    parser.add_argument("--mesh", choices=(20, 25), type=int, default=25)
    args = parser.parse_args()
    replay(args.device, args.model, args.mesh)
