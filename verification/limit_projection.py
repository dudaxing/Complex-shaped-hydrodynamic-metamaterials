"""Check the frozen square calibration on other tensors and on fixed device anchors."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .collect_limit import read
from .limit_cell import periodic
from .limit_search import REF
from .limit_statistics import mag, rows, transport_weights
from .limit_wall import MESH
from .neighbor_fields import DATA, archived_workflow, norms
from .study_lattice_mfdco import dump


def cells():
    study = read(DATA/"limit_cell.json")
    w = transport_weights(REF, None)
    result = {"weights": {k: a.tolist() for k, a in w.items()}, "errors": {}}
    for name, rec in study["cells"].items():
        values = {a["m"]: a["K"] for a in rec["mac"]}
        y = np.array([values[m] for m in MESH])
        t = np.array(rec["reference"])
        result["errors"][name] = {k: np.linalg.norm(a@y.reshape(3, 4)-t.ravel())/np.linalg.norm(t)
                                  for k, a in w.items()}
    with TemporaryDirectory() as tmp:
        micro = archived_workflow(Path(tmp))[0]
        phase = {m: periodic(micro, "square", m)["mean"] for m in range(31, 46)}
    result["phase"] = phase
    result["closest"] = min(phase, key=lambda m: abs(phase[m]-REF))
    assert result["closest"] == 33
    dump(DATA/"limit_projection.json", result)


def anchors():
    summary = read(DATA/"limit_results.json")
    result = []
    with np.load(DATA/"limit_mac.npz") as z:
        for name, rec in summary["cases"].items():
            goal = np.array(rec["goal"])
            h = np.stack([z[f"{name}_{m}"][0] for m in MESH])
            for m in (33, 35, 40):
                assert rec["metrics"][str(m)][0]["i"] == 0
                ref = z[f"{name}_{m}"][0]
                a = norms(ref, goal)["L"]
                k = summary["backgrounds"][str(m)]["periodic"]
                for target, w in (("mesh", transport_weights(k, m)),
                                  ("limit", transport_weights(REF, None))):
                    for method, weights in w.items():
                        pred = np.tensordot(weights, h, axes=1)
                        p = norms(pred, goal)["L"]
                        result.append(dict(arm=name, mesh=m, prediction=target, method=method,
                                           predicted=p, actual=a, abs_L=abs(p-a), field=mag(pred-ref)))
    rows("limit_anchors.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells-only", action="store_true")
    args = p.parse_args()
    cells()
    if not args.cells_only:
        anchors()
