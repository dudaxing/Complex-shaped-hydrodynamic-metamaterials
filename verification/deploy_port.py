"""One production budget, with no audit of the remaining five proposals."""
import argparse
from pathlib import Path

import numpy as np

from .neighbor_fields import DEVICES, archived_workflow, bind, mac_observation, norms, persist, target
from .neighbor_fields import masks
from .port_search import check_sources, label, prepare, search
from .study_lattice_mfdco import dump
from .study_ports import M, evaluate, layouts


def deploy(work, dev, matched, order=6, predict_only=False):
    bind(work)
    check_sources(work)
    if not (work/"catalog"/"deployed.npy").exists():
        prepare(work)
    search((work, dev, matched))
    micro, _, cap = archived_workflow(work)
    info, arrays, rows = layouts(work, dev, matched)
    z, diagnostics, bg = evaluate(micro, masks(cap, dev), rows, order)
    forecast = arrays["H0"]+(z-z[0])
    pred = [norms(f, target(cap, dev)) for f in forecast]
    j = 1+int(np.argmin([met["L"] for met in pred[1:]]))
    prefix = label(dev, matched)+f"_deploy{order}"
    plan = dict(mesh=M, order=order, keys=[r["key"] for r in info["rows"]],
                proposal=j, predictions=pred, diagnostics=diagnostics, background=bg)
    dump(work/f"{prefix}_prediction.json", plan)
    print("Proposed", j, pred[j])
    if predict_only:
        return plan
    _, trial = mac_observation(work, dev, *rows[j], M)
    i = j if trial["L"] <= info["anchor"]["L"] else 0
    result = dict(selected=i, layout=info["rows"][i], anchor=info["anchor"], trial=trial)
    dump(work/f"{prefix}_selected.json", result)
    persist(work/f"{prefix}_layout.npz", sid=rows[i][0], params=rows[i][1], idx=arrays["idx"][i])
    print("Selected", i, result["layout"]["key"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--order", type=int, choices=(4, 6), default=6)
    parser.add_argument("--predict-only", action="store_true",
                        help="stop after the anchor and the reduced ranking")
    args = parser.parse_args()
    deploy(args.work.resolve(), args.device, args.matched, args.order, args.predict_only)
