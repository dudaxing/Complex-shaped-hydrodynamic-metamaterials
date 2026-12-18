"""Post-study refinement of unresolved guard intervals. No new MAC solves."""
import argparse
from pathlib import Path
import numpy as np

from .collect_limit import read
from .limit_bound import bound
from .limit_guard import guard
from .limit_search import STAGES, menu, source_signature
from .limit_wall import MESH, measure
from .neighbor_fields import DATA, archived_workflow, target
from .port_search import ARMS, label
from .study_lattice_mfdco import dump


def refine(work, dev, b, stage):
    root = stage+"_"+label(dev, b)
    item = read(work/(root+"_guard.json"))
    last = item["history"][-1]
    if last["resolved"]:
        return
    if last["levels"] != [6, 6]:
        raise ValueError("unexpected iteration budget")
    j = item["proposal"]
    _, a, layouts = menu(work, dev, b, stage)
    goal = target(archived_workflow(work)[2], dev)
    hj = measure(work, dev, layouts[j], 20)[0]
    info, fields = {}, {}

    def request(g, steps):
        cache, values, errors = {}, [], []
        m = MESH[g]
        for k in (0, j):
            z, eps, records = bound(work, dev, layouts[k], m, cache, steps=steps)
            tag = f"{steps}_{m}_{k}"
            info[tag] = dict(bounds=eps.tolist(), diagnostics=records)
            fields[tag] = z
            values.append(z)
            errors.append(np.linalg.norm(eps))
        return values, errors

    chosen, history = guard(a["H0"], hj, goal, request, levels=(6, 8))
    np.testing.assert_allclose(history[0]["limits"], last["limits"], atol=1.e-11)
    return dict(proposal=j, selected=j if chosen else 0, logs=info, history=history), fields


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    root = p.parse_args().work.resolve()
    source_signature(root)
    report, responses = {}, {}
    for device, matched in ARMS:
        for s in STAGES:
            result = refine(root, device, matched, s)
            if result:
                name = s+"_"+label(device, matched)
                report[name] = result[0]
                responses.update({name+"_"+k: v for k, v in result[1].items()})
                print(name, result[0]["history"][-1]["limits"], flush=True)
    dump(DATA/"limit_extension.json", report)
    np.savez_compressed(DATA/"limit_extension.npz", **responses)
