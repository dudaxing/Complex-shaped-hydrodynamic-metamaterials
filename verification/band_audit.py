"""Score unselected conservative proposals only after the M20 decisions are frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .band_extra import check
from .band_study import extra, frozen, predict, sample, selected
from .collect_ports import assess
from .neighbor_fields import DATA, archived_workflow, mac_observation, norms, target
from .port_search import ARMS, label
from .study_lattice_mfdco import dump
from .study_ports import M, layouts


def collect(work, tasks):
    _, _, cap = archived_workflow(work)
    cases, fields = {}, {}
    for task in tasks:
        _, dev, matched = task
        name = label(dev, matched)
        choice = selected(task)
        lock = frozen(work, name)
        source, arrays, rows = layouts(*task)
        goal = target(cap, dev)
        observations, truth, times = [], [], {}
        for i, layout in enumerate(rows):
            f, met = mac_observation(work, dev, *layout, M)
            if i:
                ref = sample(*task, M, i)
                times[i] = ref["sec"]
                assert ref["key"] == source["rows"][i]["key"]
                np.testing.assert_allclose(met["L"], ref["metrics"]["L"], atol=1.e-13)
            else:
                np.testing.assert_allclose(f, arrays["H0"], atol=1.e-12)
            observations.append(f)
            truth.append(met)
        h = np.stack(observations)
        with np.load(work/f"{name}_port.npz") as a:
            predictions = predict(arrays["D"], a["Z6"], h[0])
        losses = np.array([r["L"] for r in truth])
        evaluation = {}
        for method, v in predictions.items():
            np.testing.assert_allclose([norms(f, goal)["L"] for f in v],
                                       [p["L"] for p in lock["predictions"][method]], atol=1.e-12)
            evaluation[method] = assess(v, h, goal, losses, lock["proposal"][method])
        assert evaluation["port6"]["accepted"] == choice["selected"]
        fields[name+"_H"] = h
        cases[name] = dict(sha256=lock["sha256"], keys=[r["key"] for r in source["rows"]],
                           M20=truth, seconds20=times, evaluation=evaluation)
    np.savez_compressed(DATA/"band_extra_audit.npz", **fields)
    dump(DATA/"band_extra_audit.json", dict(cases=cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="conservative experiment after M20 selection")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    work = args.work.resolve()
    check(work)
    tasks = [(work, *arm) for arm in ARMS]
    for arm in ARMS:
        if not (work/(label(*arm)+"_band_choice.json")).exists():
            p.error("finish all M20 decisions before the retrospective audit")
    proposals = [selected(task)["proposal"] for task in tasks]
    jobs = [(*t, M, i) for i in range(1, 7) for t, j in zip(tasks, proposals, strict=True) if i != j]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(extra, jobs))
    collect(work, tasks)
