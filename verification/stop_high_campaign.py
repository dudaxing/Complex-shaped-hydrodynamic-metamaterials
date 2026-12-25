"""Prepare independent MAC controls and cross-check the previous shortlist."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import active_mac as mac
from .active_model import NEW, DATA, geometry_id, load
from .stop_high_mac import CASES, REFINED, job, schedule


def lower(root, workers):
    """Fill the M40 hole for the old complex rotator, including repeat controls."""
    root = root.resolve()
    mac.initialize(root)
    d = "comp_rot"
    jobs = [job(root, d, v, 40) for v in CASES[d][1]]
    if workers not in (1, 2):
        raise ValueError("Expected 1 or 2 workers")
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(mac.run, jobs))


def additions(devices, live=None, release=DATA/"stop_shortlist.npz"):
    """Read only the frozen geometry. No observations are needed to choose a job."""
    pairs = {}
    if live is not None:
        from .stop_batch import layouts
        live = live.resolve()
        for d in devices:
            if not (live/f"frozen_{d}").is_file():
                raise ValueError("New search is still in progress")
            pairs.update(layouts(live, d))
    else:
        cache = load(release)
        pairs = {(d, v): cache[d, v] for d in devices for v in NEW}
    if set(pairs) != {(d, v) for d in devices for v in NEW}:
        raise ValueError("Missing frozen nominations")
    if len({geometry_id(*x) for x in pairs.values()}) != len(pairs):
        raise ValueError("Reused nominations")
    return pairs


def run(root, workers, stage, devices, live):
    if stage == "lower":
        return lower(root, workers)
    case, mesh = stage.split("_")
    if case not in ("legacy", "extended") or int(mesh) not in REFINED:
        raise ValueError("Unknown refinement stage")
    extra = additions(devices, live) if case == "extended" else None
    return schedule(root, int(mesh), workers, devices, extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--stage", choices=("lower", "legacy_50", "legacy_60", "extended_50", "extended_60"),
                   required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    p.add_argument("--devices", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--live", type=Path)
    a = p.parse_args()
    run(a.root, a.workers, a.stage, a.devices, a.live)
