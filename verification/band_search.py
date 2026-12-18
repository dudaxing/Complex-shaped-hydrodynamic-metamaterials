"""Budget-paired two-stage search with mixed finite-layer cell targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .band_rule import proposed
from .neighbor_fields import DEVICES, bind, warm
from .port_search import check_sources, prepare, search
from .study_lattice_mfdco import dump


def check_work(work):
    import hashlib
    import json
    bind(work)
    check_sources(work)
    path = work/"finite_band.json"
    sig = dict(rule=hashlib.sha256(Path(__file__).with_name("band_rule.py").read_bytes()).hexdigest())
    if path.exists():
        if json.loads(path.read_text()) != sig:
            raise ValueError("finite-band rule changed, choose a fresh directory")
    elif any(work.glob("*_menu.json")) or (work/"conservative.json").exists():
        raise ValueError("use a separate directory for the first-layer experiment")
    else:
        dump(path, sig)


def run(task):
    search(task, design=proposed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--devices", nargs="+", choices=DEVICES)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    work = args.work.resolve()
    check_work(work)
    if args.prepare:
        prepare(work)
        for m in (20, 25, 30):
            warm((work, None, m))
    order = ("comp_cloak", "circ_rot", "comp_conc", "comp_rot", "circ_cloak", "circ_conc")
    tasks = [(work, dev, arm) for dev in (args.devices or order) for arm in (False, True)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, tasks))
