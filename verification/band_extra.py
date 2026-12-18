"""Paired conservative-column follow-up. No full solves for unselected proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from .band_conserve import proposed
from .band_study import design, extra
from .neighbor_fields import DEVICES, bind, warm
from .port_search import check_sources, prepare, search
from .study_lattice_mfdco import dump


def check(work):
    bind(work)
    check_sources(work)
    manifest = work/"conservative.json"
    sig = {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
           for p in ("band_rule.py", "band_conserve.py", "band_study.py")}
    if manifest.is_file():
        if json.loads(manifest.read_text()) != sig:
            raise ValueError("use a new directory for different column rules")
    elif any(work.glob("*_menu.json")) or (work/"finite_band.json").exists():
        raise ValueError("use a separate directory for the conservative experiment")
    else:
        dump(manifest, sig)


def run(task):
    search(task, design=proposed)
    return design(task)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--devices", nargs="+", choices=DEVICES)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--step", choices=("run", "design", "fine", "collect"), default="run")
    args = p.parse_args()
    work = args.work.resolve()
    check(work)
    if args.prepare:
        prepare(work)
        for m in (20, 25, 30):
            warm((work, None, m))
    order = ("circ_rot", "comp_cloak", "comp_conc", "circ_cloak", "circ_conc", "comp_rot")
    tasks = [(work, dev, b) for dev in (args.devices or order) for b in (False, True)]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step in ("design", "run"):
            list(pool.map(run, tasks))
        if args.step in ("run", "fine"):
            list(pool.map(extra, [(*t, m, None) for m in (30, 25) for t in tasks]))
    if args.step == "collect":
        if args.devices:
            p.error("collect requires all devices")
        from .collect_conservative import collect
        collect(work)
