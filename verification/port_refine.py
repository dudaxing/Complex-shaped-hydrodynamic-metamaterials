"""Third-mesh sensitivity of the two frozen six-mode designs for each device."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .neighbor_fields import DATA, DEVICES, bind, mac_observation, warm
from .port_search import ARMS, label
from .study_lattice_mfdco import dump
from .study_ports import audit, frozen, layouts


def selection(work, dev, matched):
    name = label(dev, matched)
    lock = frozen(work, name)
    trial = lock["proposal"]["port6"]
    record = json.loads((work/f"{name}_audit.json").read_text())
    score = record["M20"]
    i = trial if score[trial]["L"] <= score[0]["L"] else 0
    assert record["selected"]["port6"] == i
    return i


def collect(work):
    data, fields = {}, {}
    for dev, matched in ARMS:
        name = label(dev, matched)
        i = selection(work, dev, matched)
        info, _, rows = layouts(work, dev, matched)
        sample = json.loads((work/f"{name}_30_{i}.json").read_text())
        f, metrics = mac_observation(work, dev, *rows[i], 30)
        np.testing.assert_allclose(metrics["L"], sample["metrics"]["L"], atol=1.e-12)
        fields[f"{name}_M30_{i}"] = f
        data[name] = dict(selected=i, key=info["rows"][i]["key"], M30=metrics, sec=sample["sec"])
        print(name, i, metrics["L"])
    np.savez_compressed(DATA/"port_mfdco_M30.npz", **fields)
    dump(DATA/"port_mfdco_refinement.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--devices", nargs="+", choices=DEVICES)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect and args.devices:
        parser.error("--collect requires all devices")
    work = args.work.resolve()
    bind(work)
    if not args.collect:
        warm((work, None, 30))
        tasks = [(work, dev, flag, 30, selection(work, dev, flag))
                 for dev, flag in ARMS if not args.devices or dev in args.devices]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(audit, tasks))
    if not args.devices:
        collect(work)
