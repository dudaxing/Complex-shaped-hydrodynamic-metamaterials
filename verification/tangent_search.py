"""Three feasible starts are pilots for the second MF-DCO search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .band_conserve import proposed
from .grid_policy import losses
from .limit_ports import Responses
from .limit_search import extend, factory, source_signature
from .limit_wall import MESH, measure
from .neighbor_fields import archived_workflow, geometry_id, masks, norms, persist
from .neighbor_search import rebuild
from .port_search import ARMS, catalog, label, search
from .study_lattice_mfdco import dump
from .tangent_model import fit, predict, scale

STAGES = ("plain", "early", "split", "integral", "mixed")


def bind(work):
    source_signature(work)
    sig = {k: hashlib.sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()
           for k in ("tangent_model", "tangent_search")}
    file = work/"tangent_source.json"
    if file.exists():
        if sig != json.loads(file.read_text()):
            raise ValueError("change of layout model, start a fresh search directory")
    else:
        dump(file, sig)


def prefix(stage):
    return "t_"+stage+"_"  # separate from the previous limit study


def path(work, name, stage, what):
    return work/(prefix(stage)+name+"_"+what)


class Strategy:
    def __init__(self, work, dev, mode):
        self.work, self.dev, self.mode = work, dev, mode
        self.port = Responses(work, dev)
        self.groups = []

    def observe(self, folder, dev, sid, p, m):
        if hasattr(self, "key") or m != 20:
            raise RuntimeError("only one MAC observation in generation")
        self.key = geometry_id(sid, p)
        hit = (folder/f"snap_{m}_{self.key}.npz").is_file()
        h, met = measure(folder, dev, (sid, p), m)
        return h, met, hit

    def initialize(self, h0, goal, win, records):
        self.h0, self.goal, self.win = h0, goal, win
        d = self.d = np.stack([r["D"] for r in records])
        ids = self.ids = np.stack([r["idx"] for r in records])
        self.var = scale(d, win)
        db = catalog(self.work)[0]
        shell = masks(archived_workflow(self.work)[2], self.dev)[1]
        pilots = [rebuild(db, shell, i) for i in ids]
        self.keys = [geometry_id(*l) for l in pilots]
        if self.keys[win] != self.key or len(set(self.keys)) != 3:
            raise ValueError("expected three distinct pilots including the anchor")
        t = perf_counter()
        z = self.z = np.stack([[self.port.at(l, m) for l in pilots] for m in MESH])
        self.elapsed = perf_counter()-t
        self.original, self.old_base = factory(h0, goal, d[win], d, z[:, win])
        self.frame, self.res = fit(ids, d, z, win, self.var)
        self.bias = h0-d[win]
        self.center = h0+(z[:, win]-z[0, win])
        self.new_base = losses(extend(h0+(z-z[0, win])), goal).min(axis=1)
        for i in range(3):
            v, radius = predict(self.frame, self.res, ids[i], d[i])
            np.testing.assert_allclose(v, z[:, i]-z[:, win], atol=1.e-10)
            assert radius < 1.e-5

    def evaluate(self, seed, f, idx):
        if self.mode == "plain" or (self.mode in ("split", "mixed") and seed == self.win):
            return norms(f, self.goal)["L"]
        if self.mode in ("early", "split"):
            return self.original(f)
        delta, radius = predict(self.frame, self.res, idx, f-self.bias)
        self.groups.append(float(radius))
        values = losses(extend(self.center+delta)[:, None], self.goal)[:, 0]
        return float(np.max(values-self.new_base))


def generate(task):
    work, dev, matched, stage = task
    name = label(dev, matched)
    final = path(work, name, stage, "menu.json")
    if final.exists():
        if "generation" not in json.loads(final.read_text()):
            raise ValueError("interrupted search")
        return
    s = Strategy(work, dev, stage)
    search((work, dev, matched), design=proposed, prefix=prefix(stage),
           observation=s.observe, strategy=s)
    result = json.loads(final.read_text())
    persist(path(work, name, stage, "pilots.npz"), idx=s.ids, D=s.d, z=s.z)
    result["generation"] = dict(stage=stage, anchor=int(s.win), keys=s.keys, scale=s.var,
        r6=s.port.calls(), gram=s.frame.gram.tolist(), plain_ref=s.old_base.tolist(),
        integrated_ref=s.new_base.tolist(), distance=s.groups, pilot_sec=s.elapsed)
    dump(final, result)


def load(work, dev, matched, stage):
    name = label(dev, matched)
    info = json.loads(path(work, name, stage, "menu.json").read_text())
    assert info["generation"]["stage"] == stage
    with np.load(path(work, name, stage, "menu.npz")) as ar:
        ar = dict(ar)
    with np.load(path(work, name, stage, "pilots.npz")) as pilots:
        pilots = dict(pilots)
    keys = [row["key"] for row in info["rows"]]
    ip = []
    for i, key in enumerate(info["generation"]["keys"]):
        if key not in keys:
            keys.append(key)
            for k in ("idx", "D"):
                ar[k] = np.concatenate((ar[k], pilots[k][i:i+1]))
        ip.append(keys.index(key))
    np.testing.assert_array_equal(ar["idx"][ip], pilots["idx"])
    np.testing.assert_allclose(ar["D"][ip], pilots["D"], atol=1.e-11)
    shell = masks(archived_workflow(work)[2], dev)[1]
    db = catalog(work)[0]
    layouts = [rebuild(db, shell, idx) for idx in ar["idx"]]
    assert keys == [geometry_id(*l) for l in layouts] and len(set(keys)) == len(keys)
    return info, ar, ip, keys, layouts


def group(task):
    work, dev, matched = task
    for stage in STAGES:
        generate((work, dev, matched, stage))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    w = args.work.resolve()
    bind(w)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(group, [(w, *x) for x in ARMS]))
