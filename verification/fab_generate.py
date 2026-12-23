"""Manufacturing projection and feasible moves for the three-start MF-DCO refinement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np
from .tol_clearance import _pairs
from .tol_layouts import VARIANTS, load_layouts
from .tol_flow import GEOMETRY, SAMPLES
from .neighbor_fields import archived_workflow, geometry_id, persist, DEVICES

P0 = ("circ_rot", "comp_cloak")
ORDER = P0+tuple(x for x in DEVICES if x not in P0)
WIDTH = 80.20
GAP = 90.40
EXTENT = 380.50
STEP = .988


def save(path, layouts):
    persist(path, **{d+"__"+v+"__"+field: arr for (d, v), pair in layouts.items()
                     for field, arr in zip(("sid", "params"), pair, strict=True)})


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {tuple(name.split("__")[:2]): (f[name], f[name[:-3]+"params"])
                for name in f.files if name.endswith("__sid")}


def tile(k, p):
    return int(k), p.tobytes()


class Filter:
    """All dimensions and the neighbour graph are in micrometres."""
    def __init__(self, micro):
        from .tol_geometry import ProcessWall
        self.walls = [ProcessWall(micro, *pars, samples=SAMPLES) for pars in GEOMETRY.values()]
        self.vertices = {}
        self.bounds = {}
        self.width = {}
        self.edges = {}
        self.widths = {}

    def minimum(self, k, p):
        from .cad_readback import profile_thickness_um
        key = k, p[:2].tobytes(), p[3:].tobytes()
        if key not in self.widths:
            self.widths[key] = min(profile_thickness_um(k, .8*w.shape_local_polygon(k, p))
                                   for w in self.walls)
        return self.widths[key]

    def register(self, k, p):
        key = tile(k, p)
        if key not in self.bounds:
            c, s = np.cos(p[2]), np.sin(p[2])
            xy = 800*self.walls[0].shape_local_polygon(k, p) @ np.array([[c, s], [-s, c]])
            self.vertices[key] = xy
            self.bounds[key] = np.stack((xy.min(0), xy.max(0)))
        return key

    def project(self, k, par):
        p = par.copy()
        for _ in range(40):
            w = self.minimum(k, p)
            if not w > 0:
                raise ValueError("Degenerate feature")
            if w < WIDTH:
                p[1] *= max(1.003, min(1.25, (WIDTH+.15)/w))
                continue
            key = self.register(k, p)
            radius = abs(self.bounds[key]).max()
            if radius <= EXTENT:
                self.width[key] = w
                return p
            p[0] *= min(.999, (EXTENT-.15)/radius)
        raise ValueError(f"Unable to project {k} {par}")

    def safe(self, a, b, i, j):
        import shapely
        k = a, b, int(i), int(j)
        if k not in self.edges:
            shift = np.array([i, j])*800.
            lo, hi = self.bounds[a]
            low, high = self.bounds[b]+shift
            certified = np.max(np.maximum(low-hi, lo-high)) >= GAP
            if not certified:
                certified = shapely.Polygon(self.vertices[a]).distance(
                    shapely.Polygon(self.vertices[b]+shift)) >= GAP
            self.edges[k] = bool(certified)
        return self.edges[k]

    def layout(self, pair):
        sid, params = pair
        p = params.copy()
        keys = []
        for i, k in enumerate(sid.flat):
            x = p.reshape(-1, 9)[i]
            x[:] = self.project(int(k), x)
            keys.append(tile(k, x))
        edges = _pairs(sid.shape).T
        for it in range(35):
            bad = set()
            for u, v, i, j in edges:
                if not self.safe(keys[u], keys[v], i, j):
                    bad.update((u, v))
            if not bad:
                return (sid.copy(), p), it, min(self.width[k] for k in keys)
            for u in sorted(bad):
                x = p.reshape(-1, 9)[u]
                x[0] *= STEP
                k = int(sid.flat[u])
                x[:] = self.project(k, x)
                keys[u] = tile(k, x)
        raise ValueError("Neighbour projection did not converge")


def generate(job):
    root, dev, data = job
    start = perf_counter()
    gate = Filter(archived_workflow(root)[0])
    designs, rows = {}, []
    for v in VARIANTS:
        t = perf_counter()
        a = data[dev, v]
        b, loops, width = gate.layout(a)
        n = np.count_nonzero(np.any(b[1] != a[1], axis=-1))
        designs[dev, v] = b
        rows.append(dict(device=dev, variant=v, before=geometry_id(*a), after=geometry_id(*b),
                         width=width, passes=loops, modified=int(n), seconds=perf_counter()-t))
        print(dev, v, width, loops, n, round(perf_counter()-start, 2), flush=True)
    save(root/f"project_{dev}.npz", designs)
    (root/f"project_{dev}.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--devices", nargs="+", choices=DEVICES, default=ORDER)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    archived_workflow(root)
    data = load_layouts()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(root, d, {k: a for k, a in data.items() if k[0] == d}) for d in args.devices]
        list(pool.map(generate, jobs))
    save(root/"project.npz", {k: a for d in args.devices for k, a in load(root/f"project_{d}.npz").items()})


if __name__ == "__main__":
    main()
