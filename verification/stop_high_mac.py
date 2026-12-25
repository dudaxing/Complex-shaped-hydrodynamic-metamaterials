"""Independent whole-device MAC refinements at previously identified critical spatial maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from . import active_mac as mac
from .active_model import DATA, frozen, load
from .tol_geometry import ProcessWall

REFINED = (50, 60)
CASES = {
    "comp_conc": ("minus2_background", (mac.BG, "inc", "refine", "lead")),
    "comp_rot": ("minus2_gradient", (mac.BG, "inc", "lead", "guard", "refine", "best")),
}


def identity():
    h = hashlib.sha256(mac.identity().encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@lru_cache(None)
def designs():
    return {**frozen(), **load(DATA/"active_shortlist.npz")}


def job(root, d, v, m, pair=None):
    name, tags = CASES[d]
    if m not in (*mac.MESHES, *REFINED) or not isinstance(m, (int, np.integer)):
        raise ValueError("Unknown mesh")
    if pair is None:
        if v not in tags:
            raise ValueError("Layout outside the historical challenge")
        pair = mac.fp.uniform() if v == mac.BG else designs()[d, v]
    else:
        if not v.startswith("next_"):
            raise ValueError("Additional layouts need distinct identifiers")
    # Validate the same geometry, process and controls as the published M40 job.
    # Only the actual mesh spacing, output namespace and solver identity change.
    if m in mac.MESHES:
        return mac.job(root, d, v, pair, m, name)
    _, _, meta = mac.job(root, d, v, pair, 40, name)
    path = mac.location(Path(root).resolve(), m, name, (d, v))
    return path, pair, dict(meta, mesh=m, identity=identity())


def verify(request):
    path, pair, meta = request
    d, v, m = meta["device"], meta["tag"], meta["mesh"]
    expected, _, current = job(path.parent, d, v, m, pair if v.startswith("next_") else None)
    if expected != path or meta != current or mac.geometry_id(*pair) != meta["key"]:
        raise ValueError("Changed code, geometry or mesh")


def read(request):
    if request[2]["mesh"] in mac.MESHES:
        return mac.read(request)
    verify(request)
    path, _, meta = request
    with np.load(path, allow_pickle=False) as f:
        mac.validate(f, meta)
        info = dict(device=meta["device"], variant=meta["tag"],
                    **{k: f[k].item() for k in ("mesh", "source", "state", "key", "identity", "field_sha256",
                        "seconds", "peak_mib", "ndof", "nnz", "sealed", "depth_um", "drag", "samples",
                        "map_sha256", "pardiso")}, residual=float(np.max(f["residuals"])),
                    residual_x=float(f["residuals"][0]), residual_y=float(f["residuals"][1]))
        return f["fields"], info


def run(request):
    verify(request)
    path, pair, meta = request
    if path.exists():
        return read(request)[1]
    m = meta["mesh"]
    if m not in REFINED:
        raise ValueError("Lower grids must be read from the existing survey")
    micro = mac.archived_workflow(path.parent)[0]
    start = perf_counter()
    shift = mac.offsets(meta["device"], meta["source"])
    lower, upper = np.unique(shift)
    phases = {i: ProcessWall(micro, float(delta), 0., 0., samples=mac.SAMPLES)
              for i, delta in enumerate((lower, upper))}
    grids = mac.assemble(phases, pair, m, (shift == upper).astype(int))
    sealed = mac._connected(grids)
    result = mac.solve(grids, m, meta["drag"])
    result.update(meta, seconds=perf_counter()-start, sealed=sealed,
                  field_sha256=mac._hash(result["fields"]))
    verify(request)
    mac.validate(result, meta)
    mac.persist(path, **result)
    print("done", path.name, round(result["seconds"], 1), result["ndof"], round(result["peak_mib"]), flush=True)
    return read(request)[1]


def schedule(root, mesh, workers, devices, added=None):
    root = root.resolve()
    mac.initialize(root)
    jobs = [job(root, d, v, mesh) for d in devices for v in CASES[d][1]]
    if added:
        jobs.extend(job(root, d, "next_"+v, mesh, pair) for (d, v), pair in added.items() if d in devices)
    if mesh not in REFINED or workers not in (1, 2) or len(jobs) != len({j[0] for j in jobs}):
        raise ValueError("Invalid refinement campaign")
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(run, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mesh", type=int, choices=REFINED, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    p.add_argument("--devices", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--added", type=Path)
    a = p.parse_args()
    schedule(a.root, a.mesh, a.workers, a.devices, load(a.added) if a.added else None)
