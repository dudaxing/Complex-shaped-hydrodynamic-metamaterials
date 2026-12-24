"""Post-selection joint-wall challenge. Dedicated independent MAC channel, no search feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from reproduction import geometry
from .bridge_model import ORDER, MESHES, STARTS, ARMS, SLOTS, DATA, frozen, folder, load
from .balance_model import function, write_table, masks
from .floor_panel import fp
from .fab_mac import task, pending, archived_workflow, geometry_id, location

STATE = "mix_plus"
EXTRA = (STATE,)


def directory(base):
    return base.with_name(base.name+"_holdout")


def designs(base, d):
    pairs = {(d, v): frozen()[d, v] for v in STARTS}
    for a in ARMS:
        for t in SLOTS:
            pairs[d, a+"_"+t] = load(folder(base, a)/f"{t}_{d}.npz")[d, t]
    return pairs


def compute(base, workers, wait):
    root = directory(base)
    archived_workflow(root)
    with ProcessPoolExecutor(workers) as pool:
        def run(group):
            jobs = pending(root, group, MESHES, (STATE,))
            jobs.sort(key=lambda q: -q[2]["mesh"])
            list(pool.map(task, jobs))
            if pending(root, group, MESHES, (STATE,)):
                raise ValueError("Incomplete supplementary MAC evaluation")

        run({fp.BG: fp.uniform()})
        for d in ORDER:
            while not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
                if not wait:
                    raise FileNotFoundError(d)
                time.sleep(6)
            run(designs(base, d))
            print("checked", d, flush=True)
    (root/"done").write_text("complete", encoding="ascii")


def publish(base, dest=DATA):
    root = directory(base)
    jobs = {fp.BG: fp.uniform()}
    for d in ORDER:
        jobs.update(designs(base, d))
    if pending(root, jobs, MESHES, (STATE,)):
        raise FileNotFoundError("Incomplete extra channel")
    results, cost = [], []
    with np.load(dest/"bridge_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in ORDER}
    for m in MESHES:
        with np.load(location(root, m, STATE, fp.BG)) as f:
            control = f["fields"]
        nominal = fp.control(base.parent, m, "nominal")
        for (d, tag), pair in jobs.items():
            with np.load(location(root, m, STATE, (d, tag))) as f:
                key = geometry_id(*pair)
                cost.append(dict(device=d, variant=tag, mesh=m, key=key, state=STATE,
                                 residual=max(f["residuals"]), **{k: f[k].item() for k in
                                 ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256", "identity")}))
                if (d, tag) == fp.BG:
                    continue
                core, _, ext = masks(geometry, d)
                for s in EXTRA:
                    _, src, h, g, _ = fp.SCENARIOS[s]
                    if h+g != 1600 or src != STATE:
                        raise ValueError("Changed plus profile")
                    u, ref = (fp.couple(x, 1600/800., g/800.) for x in (f["fields"], control))
                    row = fp.metrics(u, ref, 2*nominal, core, ext, goals[d])
                    results.append(dict(device=d, variant=tag, mesh=m, key=key, scenario=s,
                                        b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                                        F=function(d, row["E"], row["angle_deg"], row["gain"]),
                                        **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    write_table(dest/"bridge_holdout.csv", results)
    write_table(dest/"bridge_holdout_mac.csv", cost)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers, args.wait)
    if args.phase != "solve":
        publish(args.base.resolve())
