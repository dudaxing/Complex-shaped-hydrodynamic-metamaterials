"""Post hoc ordered two-step decomposition at both wall offsets and both grids."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import time
import numpy as np
from reproduction import geometry
from .coop_model import ORDER, MESHES, ARMS, DATA, frozen, folder, load, read
from .balance_model import function, write_table, masks, STATES
from .floor_panel import fp
from .fab_mac import task, pending, archived_workflow, geometry_id, location
from .fab_archive import write_npz
from .fab_qa import evaluate

WALLS = ("nominal", "plus5")
POINTS = (0, 1, 4, 5)


def stages(base, d, a):
    root = folder(base, a)
    front = read(root/f"front_{d}.csv")
    first, = [r for r in front if r["tag"] == "trial"]
    origin = first["label"].split("_")[0]
    c = frozen()[d, origin]
    t, f = [load(root/f"{k}_{d}.npz")[d, k] for k in ("trial", "refine")]
    diff = lambda x, y: (x[0] != y[0]) | (x[1] != y[1]).any(axis=-1)
    A, B = diff(c, t), diff(t, f)
    y = tuple(x.copy() for x in c)
    for arr, new in zip(y, f, strict=True):
        arr[B] = new[B]
    return y, dict(device=d, arm=a, origin=origin, count_A=A.sum(), count_B=B.sum(),
                   overlap=(A & B).sum(), key=geometry_id(*y), key_c=geometry_id(*c),
                   key_t=geometry_id(*t), key_f=geometry_id(*f))


def directory(base):
    return base.with_name(base.name+"_second")


def compute(base, workers, wait):
    root = directory(base)
    archived_workflow(root)
    order = ("circ_cloak", *(d for d in ORDER if d != "circ_cloak"))
    with ProcessPoolExecutor(workers) as pool:
        for d in order:
            while not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
                if not wait:
                    raise FileNotFoundError(d)
                time.sleep(6)
            pairs = {(d, a): stages(base, d, a)[0] for a in ARMS}
            jobs = pending(root, pairs, MESHES, WALLS)
            # Interleave both grids to bound memory.
            jobs.sort(key=lambda q: (q[2]["tag"], q[2]["state"], -q[2]["mesh"]))
            list(pool.map(task, jobs))
            if pending(root, pairs, MESHES, WALLS):
                raise ValueError("Incomplete factorial control")
            print("verified", d, flush=True)
    (root/"done").write_text("complete", encoding="ascii")


def publish(base, dest=DATA):
    root = directory(base)
    groups = {(d, a): stages(base, d, a) for d in ORDER for a in ARMS}
    pairs = {key: item[0] for key, item in groups.items()}
    if pending(root, pairs, MESHES, WALLS):
        raise FileNotFoundError("Missing factorial controls")
    write_npz(dest/"coop_second.npz", pairs)
    qa = evaluate(pairs, workers=2)
    write_table(dest/"coop_second_qa.csv", qa)
    ledger, records = [], []
    with np.load(DATA/"floor_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in ORDER}
    controls = {(m, s): fp.control(base.parent, m, s) for m in MESHES for s in WALLS}
    for (d, a), (pair, meta) in groups.items():
        samples = read(folder(base, a)/f"direct_{d}.csv")
        rows = {(q["tag"], int(q["mesh"]), q["scenario"]): q for q in samples}
        core, _, ext = masks(geometry, d)
        checks = [r for r in qa if (r["device"], r["variant"]) == (d, a)]
        if len(checks) != 30 or any(r["layout_sha256"] != meta["key"] for r in checks):
            raise ValueError("Missing factorial geometry")
        passed = min(int(r["strict_ok"]) for r in checks)
        for m in MESHES:
            for s in WALLS:
                with np.load(location(root, m, s, (d, a))) as f:
                    ledger.append(dict(**meta, mesh=m, state=s, residual=max(f["residuals"]), **{
                        k: f[k].item() for k in ("seconds", "sealed", "ndof", "peak_mib", "field_sha256", "identity")}))
                    for j in POINTS:
                        if STATES[j//4*4] != s:
                            continue
                        gap = .2 if j%2 else 0.
                        u, bg = (fp.couple(x, 2., gap) for x in (f["fields"], controls[m, s]))
                        B = fp.metrics(u, bg, 2*controls[m, "nominal"], core, ext, goals[d])
                        B["F"] = function(d, B["E"], B["angle_deg"], B["gain"])
                        C, A, AB = (rows[t, m, STATES[j]] for t in (meta["origin"], "trial", "refine"))
                        r = dict(**meta, mesh=m, scenario=STATES[j], qa_ok=passed)
                        for k in ("L", "F", "E", "J", "gain"):
                            c, x, y, z = (float(q[k]) for q in (C, A, B, AB))
                            r.update({k+"_base": c, k+"_A": x, k+"_B": y, k+"_AB": z,
                                      k+"_interaction": z-x-y+c, k+"_first": x-c, k+"_second": y-c,
                                      k+"_net": z-c})
                        records.append(r)
    write_table(dest/"coop_second_mac.csv", ledger)
    write_table(dest/"coop_interaction.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers, args.wait)
    if args.phase != "solve":
        publish(args.base.resolve())
