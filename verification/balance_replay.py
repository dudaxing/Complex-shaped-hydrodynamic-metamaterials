"""Independent fixed-cover cross experiments and frozen 53-state R6 replay."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from reproduction import geometry
from .balance_model import (PRIORITY, MESHES, DATA, read, SPECIAL,
                            anchor, historic, history, field, control, target, masks,
                            archived_workflow, metrics, couple, MODEL_DATA, write_table)
from .guard_replay import archive as archive53, replay
from .fab_generate import load

CROSS = tuple("plus5_short"+str(g) for g in (20, 40, 80, 160))
REFERENCES = ("fab", "joint", "secondary", "guard", "balance")


def crossings(root, folder=DATA):
    cap = archived_workflow(root/"trials")[2]
    logs = read(folder/"balance_front.csv")
    obs = read(folder/"balance_direct.csv")
    rows = []
    for d in PRIORITY:
        best, = [r["tag"] for r in logs if r["device"] == d and int(r["chosen"])]
        core, _, ext = masks(geometry, d)
        for arm in REFERENCES:
            tag = best if arm == "balance" else anchor(d, arm)
            pair = (load(root/f"best_{d}.npz")[d, "robust"] if arm == "balance" else historic()[d, tag])
            for m in MESHES:
                a = field(root, d, tag, pair, m, "plus5")
                ref = control(root.parent, m, "plus5")
                nominal = 2*control(root.parent, m, "nominal")
                if float(a["drag"]) != 3. or float(a["height_um"])+float(a["gap_um"]) != 1600.:
                    raise ValueError("Not a fixed 1600 um plate distance")
                for g, s in zip((20, 40, 80, 160), CROSS, strict=True):
                    u, b = (couple(q, 2., g/800.) for q in (a["fields"], ref))
                    r = metrics(u, b, nominal, core, ext, target(cap, d))
                    if s == SPECIAL:
                        old, = [q for q in obs if q["device"] == d and q["tag"] == tag
                                and int(q["mesh"]) == m and q["scenario"] == SPECIAL]
                        if a["key"] != old["key"] or not all(abs(float(old[k])-r[k]) < 1.e-10 for k in MODEL_DATA):
                            raise ArithmeticError("Crossed training state mismatch")
                    rows.append(dict(device=d, variant=arm, key=str(a["key"]), mesh=m, scenario=s,
                                     height_um=1600-g, gap_um=g, method="gap_from_MAC", group="cross",
                                     geometry="plus5", field_sha256=str(a["field_sha256"]),
                                     **{k: r[k] for k in MODEL_DATA}))
    return rows


def archive(root, folder=DATA):
    # Reuse the frozen study's source and height checks, isolating its output names.
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        archive53(root, PRIORITY, out, folder/"balance_winner_qa.csv", folder/"balance_direct.csv")
        rows = read(out/"guard_panel.csv")
        for q in rows:
            q["variant"] = "balance"
        write_table(folder/"balance_panel.csv", rows)
        write_table(folder/"balance_replay.csv", read(out/"guard_replay.csv"))
    write_table(folder/"balance_cross.csv", crossings(root, folder))


def serialized(root, dev, workers):
    """One writer per device. Wait for a concurrently running replay and verify its cache."""
    import time
    lock = root/f"replay_{dev}.lock"
    for _ in range(3600):
        try:
            claim = lock.open("x", encoding="ascii")
        except FileExistsError:
            time.sleep(3)
        else:
            break
    else:
        raise TimeoutError(lock)
    try:
        with claim:
            replay(root, dev, workers)
    finally:
        lock.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--phase", choices=("solve", "archive"), default="solve")
    p.add_argument("--devices", nargs="+", choices=PRIORITY, default=PRIORITY)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    root = a.root.resolve()
    if a.phase == "archive":
        archive(root)
    else:
        for d in a.devices:
            serialized(root, d, a.workers)
