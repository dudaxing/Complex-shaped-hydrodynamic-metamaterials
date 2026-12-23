"""Validate the two stages and archive the fixed-budget functional experiment."""
import argparse
from pathlib import Path
import numpy as np
from .guard_model import SLOTS, PRIORITY, names, reference
from .joint_catalog import domain
from .guard_select import (measure, predictions, frontier, load, read, write_table, geometry_id,
                           DATA, SOURCES, archived_workflow)
from .guard_refine import seed, proposal, EXTRA
from .fab_archive import write_npz, mac_controls
from .fab_qa import STATES


def harmonize(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return [{k: r.get(k, "") for k in keys} for r in rows]


def menu(root, dest):
    arrays, values, logs, steps, work = {}, {}, [], [], []
    libraries = {}
    for d in PRIORITY:
        sid, params, _, choices, _ = domain(root.parent/"Joint1", d)
        libraries.update({d+"__sid": sid, d+"__params": params, d+"__menu": choices})
        initial, search, factors, moves, z = predictions(root, d)
        refined, extra, calls, local, w = predictions(root, d, True)
        update = proposal(root, d)[1]
        for q in extra:
            q["slot"] = "update" if q["label"] == update["label"] else ""
            q["stage"] = 2
        rows = search+extra
        frontier(rows)
        for q in rows:
            q["stage"] = int(q["stage"])
        if len(rows) != 55 or len(factors+calls) != 354 or not np.array_equal(z[d+"__goal"], w[d+"__goal"]):
            raise ArithmeticError("Invalid local trace")
        arrays.update(initial)
        arrays.update(refined)
        values.update(z)
        values.update(w)
        logs.extend(rows)
        steps.extend(moves+local)
        work.extend(factors+calls)
    if len(arrays) != 330 or len(values) != 996:
        raise ValueError("Incomplete archive")
    np.savez_compressed(dest/"guard_domain.npz", **libraries)
    write_npz(dest/"guard_candidates.npz", arrays)
    np.savez_compressed(dest/"guard_observations.npz", **values)
    write_table(dest/"guard_search.csv", harmonize(logs))
    write_table(dest/"guard_factors.csv", work)
    write_table(dest/"guard_steps.csv", steps)


def quality(root, dest):
    checks = read(root/"qa1.csv")+read(root/"qa2.csv")
    pairs = load(dest/"guard_candidates.npz")
    digests = {k: geometry_id(*p) for k, p in pairs.items()}
    expected = {(*case, state) for case in pairs for state in STATES}
    for q in checks:
        case = q["device"], q["variant"]
        expected.remove((*case, q["geometry"]))
        if (q["layout_sha256"] != digests[case] or int(q["strict_ok"]) != 1 or int(q["qa_ok"]) != 1
                or not min(float(q[k]) for k in ("h_min_um", "g_min_um")) >= 80.-1.e-8):
            raise ValueError("Manufacturing violation")
    if expected:
        raise ValueError("Incomplete manufacturing audit")
    write_table(dest/"guard_candidates_qa.csv", checks)


def direct(root, dest):
    archived_workflow(root/"trials")
    winners, pairs, measurements, decisions, calls, limits = {}, {}, [], [], [], []
    for d in PRIORITY:
        if not (root/f"checked_{d}").exists():
            raise FileNotFoundError(d)
        refine = proposal(root, d)
        short, fields, front = measure(root, d, refine)
        base = seed(front)
        local = predictions(root, d, True)[1][0]
        if base["key"] != local["key"]:
            raise ValueError("Wrong direct anchor")
        current = load(root/f"best_{d}.npz")
        chosen, = [q for q in front if q["chosen"]]
        if (geometry_id(*current[d, "robust"]) != chosen["key"] or
                len(set(q["key"] for q in front)) != 7):
            raise ValueError("Winner or distinctness mismatch")
        for q in front:
            q["anchor"] = int(q is base)
        n, w, c = reference(d)
        limits.extend(dict(device=d, bound=k, value=float(v)) for k, v in zip(names(d), c, strict=True))
        pairs.update(short)
        winners.update(current)
        measurements.extend(fields)
        decisions.extend(front)
        trials = {k: v for k, v in short.items() if k[1] in (*SLOTS, "update")}
        calls.extend(mac_controls(root, "trials", trials, SOURCES))
        calls.extend(mac_controls(root, "checks", current, EXTRA))
        print(d, chosen["tag"], chosen["N"], chosen["W"], chosen["max_ratio"], flush=True)
    if len(calls) != 168 or len(measurements) != 420:
        raise ArithmeticError("Unexpected direct budget")
    write_npz(dest/"guard_winners.npz", winners)
    write_npz(dest/"guard_shortlist.npz", pairs)
    for name, table in (("direct", measurements), ("front", decisions), ("limits", limits), ("mac", calls)):
        write_table(dest/f"guard_{name}.csv", harmonize(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("menu", "quality", "direct", "all"))
    p.add_argument("--out", type=Path, default=DATA)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for func in (menu, quality, direct):
        if a.phase in ("all", func.__name__):
            func(a.root.resolve(), a.out)
