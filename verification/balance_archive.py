"""Validate the two stages and archive the fixed-budget functional experiment."""
import argparse
from pathlib import Path
import numpy as np
from .balance_model import SLOTS, PRIORITY, names, limits
from .joint_catalog import domain
from .balance_select import (measure, predictions, fronts, load, read, write_table, geometry_id,
                           DATA, SOURCES, archived_workflow)
from .balance_feedback import seed
from .joint_select import EXTRA
from .fab_archive import write_npz, mac_controls
from .fab_qa import STATES


def harmonize(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return [{k: r.get(k, "") for k in keys} for r in rows]


def menu(root, dest):
    arrays, values, logs, steps, work = {}, {}, [], [], []
    for d in PRIORITY:
        sid, params, _, choices, _ = domain(root.parent/"Joint1", d)
        with np.load(DATA/"guard_domain.npz") as f:
            for k, arr in (("sid", sid), ("params", params), ("menu", choices)):
                np.testing.assert_array_equal(arr, f[d+"__"+k])
        initial, search, factors, moves, z = predictions(root, d)
        refined, extra, calls, local, w = predictions(root, d, True)
        for q in extra:
            q["stage"] = 2
        rows = search+extra
        fronts(rows)
        for q in rows:
            q["stage"] = int(q["stage"])
        if len(rows) != 67 or len(factors+calls) != 426 or not np.array_equal(z[d+"__goal"], w[d+"__goal"]):
            raise ArithmeticError("Invalid local trace")
        arrays.update(initial)
        arrays.update(refined)
        values.update(z)
        values.update(w)
        logs.extend(rows)
        steps.extend(moves+local)
        work.extend(factors+calls)
    if len(arrays) != 402 or len(values) != 1212:
        raise ValueError("Incomplete archive")
    write_npz(dest/"balance_candidates.npz", arrays)
    np.savez_compressed(dest/"balance_observations.npz", **values)
    write_table(dest/"balance_search.csv", harmonize(logs))
    write_table(dest/"balance_factors.csv", work)
    write_table(dest/"balance_steps.csv", steps)


def quality(root, dest):
    checks = read(root/"qa.csv")
    pairs = load(dest/"balance_candidates.npz")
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
    write_table(dest/"balance_candidates_qa.csv", checks)


def direct(root, dest):
    archived_workflow(root/"trials")
    winners, pairs, measurements, decisions, calls, bounds = {}, {}, [], [], [], []
    for d in PRIORITY:
        if not (root/f"checks_done_{d}").exists():
            raise FileNotFoundError(d)
        short, fields, front = measure(root, d)
        base = seed(d, front)
        local = predictions(root, d, True)[1][0]
        if base["key"] != local["key"]:
            raise ValueError("Wrong direct anchor")
        current = load(root/f"best_{d}.npz")
        chosen, = [q for q in front if q["chosen"]]
        if (geometry_id(*current[d, "robust"]) != chosen["key"] or
                len(set(q["key"] for q in front)) != 11):
            raise ValueError("Winner or distinctness mismatch")
        for q in front:
            q["anchor"] = int(q is base)
        c, n, w, ideal, _ = limits(d)
        bounds.extend(dict(device=d, bound=k, value=float(v)) for k, v in
                      zip(names(d)+["N", "Wguard", "Wideal"], [*c, n, w, ideal], strict=True))
        pairs.update(short)
        winners.update(current)
        measurements.extend(fields)
        decisions.extend(front)
        trials = {k: v for k, v in short.items() if k[1] in (*SLOTS, "local")}
        calls.extend(mac_controls(root, "trials", trials, SOURCES))
        calls.extend(mac_controls(root, "checks", current, EXTRA))
        print(d, chosen["tag"], chosen["N"], chosen["W"], chosen["max_ratio"], flush=True)
    if len(calls) != 168 or len(measurements) != 792:
        raise ArithmeticError("Unexpected direct budget")
    write_npz(dest/"balance_winners.npz", winners)
    write_npz(dest/"balance_shortlist.npz", pairs)
    for name, table in (("direct", measurements), ("front", decisions), ("limits", bounds), ("mac", calls)):
        write_table(dest/f"balance_{name}.csv", harmonize(table))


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
