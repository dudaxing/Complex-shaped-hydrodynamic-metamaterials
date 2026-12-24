"""Publish the matched three-arm experiment and audit the raw MAC files."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .reserve_model import (ORDER, ARMS, SLOTS, DATA, STARTS, EPS, origin, history, scale, MESHES, folder)
from .reserve_fields import jobs, location
from .reserve_select import (trace, domain, load, measure, geometry_id, SOURCES, write_table)
from .joint_select import EXTRA
from .balance_archive import harmonize
from .fab_archive import write_npz
from .fab_qa import STATES, load_layouts, evaluate


def mac_controls(root, role, designs, states):
    if jobs(root/role, designs, states):
        raise ValueError(f"Incomplete MAC records in {role}")
    rows = []
    for (dev, v), pair in designs.items():
        for m in MESHES:
            for s in states:
                path = location(root/role, m, s, (dev, v))
                with np.load(path, allow_pickle=False) as f:
                    if f["key"].item() != geometry_id(*pair):
                        raise ValueError("MAC geometry")
                    row = dict(device=dev, role=role, tag=v, mesh=m, state=s,
                               residual_x=f["residuals"][0], residual_y=f["residuals"][1])
                    for name in ("key", "identity", "field_sha256", "ndof", "nnz", "sealed",
                                 "drag", "height_um", "gap_um", "peak_mib", "seconds", "pardiso"):
                        row[name] = f[name].item()
                    row["map_sha256"] = f["map_sha256"].item() if "map_sha256" in f else ""
                    rows.append(row)
    return rows


def read_arm(base, a, devices):
    root = folder(base, a)
    direct, front, calls = [], [], []
    for d in devices:
        if not (root/f"done_{d}").is_file():
            raise FileNotFoundError(d)
        pairs, shots, rows = measure(root, d, a)
        chosen, = [q for q in rows if q["chosen"]]
        current = load(root/f"best_{d}.npz")
        if geometry_id(*current[d, "robust"]) != chosen["key"]:
            raise ValueError("Selected layout")
        trials = {(d, t): pairs[d, t] for t in SLOTS}
        for role, layouts, channels in (("trials", trials, SOURCES), ("checks", trials, EXTRA)):
            calls.extend(dict(q, arm=a) for q in mac_controls(root, role, layouts, channels))
        direct.extend(shots)
        front.extend(rows)
    return direct, front, calls


def publish(base, dest=DATA, devices=ORDER):
    arrays, obs, winners, nominees, updates = {}, {}, {}, {}, {}
    ledger = {k: [] for k in ("direct", "front", "mac", "search", "steps", "factors", "limits")}
    for d in devices:
        sid, params, _, menu, _ = domain(base.parent/"Joint1", d)
        with np.load(DATA/"floor_observations.npz", allow_pickle=False) as old:
            obs[d+"__goal"] = old[d+"__goal"]
        with np.load(DATA/"guard_domain.npz", allow_pickle=False) as f:
            for k, arr in (("sid", sid), ("params", params), ("menu", menu)):
                np.testing.assert_array_equal(f[d+"__"+k], arr)
        for q in history(d, "inc", "panel"):
            ledger["limits"].append(dict(device=d, mesh=int(q["mesh"]), scenario=q["scenario"],
                                         L=float(q["L"]), F=float(q["F"]), speed=scale(q["scenario"]),
                                         eps=EPS, origin=origin(d, "inc"), key=q["key"]))
    for a in ARMS:
        root = folder(base, a)
        with ProcessPoolExecutor(1) as pool:
            direct, front, calls = pool.submit(read_arm, base, a, devices).result()
        ledger["direct"].extend(direct)
        ledger["front"].extend(front)
        ledger["mac"].extend(calls)
        for d in devices:
            for name in (*STARTS, "feedback"):
                rec = json.loads((root/f"run_{d}_{name}.json").read_text(encoding="utf8"))
                for k, v in rec["batch"].items():
                    updates[f"{d}__{a}__{name}__{k}"] = np.array(v)
                if not all(r[3] == 38 and np.isfinite(r[2]) for r in rec["batch"]["ledger"]):
                    raise ValueError("Projected update")
            winners[d, a] = load(root/f"best_{d}.npz")[d, "robust"]
            for second in (False, True):
                pairs, log, steps, factors, z = trace(root, d, a, second)
                row, = [q for q in log if q["slot"]]
                nominees[d, a+"_"+row["slot"]] = pairs[d, a+"_"+row["label"]]
                if d+"__goal" in obs:
                    np.testing.assert_array_equal(obs[d+"__goal"], z[d+"__goal"])
                arrays.update(pairs)
                obs.update(z)
                ledger["search"].extend(log)
                ledger["steps"].extend(steps)
                ledger["factors"].extend(factors)
    n = len(ARMS)*len(devices)
    if (len(arrays), len(obs), len(winners), len(nominees)) != (40*n, 120*n+len(devices), n, 2*n):
        raise ValueError("Incomplete traces")
    for k, m in (("search", 40), ("front", 5), ("direct", 90), ("mac", 28), ("factors", 480)):
        if len(ledger[k]) != m*n:
            raise ValueError(k)
    dest.mkdir(exist_ok=True, parents=True)
    for k, data in (("candidates", arrays), ("winners", winners), ("shortlist", nominees)):
        write_npz(dest/f"reserve_{k}.npz", data)
    if len(updates) != 24*n:
        raise ValueError("Update coverage")
    np.savez_compressed(dest/"reserve_updates.npz", **updates)
    np.savez_compressed(dest/"reserve_observations.npz", **obs)
    for k, rows in ledger.items():
        write_table(dest/f"reserve_{k}.csv", harmonize(rows))
    print({k: len(rows) for k, rows in ledger.items()}, flush=True)


def checks(dest, workers):
    for name, tag in (("candidates", "candidates"), ("winners", "winner"), ("shortlist", "shortlist")):
        pairs = load_layouts(dest/f"reserve_{name}.npz")
        rows = evaluate(pairs, workers=workers)
        keys = {key: geometry_id(*pair) for key, pair in pairs.items()}
        expected = {(*case, state) for case in pairs for state in STATES}
        for r in rows:
            pair = r["device"], r["variant"]
            expected.remove((*pair, r["geometry"]))
            if (r["layout_sha256"] != keys[pair] or int(r["qa_ok"]) != 1 or int(r["strict_ok"]) != 1
                    or not min(float(r[k]) for k in ("h_min_um", "g_min_um")) >= 80.-1.e-8):
                raise ValueError(f"Manufacturing violation: {r}")
        if expected:
            raise ValueError("Missing manufacturing record")
        write_table(dest/f"reserve_{tag}_qa.csv", rows)
        print(name, "QA", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--phase", choices=["data", "checks", "all"], default="all")
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if list(args.devices) != list(ORDER) and args.out.resolve() == DATA.resolve():
        p.error("Partial diagnostics require a scratch directory")
    if args.phase in ("data", "all"):
        publish(args.base.resolve(), args.out, args.devices)
    if args.phase in ("checks", "all"):
        checks(args.out, args.workers)
