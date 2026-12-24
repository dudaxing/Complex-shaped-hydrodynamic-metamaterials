"""Publish the matched three-arm experiment and audit the raw MAC files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .coop_model import (ORDER, ARMS, SLOTS, DATA, STARTS, constants, folder, read)
from .balance_model import names
from .coop_select import (trace, domain, load, measure, geometry_id, SOURCES, write_table)
from .joint_select import EXTRA
from .balance_archive import harmonize
from .fab_archive import write_npz, mac_controls
from .fab_qa import STATES, load_layouts, evaluate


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
    arrays, obs, winners, nominees = {}, {}, {}, {}
    ledger = {k: [] for k in ("direct", "front", "mac", "search", "steps", "factors", "limits")}
    for d in devices:
        sid, params, _, menu, _ = domain(base.parent/"Joint1", d)
        with np.load(DATA/"floor_observations.npz", allow_pickle=False) as old:
            obs[d+"__goal"] = old[d+"__goal"]
        with np.load(DATA/"guard_domain.npz", allow_pickle=False) as f:
            for k, arr in (("sid", sid), ("params", params), ("menu", menu)):
                np.testing.assert_array_equal(f[d+"__"+k], arr)
        ref, func, caps, n, short, target = constants(d)
        ledger["limits"].extend(dict(device=d, bound=k, value=float(v)) for k, v in zip(
            names(d)+["N", "S30", "S40", "joint30", "joint40"]+
            [label+str(i) for label in ("L", "F") for i in range(12)],
            [*caps, n, *short, *target, *ref, *func], strict=True))
    for a in ARMS:
        root = folder(base, a)
        with ProcessPoolExecutor(1) as pool:
            direct, front, calls = pool.submit(read_arm, base, a, devices).result()
        ledger["direct"].extend(direct)
        ledger["front"].extend(front)
        ledger["mac"].extend(calls)
        for d in devices:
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
    for k, m in (("search", 40), ("front", 5), ("direct", 60), ("mac", 20), ("factors", 264)):
        if len(ledger[k]) != m*n:
            raise ValueError(k)
    dest.mkdir(exist_ok=True, parents=True)
    for k, data in (("candidates", arrays), ("winners", winners), ("shortlist", nominees)):
        write_npz(dest/f"coop_{k}.npz", data)
    np.savez_compressed(dest/"coop_observations.npz", **obs)
    for k, rows in ledger.items():
        write_table(dest/f"coop_{k}.csv", harmonize(rows))
    print({k: len(rows) for k, rows in ledger.items()}, flush=True)


def checks(dest, workers):
    for name, tag in (("candidates", "candidates"), ("winners", "winner"), ("shortlist", "shortlist")):
        pairs = load_layouts(dest/f"coop_{name}.npz")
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
        write_table(dest/f"coop_{tag}_qa.csv", rows)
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
