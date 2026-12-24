"""Audit finite and tangent rankings without feeding verification data into search."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from .reserve_model import (ORDER, ARMS, STARTS, TRAIN, DATA, TOL, folder, observed,
                            allowance, criterion, joint, read, write_table)
from .reserve_fields import SYSTEMS

NAMES = (*STARTS, "feedback")
BLOCKS = ("edits", "linear", "finite", "picked", "admissible", "ledger")
GROUPS = (*combinations(range(6), 1), *combinations(range(6), 2))
METHODS = ("linear", "finite")
D = "circ_cloak"


def by_raw(path):
    raw = json.loads(path.read_text(encoding="utf8"))
    batch = {k: np.asarray(raw["batch"][k]) for k in BLOCKS}
    seq = [tuple(sorted(tuple(p) for g in r["history"] for p in g)) for r in raw["rows"]]
    batch.update(seq=seq, goal=np.asarray(raw["goal"]), key=raw["rows"][0]["key"])
    for mode in ("z", "tangent"):
        batch[mode] = np.asarray([q[mode] for q in raw["rows"]])
    return batch


def batches(base=None, partial=False):
    raw = {}
    if base is not None:
        for d in ORDER:
            for a in ARMS:
                for v in NAMES:
                    path = folder(base, a)/f"run_{d}_{v}.json"
                    if not path.is_file():
                        if partial:
                            continue
                        raise FileNotFoundError(path)
                    raw[d, a, v] = by_raw(path)
    if partial:
        if not raw:
            raise ValueError("No raw trace")
        return raw
    steps = defaultdict(list)
    for r in read(DATA/"reserve_steps.csv"):
        steps[r["device"], r["arm"], r["label"]].append((int(r["cell"]), int(r["dest"])))
    keys = {(r["device"], r["arm"], r["label"]): r["key"] for r in read(DATA/"reserve_search.csv")}
    bank = {}
    with np.load(DATA/"reserve_updates.npz") as groups, np.load(DATA/"reserve_observations.npz") as obs:
        for d in ORDER:
            for a in ARMS:
                for v in NAMES:
                    prefix = f"{d}__{a}__{v}__"
                    q = {k: groups[prefix+k] for k in BLOCKS}
                    labels = [f"{v}_{j:02d}" for j in range(10)]
                    q.update(seq=[tuple(sorted(steps[d, a, name])) for name in labels],
                             goal=obs[d+"__goal"], key=keys[d, a, labels[0]])
                    for mode in ("z", "tangent"):
                        q[mode] = np.stack([obs[f"{d}__{a}_{name}__{mode}"] for name in labels])
                    if raw:
                        for k, x in q.items():
                            if isinstance(x, np.ndarray):
                                np.testing.assert_array_equal(x, raw[d, a, v][k])
                            elif x != raw[d, a, v][k]:
                                raise ValueError("Archive mismatch")
                    bank[d, a, v] = q
    return bank


def validate(q):
    shape = (21, len(TRAIN), 7)
    if any(q[mode].shape != shape or not np.isfinite(q[mode]).all() for mode in METHODS):
        raise ValueError("Wrong update tensor")
    if (q["edits"].shape != (6, 2) or len(set(q["edits"][:, 0])) != 6 or q["picked"].shape != (2,)
            or q["admissible"].shape != (21,) or not np.isin(q["admissible"], [0, 1]).all()
            or not np.all(q["admissible"][:6]) or q["ledger"].shape != (10, 4)):
        raise ValueError("Wrong proposal pool")
    for j, g in enumerate(GROUPS):
        linear = q["z"][0]+sum((q["linear"][i]-q["z"][0]) for i in g)
        np.testing.assert_allclose(q["linear"][j], linear, rtol=0., atol=5.e-14)
    for j, g in enumerate(q["picked"]):
        if not q["admissible"][g] or len(GROUPS[g]) != j+1:
            raise ValueError("Invalid selected update")
        want = tuple(sorted(tuple(x) for x in q["edits"][list(GROUPS[g])]))
        if want != q["seq"][8+j]:
            raise ValueError("Invalid selected edits")
        np.testing.assert_array_equal(q["linear"][g], q["tangent"][8+j])
    for (m, s, err, cols), expected in zip(q["ledger"], SYSTEMS, strict=True):
        if (int(m), s) != expected or int(cols) != 38 or not 0 <= float(err) < np.inf:
            raise ValueError("Invalid update accounting")


def risk(d, a, z, goal):
    """Rebuild the padded risk ranking without calling search or its price routine."""
    L, F, b = observed(d, z, goal)
    terms, hard, common, score, _ = criterion(d, L, F, b)
    dl, df = terms[-2:]
    eps = allowance(d, a)
    native = np.maximum(hard, 1+np.maximum(dl-eps[0], df-eps[1])/10.)
    guide = joint(d, z, goal, terms[2], terms[3])
    price = score+9*np.maximum(0., hard-1+.00015)+8*np.maximum(0., native-1+.00015)+guide*.28
    return dict(price=price, native=native, gate=common, accept=(common <= 1+TOL).astype(int), DL=dl, DF=df)


def lookup(bank):
    # Observations may only transfer between identical center, goal and substitutions.
    refs, goals = {}, {}
    for (d, a, name), q in bank.items():
        validate(q)
        np.testing.assert_array_equal(q["goal"], goals.setdefault(d, q["goal"]))
        for path, z in zip(q["seq"], q["z"], strict=True):
            k = d, q["key"], path
            if k in refs:
                np.testing.assert_allclose(z, refs[k][0], rtol=0., atol=1.e-10)
            refs[k] = z, "solve"
    if (DATA/"reserve_block_menu.npz").is_file():
        ledger = read(DATA/"reserve_block_menu.csv")
        with np.load(DATA/"reserve_block_menu.npz") as menu:
            for v in STARTS:
                if (D, "adaptive", v) not in bank:
                    continue
                q = bank[D, "adaptive", v]
                costs = [r for r in ledger if r["start"] == v]
                if ([(int(r["mesh"]), r["wall"]) for r in costs] != list(SYSTEMS)
                        or {r["key"] for r in costs} != {q["key"]}):
                    raise ValueError("Green reference is for a different center")
                np.testing.assert_array_equal(q["edits"], menu["edits_"+v])
                if not np.isfinite(menu[v]).all() or menu[v].shape != q["finite"].shape:
                    raise ValueError("Invalid Green reference")
                for g, z in zip(GROUPS, menu[v], strict=True):
                    pair = tuple(sorted(tuple(x) for x in q["edits"][list(g)]))
                    k = D, q["key"], pair
                    if k in refs:
                        np.testing.assert_allclose(z, refs[k][0], rtol=0., atol=1.e-9)
                    else:
                        refs[k] = z, "green"
    return refs


def rank(score, pool, same):
    order = sorted(pool, key=lambda j: (same[j], score[j], j))
    return {j: i+1 for i, j in enumerate(order)}


def inspect(key, q, refs):
    d, a, v = key
    meta = dict(device=d, arm=a, start=v, key=q["key"])
    native = "linear" if a == "tangent" else "finite"
    paths = [tuple(sorted(tuple(x) for x in q["edits"][list(g)])) for g in GROUPS]
    same = [p in q["seq"][:8] for p in paths]
    valid = [j for j in range(21) if q["admissible"][j]]
    known = {j: refs[d, q["key"], path] for j, path in enumerate(paths)
             if (d, q["key"], path) in refs}
    true = np.full_like(q["linear"], np.nan)
    for j, (z, _) in known.items():
        true[j] = z
    arr = {mode: q[mode] for mode in METHODS}
    # Unknown labels remain blank in exports. All reductions operate on the
    # single-design axis, so the fill has no effect on evaluated comparisons.
    arr["ref"] = np.where(np.isfinite(true), true, q["finite"])
    stats = {mode: risk(d, a, z.swapaxes(0, 1), q["goal"]) for mode, z in arr.items()}
    losses = {mode: observed(d, z.swapaxes(0, 1), q["goal"])[0] for mode, z in arr.items()}
    rows, groups = [], []
    for count in (1, 2):
        pool = [j for j in valid if len(GROUPS[j]) == count]
        verified = [j for j in pool if j in known]
        chosen = q["picked"][count-1]
        full = {mode: rank(stats[mode]["price"], pool, same) for mode in METHODS}
        sub = {mode: rank(stats[mode]["price"], verified, same) for mode in arr}
        if chosen not in verified or full[native][chosen] != 1:
            raise ArithmeticError("Production ranking does not match the assigned method")
        info = dict(**meta, count=count, size=len(pool), verified=len(verified), chosen=chosen)
        for mode in METHODS:
            winner = next(iter(full[mode]))
            info[mode+"_winner"] = winner
            info[mode+"_moved"] = sum(int(full[mode][j] != full["linear"][j]) for j in pool)
            info[mode+"_err_rank"] = np.mean([abs(sub[mode][j]-sub["ref"][j]) for j in verified])
            info[mode+"_err_first"] = int(next(iter(sub[mode])) != next(iter(sub["ref"])))
        info.update(winner_flip=int(info["linear_winner"] != info["finite_winner"]),
                    rank_shift=np.mean([abs(full["linear"][j]-full["finite"][j]) for j in pool]),
                    true_first=next(iter(sub["ref"])), chosen_rank=sub["ref"][chosen],
                    chosen_regret=stats["ref"]["price"][chosen]-stats["ref"]["price"][next(iter(sub["ref"]))])
        groups.append(info)
        for j in (i for i in range(21) if len(GROUPS[i]) == count):
            row = dict(**meta, count=count, index=j, admissible=int(j in valid), repeat=int(same[j]),
                       picked=int(j == chosen), verified=known[j][1] if j in known else "",
                       cells=" ".join(str(x[0]) for x in paths[j]))
            for mode, values in stats.items():
                for k, x in values.items():
                    row[mode+"_"+k] = x[j] if mode != "ref" or j in known else ""
                row[mode+"_verified_rank"] = sub[mode].get(j, "")
                if mode != "ref":
                    row[mode+"_rank"] = full[mode].get(j, "")
                    dl = abs(losses[mode][:, j]-losses["ref"][:, j])
                    row[mode+"_mae_L"] = float(np.mean(dl)) if j in known else ""
                    row[mode+"_max_L"] = float(np.max(dl)) if j in known else ""
                    row[mode+"_max_z"] = float(np.max(abs(arr[mode][j]-true[j]))) if j in known else ""
            rows.append(row)
    costs = [dict(**meta, mesh=int(m), state=s, projected=float(err), columns=int(cols))
             for m, s, err, cols in q["ledger"]]
    return rows, groups, costs


def aggregate(obs, ranking):
    out = []
    for d in ORDER:
        for arm in ARMS:
            part = [q for q in obs if q["device"] == d and q["arm"] == arm]
            if not part:
                continue
            order = [q for q in ranking if q["device"] == d and q["arm"] == arm]
            for k in (1, 2):
                pool = [q for q in part if q["count"] == k and q["admissible"]]
                selected = [q for q in pool if q["picked"]]
                audit = [q for q in pool if q["verified"]]
                groups = [q for q in order if q["count"] == k]
                for mode in METHODS:
                    q = dict(device=d, arm=arm, count=k, method=mode, proposals=len(pool), labeled=len(audit),
                             solves=len(selected), flips=sum(q["winner_flip"] for q in groups),
                             true_pass=sum(q["ref_accept"] for q in selected),
                             forecast_pass=sum(q[mode+"_accept"] for q in selected),
                             false_accept=sum(q[mode+"_accept"] > q["ref_accept"] for q in selected),
                             false_reject=sum(q[mode+"_accept"] < q["ref_accept"] for q in selected),
                             mae_L=np.mean([q[mode+"_mae_L"] for q in selected]),
                             max_L=max(q[mode+"_max_L"] for q in selected),
                             mean_rank_error=np.mean([r[mode+"_err_rank"] for r in groups]),
                             mean_rank_shift=np.mean([r["rank_shift"] for r in groups]))
                    out.append(q)
    return out


def paired(bank, rows, partial):
    """Compare same adaptive price and menu, excluding the post-observation recentering."""
    out = []
    for d in ORDER:
        for v in STARTS:
            if partial and not all((d, a, v) in bank for a in ("adaptive", "tangent")):
                continue
            x, y = [bank[d, a, v] for a in ("adaptive", "tangent")]
            if x["key"] != y["key"] or x["seq"][:8] != y["seq"][:8]:
                raise ValueError("Matched starts changed")
            for k in ("edits", "admissible"):
                np.testing.assert_array_equal(x[k], y[k])
            for k in METHODS:
                np.testing.assert_allclose(x[k], y[k], atol=1.e-10, rtol=0.)
            for count in (1, 2):
                p, t = [next(q for q in rows if (q["device"], q["arm"], q["start"], q["count"], q["picked"])
                             == (d, a, v, count, 1)) for a in ("adaptive", "tangent")]
                out.append(dict(device=d, start=v, count=count, same=int(p["index"] == t["index"]),
                                finite=p["index"], linear=t["index"],
                                finite_price=p["ref_price"], linear_price=t["ref_price"],
                                finite_accepted=p["ref_accept"], linear_accepted=t["ref_accept"],
                                finite_gate=p["ref_gate"], linear_gate=t["ref_gate"],
                                delta_price=p["ref_price"]-t["ref_price"]))
    return out


def tables(base=None, partial=False):
    bank = batches(base, partial)
    refs = lookup(bank)
    rows, order, costs = [], [], []
    for k, q in bank.items():
        obs, rank_rows, ledger = inspect(k, q, refs)
        rows.extend(obs)
        order.extend(rank_rows)
        costs.extend(ledger)
    summary = aggregate(rows, order)
    match = paired(bank, rows, partial)
    if not partial:
        if not (DATA/"reserve_block_menu.npz").is_file():
            raise FileNotFoundError("Run verification.reserve_block_menu first")
        if [len(x) for x in (bank, rows, order, costs, summary, match)] != [72, 1512, 144, 720, 72, 36]:
            raise ValueError("Missing trace")
    return dict(options=rows, rank=order, ledger=costs, summary=summary, paired=match)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("--partial", type=Path, help="Scratch output directory during an incomplete run")
    args = parser.parse_args()
    if args.partial and (args.partial.resolve() == DATA.resolve() or not args.base):
        parser.error("Provide a raw base and separate scratch path for partial verification")
    dest = args.partial or DATA
    dest.mkdir(parents=True, exist_ok=True)
    for k, rows in tables(args.base.resolve() if args.base else None, bool(args.partial)).items():
        if rows:
            write_table(dest/f"reserve_block_trace_{k}.csv", rows)
        print(k, len(rows), flush=True)
