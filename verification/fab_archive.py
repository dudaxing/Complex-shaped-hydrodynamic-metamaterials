"""Archive and replay the fixed-budget fabrication search without solving new systems."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from reproduction import geometry
from .fab_catalog import TRAIN, MESHES, blockfile, library, signature
from .fab_generate import ORDER, VARIANTS, WIDTH, load
from .fab_mac import STATES, pending
from .fab_search import LABELS, RADII, STAGES, surroundings, unpack, moves_for
from .neighbor_fields import DATA, geometry_id, masks
from .tol_direct import location
from .tol_layouts import load_layouts
from .tol_response import write_table

SYSTEMS = [(m, s) for m in MESHES for s in TRAIN]
LABELS_ALL = [f"M{m}/{l}" for m, s in SYSTEMS for l in LABELS[s]]
RAD = (0, *RADII)


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent fabrication archive: {label}")


def write_npz(path, layouts):
    arrays = {f"{dev}__{tag}__{field}": a for (dev, tag), pair in layouts.items()
              for field, a in zip(("sid", "params"), pair, strict=True)}
    np.savez_compressed(path, **arrays)


def table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_factors(info):
    expected = [(m, "nominal", "anchor", -1, -1) for m in MESHES]
    expected.extend((m, s, "trial" if r else "adjoint", stage, r)
                    for stage in range(STAGES) for r in RAD for m, s in SYSTEMS)
    out = []
    require(len(info["solves"]) == len(expected) == 62, "R6 count")
    for j, ((m, s, role, stage, r), record) in enumerate(zip(expected, info["solves"], strict=True)):
        grid, state, kind, residual, seconds = record
        require((grid, state, kind) == (m, s, role) and 0 <= residual < 1e-7
                and 0 < seconds < np.inf, f"R6 factor {j}")
        out.append(dict(device=info["device"], variant=info["variant"], factor=j, stage=stage,
                        radius=r, mesh=m, state=s, role=role, primal_rhs=2,
                        adjoint_rhs=14*len(LABELS[s]) if role == "adjoint" else 0,
                        residual=residual, seconds=seconds))
    return out


def candidate_rows(meta, ids, sid, params, choices):
    """Trace back to the projected start and verify every nested move path."""
    dev, v = meta["device"], meta["variant"]
    require(ids.shape == (10, 2500) and ids.dtype.kind in "iu" and len(meta["rows"]) == 10
            and meta["labels"] == LABELS_ALL, "search axes")
    require(np.all((choices[:, None, :] == ids[None, :, :]).any(axis=0)), "off-domain proposal")
    current = choices[VARIANTS.index(v)]
    require(meta["start"] == geometry_id(*unpack(current, sid, params)), "start")
    layouts, records = {}, []
    last_tag, last_scores = None, None
    for stage in range(STAGES):
        moves = len(moves_for(current, choices))
        subset = meta["rows"][stage*len(RAD):(stage+1)*len(RAD)]
        selected = min(range(len(RAD)), key=lambda i: (subset[i]["worst"], RAD[i]))
        previous = current
        for j, r in enumerate(RAD):
            q, design = subset[j], ids[stage*len(RAD)+j]
            candidate = unpack(design, sid, params)
            require((q["stage"], q["radius"], q["moves"], q["chosen"]) == (stage, r, moves, j == selected)
                    and q["key"] == geometry_id(*candidate), "record or layout hash")
            changed = previous != current
            require(np.count_nonzero(design != current) == r and np.all(design[changed] == previous[changed]),
                    "non-nested trial")
            previous = design
            active = stage == 0 or r != 0
            tag = f"{v}_s{stage}r{r}" if active else last_tag
            if active:
                layouts[dev, tag] = candidate
            else:
                require(np.allclose(last_scores, q["L"], rtol=0., atol=1.e-9), "loss changed between stages")
            if j == selected:
                next_tag = tag
                next_ids = design
            record = dict(device=dev, variant=v, tag=tag, exported=int(active), stage=stage, radius=r,
                          chosen=int(q["chosen"]), key=q["key"], moves=moves, conflicts=q["conflicts"],
                          worst=q["worst"], tangent_worst=max(q["tangent"]),
                          generation_seconds=q["generation_seconds"])
            for name in ("L", "tangent"):
                vals = np.asarray(q[name])
                require(vals.shape == (len(LABELS_ALL),) and np.all((0 <= vals) & np.isfinite(vals)),
                        "scenario losses")
                for label, x in zip(LABELS_ALL, vals, strict=True):
                    record[name+"_"+label.replace("/", "_")] = x
            require(q["worst"] == max(q["L"]) and (r or q["L"] == q["tangent"]), "wrong maximum")
            records.append(record)
        current, last_tag, last_scores = next_ids, next_tag, subset[selected]["L"]
    require(meta["final"] == geometry_id(*unpack(current, sid, params)) and len(layouts) == 9, "finalist")
    return records, layouts


def menu(root, dev, original):
    directory = surroundings(root, dev)
    starts = load(directory/"project.npz")
    projections = json.loads((directory/f"project_{dev}.json").read_text(encoding="utf8"))
    with np.load(library(directory, dev), allow_pickle=False) as f:
        sid, params, choices, widths = (f[k] for k in ("sid", "params", "choices", "width"))
        bg, domain_sec = int(f["bg"]), float(f["seconds"])
    _, shell, _ = masks(geometry, dev)
    require(choices.shape == (9, 2500) and choices.dtype.kind in "iu"
            and choices.min() >= 0 and choices.max() < len(sid) and widths.shape == sid.shape
            and np.all(choices[:, ~shell.ravel()] == bg) and np.min(widths) >= WIDTH, "candidate domain")
    stamp = signature(sid, params)
    info, rows, layouts, factors = {}, [], {}, []
    for q, v in zip(projections, VARIANTS, strict=True):
        pair, old = starts[dev, v], original[dev, v]
        prefix = root/f"search_{dev}_{v}"
        meta = info[v] = json.loads(prefix.with_suffix(".json").read_text(encoding="utf8"))
        require(q["before"] == geometry_id(*old) and q["after"] == geometry_id(*pair) == meta["start"]
                and q["device"] == meta["device"] == dev and q["variant"] == meta["variant"] == v
                and meta["library"] == stamp and np.array_equal(pair[0], old[0])
                and np.count_nonzero((pair[1] != old[1]).any(axis=-1)) == q["modified"]
                and q["width"] == min(widths[choices[VARIANTS.index(v)]]), "projection")
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as f:
            require(geometry_id(f["sid"], f["params"]) == meta["final"], "search output")
            trial, samples = candidate_rows(meta, f["indices"], sid, params, choices)
        entries = check_factors(meta)
        require(0 < q["seconds"] < np.inf and 0 < meta["setup_seconds"] <= meta["seconds"] < np.inf
                and sum(e["seconds"] for e in entries) <= meta["seconds"]
                and all(0 <= t["generation_seconds"] <= meta["seconds"] for t in trial),
                "search time")
        rows.extend(trial)
        layouts.update(samples)
        factors.extend(entries)
    return info, projections, rows, layouts, factors, domain_sec, stamp, len(sid)


def select_rows(rows, info, dev):
    """Recover both the objective and deterministic tie-breaking of fab_select."""
    pool, observed = {}, set()
    timing = {}
    for q in rows:
        v = q["variant"]
        meta = info[v]
        label = f'M{q["mesh"]}/{q["scenario"]}'
        j = LABELS_ALL.index(label)
        initial = meta["rows"][0]
        trial = [r for r in meta["rows"] if r["chosen"]][-1]
        require(q["device"] == dev and q["key"] == meta["final"] and q["initial_key"] == meta["start"]
                and (v, label) not in observed and float(q["project"]) == initial["L"][j]
                and float(q["predicted"]) == trial["L"][j], "ranking input")
        observed.add((v, label))
        for phase, key in (("project", "project"), ("trial", "refreshed")):
            score = float(q[key])
            require(0 <= score < np.inf, "invalid score")
            pool[phase, v] = max(pool.get((phase, v), 0.), score)
        state, = [s for s in TRAIN if q["scenario"] in LABELS[s]]
        elapsed, residual = float(q["seconds"]), float(q["residual"])
        require(0 <= residual < 1.e-7 and 0 <= elapsed < np.inf
                and (elapsed > 0) == (q["scenario"] == LABELS[state][0]), "rank factor charge")
        k = (v, int(q["mesh"]), state)
        require(timing.setdefault(k, residual) == residual, "shared factor residual")
    require(len(observed) == 30 and len(timing) == 18, "incomplete ranking")
    winner = min(pool, key=lambda k: (pool[k], k))
    require(all((q["selected_phase"], q["selected_variant"]) == winner for q in rows), "winner")
    return winner, pool


def mac_controls(root, role, designs, states):
    if pending(root/role, designs, MESHES, states):
        raise ValueError(f"Incomplete MAC records in {role}")
    rows = []
    for (dev, v), pair in designs.items():
        for m in MESHES:
            for s in states:
                path = location(root/role, m, s, (dev, v))
                with np.load(path, allow_pickle=False) as f:
                    require(f["key"].item() == geometry_id(*pair), "MAC geometry")
                    row = dict(device=dev, role=role, tag=v, mesh=m, state=s,
                               residual_x=f["residuals"][0], residual_y=f["residuals"][1])
                    for name in ("key", "identity", "field_sha256", "ndof", "nnz", "sealed",
                                 "drag", "height_um", "gap_um", "peak_mib", "seconds", "pardiso"):
                        row[name] = f[name].item()
                    rows.append(row)
    return rows


def charges(dev, phase, project, search, factors, rank, mac):
    def elapsed(rows):
        return sum(float(r["seconds"]) for r in rows)

    rank_n = sum(float(r["seconds"]) > 0 for r in rank)
    adjoint = sum(int(q["adjoint_rhs"]) for q in factors)
    roles = {role: [r for r in mac if r["role"] == role] for role in ("anchors", "trials", "checks")}
    require(len(factors) == 186 and rank_n == 18 and adjoint == 840, "R6 budget")
    require([len(v) for v in roles.values()] == [6, 6, 8 if phase == "full" else 0], "MAC budget")
    duration = [float(r["seconds"]) for r in mac]
    return dict(device=dev, phase=phase, starts=3, rounds_per_start=2, proposals=24,
                distinct_layouts=len({r["key"] for r in search}), r6_search=len(factors),
                r6_rerank=rank_n, r6_total=len(factors)+rank_n, r6_primal_rhs=2*(len(factors)+rank_n),
                r6_adjoint_rhs=adjoint, mac_anchors=6, mac_trials=6, mac_checks=len(roles["checks"]),
                mac_total=len(mac), mac_rhs=2*len(mac), projection_seconds=elapsed(project),
                search_factor_seconds=elapsed(factors), rank_factor_seconds=elapsed(rank),
                mac_anchor_seconds=elapsed(roles["anchors"]), mac_trial_seconds=elapsed(roles["trials"]),
                mac_check_seconds=elapsed(roles["checks"]), mac_seconds=sum(duration),
                mac_median_seconds=float(np.median(duration)), mac_max_seconds=max(duration),
                max_worker_peak_mib=max(float(r["peak_mib"]) for r in mac),
                mac_max_residual=max(float(r["residual_"+a]) for r in mac for a in "xy"),
                r6_max_residual=max(float(r["residual"]) for r in (*factors, *rank)))


def ranking(root, dev, phase, info, projection, rows, layouts, factors, seconds, stamp, n):
    directory = surroundings(root, dev)
    lib_times = []
    for m, s in SYSTEMS:
        with np.load(blockfile(directory, dev, m, s), allow_pickle=False) as f:
            flags = f["flags"]
            require(f["key"].item() == stamp and f["m"] == m and f["state"] == s
                    and flags.shape == (n, 3) and not flags[:, :2].any()
                    and 0 < f["seconds"] < np.inf, "R6 library")
            lib_times.append(float(f["seconds"]))
    starts = {(dev, v): layouts[dev, f"{v}_s0r0"] for v in VARIANTS}
    trials = load(root/f"trial_{dev}.npz")
    require(set(trials) == set(starts) and all(geometry_id(*trials[dev, v]) == info[v]["final"]
                                               for v in VARIANTS), "trial geometry")
    rank = table(root/f"rank_{dev}.csv")
    (chosen, variant), pool = select_rows(rank, info, dev)
    winner = load(root/f"best_{dev}.npz")
    expected = (starts if chosen == "project" else trials)[dev, variant]
    require(set(winner) == {(dev, "robust")} and geometry_id(*winner[dev, "robust"]) == geometry_id(*expected),
            "selected geometry")
    mac = mac_controls(root, "anchors", starts, ("nominal",))
    mac.extend(mac_controls(root, "trials", trials, ("nominal",)))
    if phase == "full":
        mac.extend(mac_controls(root, "checks", winner, STATES[1:]))
    cost = charges(dev, phase, projection, rows, factors, rank, mac)
    cost.update(winner_phase=chosen, winner_variant=variant, winner_key=geometry_id(*expected),
                best_project=min(pool["project", v] for v in VARIANTS),
                best_trial=min(pool["trial", v] for v in VARIANTS),
                winning_score=pool[chosen, variant], catalogue_size=n, local_blocks=n*len(SYSTEMS),
                library_key=stamp, domain_seconds=seconds, library_seconds=sum(lib_times),
                search_seconds=sum(q["seconds"] for q in info.values()),
                setup_seconds=sum(q["setup_seconds"] for q in info.values()),
                generation_seconds=sum(q["generation_seconds"] for q in rows))
    return winner, rank, cost, mac


def archive(root, devices, phase, out):
    require(phase in ("menu", "rank", "full"), "phase")
    require(devices and len(set(devices)) == len(devices), "empty or duplicate device")
    original = load_layouts()
    data = {k: [] for k in ("projection", "search", "factors", "rank", "cost", "mac")}
    candidates, winners = {}, {}
    for dev in devices:
        info, projection, rows, layouts, factors, seconds, stamp, n = menu(root, dev, original)
        candidates.update(layouts)
        data["projection"].extend(projection)
        data["search"].extend(rows)
        data["factors"].extend(factors)
        if phase != "menu":
            winner, rank, cost, mac = ranking(root, dev, phase, info, projection, rows, layouts,
                                              factors, seconds, stamp, n)
            winners.update(winner)
            data["rank"].extend(rank)
            data["cost"].append(cost)
            data["mac"].extend(mac)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        if rows:
            write_table(out/f"fab_{name}.csv", rows)
    write_npz(out/"fab_candidates.npz", candidates)
    if winners:
        write_npz(out/"fab_winners.npz", winners)
    print(len(candidates), "candidate tags,", len(winners), "winners,",
          {k: len(v) for k, v in data.items() if v})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--phase", choices=("menu", "rank", "full"), required=True)
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    archive(args.root, args.devices, args.phase, args.out)


if __name__ == "__main__":
    main()
