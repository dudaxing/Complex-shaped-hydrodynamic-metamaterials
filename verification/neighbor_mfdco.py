"""Re-rank MF-DCO layouts by the change in the resolved assembly correction.

Rank first without reading non-anchor M20 or any M25 data. Validation is a
separate operation and cannot modify those decisions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .neighbor_fields import (M, DATA, DEVICES, archived_workflow, bind, darcy, mac_observation,
                              masks, norms, persist, read_report, target)
from .neighbor_periodic import periodic_grid
from .neighbor_search import menu
from .study_lattice_mfdco import dump

PREDICT = ("legacy", "field", "coarse", "coupled")
ARMS = PREDICT


def corrections(D, P, A, anchor):
    """Rows are layouts; last two rows per observation are core velocities."""
    anchored = anchor+(D-D[:1])
    old = D.copy()
    old[:, :-2] *= 1.02
    old[:, -2:] = anchored[:, -2:]
    residual = A-P
    return dict(legacy=old, field=anchored, coarse=anchor+(A-A[:1]),
                coupled=anchored+(residual-residual[:1]))


def menu_digest(work, dev):
    sig = hashlib.sha256()
    for suffix in ("json", "npz"):
        sig.update((work/f"{dev}_menu.{suffix}").read_bytes())
    return sig.hexdigest()


def rank(task):
    work, dev = task
    micro, _, cap = archived_workflow(work)
    mask = masks(cap, dev)
    setup = cap._setup_darcy_two_basis(N=50)
    rows = menu(work, dev)
    cache, periodic, coarse, properties = {}, [], [], []
    f0, _ = mac_observation(work, dev, *rows[0][:2], 20)
    for sid, p, _ in rows:
        k = periodic_grid(micro, sid, p, M, cache)
        eig = np.linalg.eigvalsh(k)
        if not (np.isfinite(eig).all() and eig.min() > 0):
            raise ValueError("periodic cell must transmit both loads")
        periodic.append(darcy(k, setup, mask))
        field, meta = mac_observation(work, dev, sid, p, M)
        properties.append(dict(eig_min=float(eig.min()), eig_max=float(eig.max()), stokes=meta))
        coarse.append(field)
    D = np.stack([row[2] for row in rows])
    P, A = np.array(periodic), np.array(coarse)
    pred = corrections(D, P, A, f0)
    goal = target(cap, dev)
    info = {name: [norms(f, goal) for f in fs] for name, fs in pred.items()}
    source = json.loads((work/f"{dev}_menu.json").read_text())
    proposal = {"legacy": source["legacy"]}
    for name in ("field", "coarse", "coupled"):
        # Select a second high-fidelity evaluation distinct from the incumbent.
        proposal[name] = min(range(1, len(rows)), key=lambda i: info[name][i]["L"])
        np.testing.assert_allclose(pred[name][0], f0, atol=1e-13)
    persist(work/f"{dev}_predict.npz", **pred, A=A, P=P, D=D)
    record = dict(dev=dev, menu_sha256=menu_digest(work, dev), proposal=proposal,
                  properties=properties, predictions=info, periodic_cache_size=len(cache))
    file = work/f"{dev}_lock.json"
    if file.exists():
        old = json.loads(file.read_text())
        if old["menu_sha256"] != record["menu_sha256"] or old["proposal"] != proposal:
            raise ValueError("rank or menu changed; start a fresh experiment")
    else:
        dump(file, record)
    print(dev, proposal, "L", {name: round(info[name][i]["L"], 6)
                               for name, i in proposal.items()}, flush=True)


def load_lock(work, dev):
    decision = json.loads((work/f"{dev}_lock.json").read_text())
    if decision["menu_sha256"] != menu_digest(work, dev):
        raise ValueError("modified menu")
    return decision


def validation(task):
    work, dev = task
    lock = load_lock(work, dev)
    rows = menu(work, dev)
    # Additional audits are computed only after the shortlist ranking is locked.
    actual, records = [], []
    for sid, p, _ in rows:
        field, met = mac_observation(work, dev, sid, p, 20)
        actual.append(field)
        records.append(met)
    selected = {k: i if records[i]["L"] <= records[0]["L"] else 0
                for k, i in lock["proposal"].items()}
    print(dev, "selected", selected, flush=True)
    fine = {}
    for i in sorted(set(selected[k] for k in ARMS)):
        fine[str(i)] = mac_observation(work, dev, *rows[i][:2], 25)[1]
    old = read_report()["cases"][dev+"_deployed"]
    np.testing.assert_allclose(fine[str(selected["legacy"])]["L"], old["M25"]["L_comb"],
                               rtol=1.e-6, atol=1.e-7)
    persist(work/f"{dev}_audit.npz", H=np.array(actual))
    dump(work/f"{dev}_audit.json", dict(M20=records, selected=selected, M25=fine))
    print(dev, "M25", {k: round(fine[str(selected[k])]["L"], 6) for k in ARMS}, flush=True)

def field_error(f, truth, goal):
    """Errors of the full two-load response, not just its worst direction."""
    e = norms(f, goal)
    h = norms(truth, goal)
    return dict(W=float(np.linalg.norm(f[:-2]-truth[:-2], 2)),
                C=float(np.linalg.norm(f[-2:]-truth[-2:], 2)),
                abs_E=abs(e["E"]-h["E"]), abs_J=abs(e["J"]-h["J"]), abs_L=abs(e["L"]-h["L"]))


def collect(work):
    import csv
    from .study_lattice_mfdco import load_panel, REV
    results, air, rows, fields, layouts, ids = {}, read_report(), [], {}, {}, []
    _, _, cap = archived_workflow(work)
    for dev in DEVICES:
        lock = load_lock(work, dev)
        source = json.loads((work/f"{dev}_menu.json").read_text())
        audit = json.loads((work/f"{dev}_audit.json").read_text())
        goal = target(cap, dev)
        with np.load(work/f"{dev}_audit.npz") as u:
            actual = u["H"]
        with np.load(work/f"{dev}_predict.npz") as u:
            predictors = corrections(u["D"], u["P"], u["A"], actual[0])
            for method, values in predictors.items():
                np.testing.assert_allclose(values, u[method], atol=1.e-10)
            for key in ("D", "P", "A"):
                fields[dev+"_"+key] = u[key]
        fields[dev+"_H"] = actual
        with np.load(work/f"{dev}_menu.npz") as u:
            idx = np.stack([u[f"idx{i}"] for i in range(len(actual))])
        layouts[dev] = idx
        layouts[dev+"_shell"] = masks(cap, dev)[1]
        ids.append(idx.ravel())
        labels = np.array([v["L"] for v in audit["M20"]])
        evaluation = {}
        for method in PREDICT:
            prop = lock["proposal"][method]
            chosen = audit["selected"][method]
            assert chosen == (prop if labels[prop] <= labels[0] else 0)
            err = [field_error(f, h, goal) for f, h in zip(predictors[method][1:], actual[1:])]
            avg = {k: float(np.mean([v[k] for v in err])) for k in err[0]}
            info = dict(errors_excluding_anchor=err, mean_error=avg,
                        regret20=float(labels[chosen]-labels.min()))
            evaluation[method] = info
            if method in ARMS:
                ev = audit["M25"][str(chosen)]
                r = source["rows"][chosen]
                rows.append(dict(device=dev, model=method, proposal=prop, accepted=chosen,
                       L20_first=labels[0], L20_proposed=labels[prop], L20=labels[chosen],
                       regret20=info["regret20"], **{k: ev[k] for k in
                        ("L", "E", "J", "polar_iso_gain", "polar_rot_deg", "cv", "Ep_worst_mPa", "res")},
                       h_min=r["thickness"], gap320=r["clearance"]["min_gap_um"],
                       mean_W_error=avg["W"], mean_L_error=avg["abs_L"]))
        baseline = air["cases"][dev+"_full_direct"]
        results[dev] = dict(search=source, decision=lock, validation=audit, evaluation=evaluation,
                            direct25={k: baseline["M25"][k] for k in
                                      ("L_comb", "E_worst", "J_core_spectral")})
    sel = np.unique(np.concatenate(ids))
    db = load_panel(work/"catalog", "deployed")
    layouts.update(ids=sel, params=db["params"][sel], shape_id=db["shape_id"][sel],
                   h_eff_um=db["h_eff_um"][sel])
    summary = {}
    for method in ARMS:
        block = [r for r in rows if r["model"] == method]
        summary[method] = {k: float(np.mean([r[k] for r in block])) for k in
                           ("L20", "L", "E", "J", "mean_W_error", "mean_L_error", "regret20")}
    print(json.dumps(summary, indent=2))
    with (DATA/"neighbor_mfdco_summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(DATA/"neighbor_mfdco_fields.npz", **fields)
    np.savez_compressed(DATA/"neighbor_mfdco_layouts.npz", **layouts)
    dump(DATA/"neighbor_mfdco_results.json", dict(mesh=M, V6=REV, averages=summary, devices=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--step", choices=("rank", "validate", "collect", "run"), default="run")
    args = parser.parse_args()
    work = args.work.resolve()
    bind(work)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step in ("rank", "run"):
            list(pool.map(rank, [(work, dev) for dev in DEVICES]))
        if args.step in ("validate", "run"):
            for dev in DEVICES:
                load_lock(work, dev)
            list(pool.map(validation, [(work, dev) for dev in DEVICES]))
    if args.step in ("collect", "run"):
        collect(work)


if __name__ == "__main__":
    main()
