"""Timing and field errors on the 42 frozen neighbor MF-DCO layouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                      MKL_DYNAMIC="FALSE")

import numpy as np
import scipy

from .neighbor_fields import (DATA, DEVICES, REV, archived_workflow, darcy, geometry_id,
                              masks, norms, observation, target, velocity)
from .neighbor_periodic import periodic_grid
from .replay_neighbors import recover
from .study_lattice_mfdco import dump


M = 20
SAMPLE = (("circ_cloak", 2), ("comp_conc", 2), ("comp_rot", 2))
LAYOUT_FILE = DATA/"neighbor_mfdco_layouts.npz"
FIELD_FILE = DATA/"neighbor_mfdco_fields.npz"
RESULT_FILE = DATA/"neighbor_mfdco_results.json"
BASE = DATA/"port_benchmark_baselines.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    import importlib.metadata
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    pypardiso=importlib.metadata.version("pypardiso"))
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p[k] for k in ("prefix", "version", "num_threads")} for p in threadpool_info()]
    except ImportError:
        pools = []
    return dict(revision=REV, versions=versions, machine=platform.processor(), cpu_count=os.cpu_count(),
                threads={k: os.environ[k] for k in
                         ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_DYNAMIC")},
                pools=pools, layouts_sha256=sha(LAYOUT_FILE))


def layouts(check=True):
    if check:
        refs = json.loads(RESULT_FILE.read_text(encoding="utf8"))["devices"]
    out = {}
    with np.load(LAYOUT_FILE) as f:
        archive = dict(f)
    for dev in DEVICES:
        for i in range(7):
            sid, p = recover(archive, dev, i)
            if check and geometry_id(sid, p) != refs[dev]["search"]["rows"][i]["key"]:
                raise ValueError(f"Unexpected geometry: {dev} {i}")
            out[(dev, i)] = sid, p
    return out


def bg_layout():
    p = np.zeros((50, 50, 9))
    p[..., :2] = .56
    return np.zeros((50, 50), int), p


def tick():
    return time.perf_counter(), time.process_time()


def elapsed(start):
    wall, cpu = tick()
    return dict(wall_s=wall-start[0], cpu_s=cpu-start[1])


def mac14(cap, geom, dev=None, bg=None):
    """Time in memory, always bypassing the full-layout cache."""
    start = tick()
    sdf = cap.build_assembled_tomas_sdf(*geom, M_cell=14)
    geom_time = elapsed(start)
    sol = cap.solve_stokes_mac_two_basis(*sdf)
    v = velocity(sol)
    raw_time = elapsed(start)
    if dev is not None:
        core, _, outer = masks(cap, dev)
        v = observation(v, bg, core, outer)
    timing = elapsed(start)
    timing.update(sdf_s=geom_time["wall_s"], solver_s=raw_time["wall_s"]-geom_time["wall_s"],
                  observation_s=timing["wall_s"]-raw_time["wall_s"],
                  ndof=int(sol["ndof"]), residual=float(sol["rel_res"]))
    if not timing["residual"] < 1e-8:
        raise ArithmeticError("Failed M14 residual")
    return v, timing


def time_base(work):
    micro, _, cap = archived_workflow(work)
    geoms = layouts()
    bg, bg_time = mac14(cap, bg_layout())
    print("M14 background", bg_time, flush=True)
    results = dict(system=provenance(), background=bg_time, devices=[], periodic=[])
    with np.load(FIELD_FILE) as f:
        ref = {dev: (f[dev+"_A"], f[dev+"_P"], f[dev+"_D"]) for dev in DEVICES}
    for dev, i in SAMPLE:
        y, info = mac14(cap, geoms[dev, i], dev, bg)
        np.testing.assert_allclose(y, ref[dev][0][i], rtol=1e-7, atol=1e-8)
        info.update(device=dev, index=i,
                    maximum_difference=float(np.max(abs(y-ref[dev][0][i]))))
        print("M14", dev, info, flush=True)
        results["devices"].append(info)
        dump(work/"partial_base.json", results)

    setup = cap._setup_darcy_two_basis(N=50)
    mask = {dev: masks(cap, dev) for dev in DEVICES}
    cache = {}
    for (dev, i), geom in geoms.items():
        n0 = len(cache)
        start = tick()
        k = periodic_grid(micro, *geom, 14, cache)
        info = elapsed(start)
        n1 = len(cache)
        start = tick()
        y = darcy(k, setup, mask[dev])
        dt = elapsed(start)
        np.testing.assert_allclose(y, ref[dev][1][i], rtol=1e-8, atol=1e-10)
        start = tick()
        warm = periodic_grid(micro, *geom, 14, cache)
        lookup = elapsed(start)
        np.testing.assert_array_equal(warm, k)
        if len(cache) != n1:
            raise ValueError("hot cache miss")
        results["periodic"].append(dict(device=dev, index=i, misses=n1-n0, cells=n1,
                                         build=info, darcy=dt, lookup=lookup))
        if i == 6:
            print("M14 periodic", dev, n1, flush=True)

    # Reconstruct each frozen N40 deployed grid outside the timed section.
    from .lattice_coupling import matrices
    from .neighbor_fields import read_report
    from .study_lattice_mfdco import TENSOR_KEYS, deployed_surrogate, v6_catalog
    db = v6_catalog(work/"catalog")
    beta = {float(k): v for k, v in read_report()["full"]["beta"]["coefficients"].items()}
    direct = matrices(*(db[key] for key in TENSOR_KEYS))
    labels = deployed_surrogate(db["shape_id"], db["params"], direct,
                                lambda n, phi, level: beta[phi])[0]
    results["darcy"] = []
    with np.load(LAYOUT_FILE) as f:
        for dev in DEVICES:
            for i, index in enumerate(f[dev]):
                grid = np.broadcast_to(np.eye(2), (50, 50, 2, 2)).copy()
                grid[mask[dev][1]] = labels[index]
                start = tick()
                y = darcy(grid, setup, mask[dev])
                dt = elapsed(start)
                np.testing.assert_allclose(y, ref[dev][2][i], rtol=1e-8, atol=1e-10)
                results["darcy"].append(dict(device=dev, index=i, **dt))
    results["fields_sha256"] = sha(FIELD_FILE)
    dump(BASE, results)
    print("Saved baseline", BASE, flush=True)


def port_file(work, r):
    return work/f"frozen_r{r}.npz"


def time_ports(work, r):
    """Only layout geometry enters solve. The blind responses are loaded in report()."""
    from . import port_operator
    micro, _, cap = archived_workflow(work)
    code = sha(Path(port_operator.__file__))
    gs = layouts(check=False)
    mask = {dev: masks(cap, dev) for dev in DEVICES}

    def run(geometry, cache, dev=None, i=None, bg=None):
        before = len(cache)
        start = tick()
        value, diag = port_operator.solve(micro, *geometry, M, r, cache)
        solver = elapsed(start)
        if dev:
            core, _, outer = mask[dev]
            value = observation(value, bg, core, outer)
        timing = elapsed(start)
        if not np.isfinite(value).all():
            raise ArithmeticError("nonfinite port prediction")
        info = dict(device=dev, index=i, entries=len(cache), misses=len(cache)-before,
                    solver_s=solver["wall_s"], diagnostics=diag, **timing)
        return value, info

    cache = {}
    bg, bg_time = run(bg_layout(), cache)
    print("r", r, "background", bg_time, flush=True)
    metrics = dict(system=provenance(), code_sha256=code, m=M, r=r, background=bg_time,
                   ordered=[], cold=[], hot=[])
    values = {}
    for (dev, i), geom in gs.items():
        field, timing = run(geom, cache, dev, i, bg)
        values[f"{dev}_{i}"] = field
        metrics["ordered"].append(timing)
        if i in (0, 6):
            print(r, dev, i, "calls", len(values), "cache", len(cache),
                  "seconds", round(timing["wall_s"], 3), flush=True)
    for dev, i in SAMPLE:
        for mode in ("hot", "cold"):
            val, timing = run(gs[dev, i], cache if mode == "hot" else {}, dev, i, bg)
            if mode == "hot" and timing["misses"]:
                raise ValueError("Warm-cache replay introduced a new geometry")
            np.testing.assert_allclose(val, values[f"{dev}_{i}"], rtol=1e-7, atol=1e-9)
            metrics[mode].append(timing)
    if sha(Path(port_operator.__file__)) != code:
        print("Warning: module changed on disk. Review the recorded revision before analysis.")
    dest = port_file(work, r)
    np.savez_compressed(dest, **values)
    metrics["prediction_sha256"] = sha(dest)
    dump(work/f"timing_r{r}.json", metrics)
    print("r", r, "complete. Elapsed layout seconds",
          sum(t["wall_s"] for t in metrics["ordered"]), flush=True)


def distribution(values):
    a = np.asarray(values, float)
    return dict(n=a.size, sum=float(a.sum()), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), low=float(a.min()), high=float(a.max()))


def timing_summary(timing):
    summary = {}
    for name, items in (("cold", timing["cold"]), ("hot", timing["hot"]),
                        ("all", timing["ordered"]),
                        ("new", [v for v in timing["ordered"] if v["index"] >= 2])):
        vals = {k: distribution([v[k] for v in items]) for k in ("wall_s", "cpu_s", "misses")}
        diag = [v["diagnostics"] for v in items]
        vals.update({k: distribution([v[k] for v in diag]) for k in
                     ("rel_res", "flux_res", "reciprocity", "altered_cells", "altered_pressure_points",
                      "altered_velocity_points", "sealed_pressure_points")})
        summary[name] = vals
    return summary


def evaluate(estimates, truth, goal, dev):
    from .neighbor_mfdco import field_error
    true_l = [norms(field, goal)["L"] for field in truth]
    records = {}
    for name, est in estimates.items():
        metrics = [norms(f, goal) for f in est]
        errors = [field_error(f, h, goal) for f, h in zip(est, truth)]
        # The original workflow always proposed the archived second layout.
        proposal = 1 if name == "legacy" else min(range(1, 7), key=lambda i: metrics[i]["L"])
        selected = proposal if true_l[proposal] <= true_l[0] else 0
        rows = [dict(device=dev, index=i, E=m["E"], J=m["J"], L=m["L"], **e)
                for i, (m, e) in enumerate(zip(metrics, errors))]
        records[name] = dict(rows=rows, proposal=proposal, selected=selected,
                             regret=true_l[selected]-min(true_l), selected_L=true_l[selected],
                             best=int(np.argmin(true_l)))
    return records


def summarize(devices):
    summary = {}
    for method in next(iter(devices.values())):
        cases = [d[method] for d in devices.values()]
        rows = [r for c in cases for r in c["rows"]]
        item = {}
        for subset, start in (("all42", 0), ("nonanchor36", 1), ("new30", 2)):
            item[subset] = {k: distribution([r[k] for r in rows if r["index"] >= start])
                            for k in ("W", "C", "abs_E", "abs_J", "abs_L")}
        item["regret"] = distribution([c["regret"] for c in cases])
        item["selected_L"] = distribution([c["selected_L"] for c in cases])
        item["best_count"] = sum(c["regret"] < 1e-12 for c in cases)
        summary[method] = item
    return summary


def sensitivity(devices, timing):
    """Pairwise comparisons on new layouts, including both masks of an anchored update."""
    first = next(iter(timing.values()))
    altered = {(t["device"], t["index"]): t["diagnostics"]["altered_cells"]
               for t in first["ordered"]}
    for t in timing.values():
        if altered != {(a["device"], a["index"]): a["diagnostics"]["altered_cells"]
                       for a in t["ordered"]}:
            raise ValueError("rank-dependent clipping")
    keys = [(d, i) for d in DEVICES for i in range(2, 7)]
    clean = [(d, i) for d, i in keys if not altered[d, 0] and not altered[d, i]]
    result = dict(new_layouts_with_clipping=sum(bool(altered[d, i]) for d, i in keys),
                  neither_clipped=len(clean), groups={})
    for group, group_keys in (("all", keys), ("neither_clipped", clean)):
        scores = {}
        for name in next(iter(devices.values())):
            block = {}
            for k in ("W", "C", "abs_L"):
                v = np.array([devices[d][name]["rows"][i][k] for d, i in group_keys])
                item = dict(mean=float(v.mean()))
                for baseline in ("field", "coupled"):
                    b = np.array([devices[d][baseline]["rows"][i][k] for d, i in group_keys])
                    item[f"wins_vs_{baseline}"] = int(np.sum(v < b))
                block[k] = item
            scores[name] = block
        result["groups"][group] = scores
    return result


def report(work, ranks):
    """Evaluate frozen geometry-only port fields against the original M20 audit."""
    from .neighbor_mfdco import corrections
    _, _, cap = archived_workflow(work)
    layouts(check=True)
    base = json.loads(BASE.read_text(encoding="utf8"))
    if base["fields_sha256"] != sha(FIELD_FILE):
        raise ValueError("M14 baseline or M20 audit archive changed")
    timing, z = {}, {}
    for r in ranks:
        t = json.loads((work/f"timing_r{r}.json").read_text())
        if (t["m"] != M or t["r"] != r or t["system"] != base["system"] or
                t["code_sha256"] != sha(DATA.parent/"port_operator.py") or
                t["prediction_sha256"] != sha(port_file(work, r))):
            raise ValueError(f"Check timing provenance or code for r={r}")
        t["summary"] = timing_summary(t)
        timing[str(r)] = t
        with np.load(port_file(work, r)) as f:
            z[r] = dict(f)
    devices = {}
    with np.load(FIELD_FILE) as f:
        for dev in DEVICES:
            # D=N40 deployed Darcy, P=same-grid periodic Darcy, A=M14 assembly, H=M20 audit.
            D, P, A, H = (f[dev+"_"+name] for name in ("D", "P", "A", "H"))
            est = dict(D=D, A=A, **corrections(D, P, A, H[0]))
            for r in ranks:
                values = np.stack([z[r][f"{dev}_{i}"] for i in range(7)])
                est[f"Z{r}"] = values
                est[f"anchor{r}"] = H[0]+(values-values[:1])
                np.testing.assert_array_equal(est[f"anchor{r}"][0], H[0])
            devices[dev] = evaluate(est, H, target(cap, dev), dev)
    stats = summarize(devices)
    for method, scores in stats.items():
        e = scores["new30"]
        print(method, *(f"{e[k]['mean']:.8f}" for k in ("W", "C", "abs_E", "abs_J", "abs_L")),
              "regret", round(scores["regret"]["mean"], 8), "hits", scores["best_count"])
    for r, t in timing.items():
        print("r", r, "median wall s", {k: round(v["wall_s"]["median"], 5)
                                           for k, v in t["summary"].items()})
    result = dict(mesh=M, primary_rank=4, fields_sha256=sha(FIELD_FILE),
                  baseline_sha256=sha(BASE), timing=timing, scores=stats, devices=devices)
    result["sensitivity"] = sensitivity(devices, timing)
    dump(DATA/"port_benchmark_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("step", choices=("baseline", "ports", "report"))
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 2, 6, 5])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.step == "baseline":
        time_base(work)
    elif args.step == "ports":
        for r in args.ranks:
            time_ports(work, r)
    else:
        report(work, args.ranks)


if __name__ == "__main__":
    main()
