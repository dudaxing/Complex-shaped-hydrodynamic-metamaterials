"""Verify the two finalist decisions after completing both residual checks."""
from pathlib import Path
import argparse
import numpy as np

from .collect_limit import check, read
from .grid_policy import losses
from .limit_bound import STEPS, bound
from .limit_policy import pair_interval
from .limit_search import STAGES, extend, menu, source_signature
from .limit_statistics import mag, rows
from .limit_wall import MESH
from .neighbor_fields import DATA
from .port_search import ARMS, label
from .study_lattice_mfdco import dump


def collect(work):
    source_signature(work)
    cases, info, arrays = {}, {}, {}
    for dev, matched in ARMS:
        name = label(dev, matched)
        for stage in STAGES:
            root = stage+"_"+name
            tail = read(work/(root+"_tail.json"))
            layouts = menu(work, dev, matched, stage)[2]
            for tag, stencil in tail.items():
                m, i = map(int, tag.split("_"))
                layout = layouts[i]
                key = stencil["key"]
                check(work, layout, m, "lift"+str(STEPS))
                h, eps, meta = bound(work, dev, layout, m)
                if meta[0]["key"] != key:
                    raise ValueError("geometry mismatch")
                k = f"{m}_{key}"
                info[k] = dict(stencil=stencil, diagnostics=meta, radii=eps.tolist())
                arrays[k] = h
            cases[root] = list(tail)
    dump(DATA/"limit_certificates.json", dict(rows=info, cases=cases))
    np.savez_compressed(DATA/"limit_certificates.npz", **arrays)


def verify(data, proof, obs, estimates):
    result, coverage = [], {}
    for name, arm in data["cases"].items():
        for stage, obj in arm["stages"].items():
            e = obj["methods"]["adaptive"]
            ids = [0, obj["index"][e["proposal"]]]
            keys = [arm["keys"][i] for i in ids]
            h = np.stack([obs[f"{name}_{m}"][ids] for m in MESH])
            goal = np.array(arm["goal"])
            center, eps = h.copy(), np.zeros((3, 2))
            aligned = True
            for g, m in enumerate(MESH[1:], 1):
                for i, k in enumerate(keys):
                    tag = f"{m}_{k}"
                    item = proof["rows"][tag]
                    diag = item["diagnostics"][0]
                    edge = item["stencil"]
                    center[g, i] = estimates[tag]
                    d = np.array(item["radii"])
                    eps[g, i] = np.linalg.norm(d)
                    err = center[g, i]-h[g, i]
                    actual = np.array([np.linalg.norm(block, 2) for block in (err[:-2], err[-2:])])
                    clean = not any(edge["mask_mismatch"]) and not edge["changed"]
                    aligned &= clean
                    coverage[tag] = dict(arm=name, mesh=m, i=ids[i], outer=actual[0], core=actual[1],
                                         W_bound=d[0], C_bound=d[1], radius=eps[g, i], error=mag(err),
                                         covered=int(np.all(actual <= d)), aligned=int(clean),
                                         clipped=diag["altered_cells"], sealed=diag["sealed_pressure_points"],
                                         links=edge["links"], alpha_max=edge["alpha_max"], sec=diag["sec"])
            state = pair_interval(center, eps, goal)
            delta = np.diff(losses(extend(h), goal), axis=1)[:, 0]
            margin = delta.min()+delta.max()
            lo, hi = state["limits"]
            real = int(margin <= 0.)
            chosen = int(e["selected"] != 0)
            final = int(state["upper"][1] <= state["upper"][0])
            if not np.all(mag(extend(center)-extend(h)) <= extend(eps)+1.e-11):
                field = 0
            else:
                field = 1
            result.append(dict(arm=name, stage=stage, proposal=ids[1], selected=ids[chosen],
                               actual_best=ids[real], initial_resolved=int(e["history"][0]["resolved"]),
                               refinements=len(e["history"])-1, online_resolved=int(e["history"][-1]["resolved"]),
                               online_correct=int(real == chosen), full_check=ids[final], aligned=int(aligned),
                               covered=field, margin=margin, lower=lo, upper=hi, width=hi-lo,
                               resolved=int(state["resolved"]), correct=int(real == final),
                               sign_cover=int(lo-1.e-11 <= margin <= hi+1.e-11)))
    return result, list(coverage.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, help="add the saved correction fields from a completed limit_tail run")
    a = p.parse_args()
    if a.work:
        collect(a.work.resolve())
    source = read(DATA/"limit_results.json")
    proof = read(DATA/"limit_certificates.json")
    with np.load(DATA/"limit_mac.npz") as mac, np.load(DATA/"limit_certificates.npz") as est:
        tests, coverage = verify(source, proof, mac, est)
    rows("limit_pair_checks.csv", tests)
    rows("limit_full_bounds.csv", coverage)
    print("corrected layouts", len(coverage), "covered", sum(r["covered"] for r in coverage))
    print("pairs", len(tests), "separated", sum(r["resolved"] for r in tests))


if __name__ == "__main__":
    main()
