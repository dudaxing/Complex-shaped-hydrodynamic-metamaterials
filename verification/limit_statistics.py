"""Offline scoring only. All policies share the union of both generated menus."""
import csv
import numpy as np

from .collect_limit import read
from .grid_policy import losses, risk
from .limit_design import MODES
from .limit_policy import propose, update
from .limit_search import K, REF, STAGES, extend
from .limit_wall import MESH
from .neighbor_fields import DATA, norms
from .study_lattice_mfdco import dump

METRICS = ("E", "J", "L", "cv", "Ep_worst_mPa", "polar_iso_gain", "polar_rot_deg")
REFINED = .008623608013611634


def rows(filename, data):
    with (DATA/filename).open("w", encoding="utf8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=data[0], lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def mean(items):
    a = list(items)
    return {k: float(np.mean([x[k] for x in a])) for k in a[0]}


def mag(diff):
    return np.hypot(*(np.linalg.norm(d, ord=2, axis=(-2, -1))
                      for d in (diff[..., :-2, :], diff[..., -2:, :])))


def linear(x, target):
    u = np.array(x, float)
    t = u-u.mean()
    return np.ones(len(x))/len(x)+t*((target-u.mean())/(t@t))


def transport_weights(k_target, m):
    h = 1./np.array(MESH)
    X = np.column_stack((np.ones(len(h)), (K-REF)/REF, h))
    z = 0. if m is None else 1./m
    return dict(carry=np.array([0., 0., 1.]), average=np.ones(3)/3,
                linear=linear(h, z), quadratic=linear(h*h, z*z),
                cell=linear(K, k_target),
                joint=np.linalg.solve(X.T, [1., (k_target-REF)/REF, z]))


def extrapolation(name, rec, mac, meta, fit, limits):
    goal = np.array(rec["goal"])
    h = np.stack([mac[f"{name}_{m}"] for m in MESH])
    for m in (33, 35, 40):
        i = [r["i"] for r in rec["metrics"][str(m)]]
        values = mac[f"{name}_{m}"]
        k = meta["backgrounds"][str(m)]["periodic"]
        for method, w in transport_weights(k, m).items():
            z = np.tensordot(w, h[:, i], axes=1)
            diff = mag(z-values)
            for j, row in enumerate(i):
                pred = norms(z[j], goal)["L"]
                actual = norms(values[j], goal)["L"]
                fit.append(dict(arm=name, i=row, mesh=m, method=method, predicted=pred,
                                actual=actual, abs_L=abs(pred-actual), field=float(diff[j])))
    v = transport_weights(REF, None)
    v["refined"] = linear(K, REFINED)
    y = {k: np.tensordot(w, h, axes=1) for k, w in v.items()}
    s = {k: losses(x[None], goal)[0] for k, x in y.items()}
    for j, key in enumerate(rec["keys"]):
        limits.append(dict(arm=name, i=j, key=key, **{k: a[j] for k, a in s.items()},
                           ref_sensitivity=mag(y["refined"][j]-y["cell"][j])))


def accuracy(h, est, goal):
    a, b = (losses(t[:, 1:], goal) for t in (h, est))
    i, j = np.triu_indices(a.shape[1], 1)
    pairs = np.sign(a[:, i]-a[:, j])*np.sign(b[:, i]-b[:, j])
    err = mag(est[:, 1:]-h[:, 1:])
    return {m: dict(MAE=float(np.mean(abs(x-y))), pairs=float((1+p.mean())/2),
                    hit=int(np.argmin(y) == np.argmin(x)), field=float(e.mean()))
            for m, x, y, p, e in zip((*MESH, "proxy"), a, b, pairs, err, strict=True)}


def audit_lifts(name, rec, h, lifts):
    results = []
    for tag, row in rec["lifts"].items():
        m, i = row["mesh"], row["i"]
        x = lifts[name+"_"+tag]-h[MESH.index(m), i]
        actual = np.array([np.linalg.norm(a, 2) for a in (x[:-2], x[-2:])])
        eps = np.array(row["radii"])
        info = row["info"][0]
        results.append(dict(arm=name, mesh=m, i=i, outer=actual[0], core=actual[1],
                            E_bound=eps[0], J_bound=eps[1], radius=float(np.linalg.norm(eps)),
                            error=float(np.linalg.norm(actual)), covered=int(np.all(actual <= eps)),
                            clipped=info["altered_cells"], sealed=info["sealed_pressure_points"],
                            sec=info["sec"], res=info["rel_res"]))
    return results


def ranking(name, rec, mac, ports, lifts, decisions, panel, bounds):
    goal = np.array(rec["goal"])
    h = np.stack([mac[f"{name}_{m}"] for m in MESH])
    z = np.stack([ports[f"{name}_{m}"] for m in MESH])
    full = extend(h)
    truth = losses(full, goal)
    r = risk(truth[:3], "robust")
    r4 = risk(truth, "robust")
    labels = {int(m): {f["i"]: f for f in data} for m, data in rec["metrics"].items()}
    for j, key in enumerate(rec["keys"]):
        for g, m in enumerate(MESH):
            f = labels[m][j]
            panel.append(dict(arm=name, i=j, key=key, mesh=m, **{k: f[k] for k in METRICS},
                              proxy=truth[3, j], R=r[j], R4=r4[j], res=f["res"], ndof=f["ndof"]))
    bounds.extend(audit_lifts(name, rec, h, lifts))
    detail = dict(oracle=int(r.argmin()), R_star=float(r.min()), R4_star=float(r4.min()),
                  count=len(r), stages={})
    for s, obj in rec["stages"].items():
        ix = obj["index"]
        h0 = h[0, 0]
        search = obj["search"]
        costs = search["timing"]
        # Replace the measured wall clock of cached anchors/ports by their isolated logs.
        # The anchor callback already includes the three early-generation port lookups.
        base_sec = costs["search"]-costs["anchor"]
        best = float(r[ix].min())
        item = detail["stages"][s] = dict(best=best, floor=float(best-r.min()),
                                          best_mean=float(truth[:3, ix].mean(0).min()),
                                          predictions={}, methods={})
        for mode in MODES:
            e = obj["methods"][mode]
            method = "screen" if mode == "adaptive" else mode
            j, o, pre = propose(h0, goal, lambda g, i: z[g, ix[i]], method)
            assert j == e["proposal"]
            np.testing.assert_allclose(pre["forecast"], e["lock"]["forecast"], atol=2.e-11)
            i, y, loss = update(h0, h[0, ix[j]], goal, o, j, method)
            np.testing.assert_allclose(loss, e["post"], atol=2.e-11)
            if mode != "adaptive":
                assert i == e["selected"]
            prior = extend(h0+(o-o[0, 0]))
            item["predictions"][mode] = accuracy(full[:, ix], prior, goal)
            winner = ix[e["selected"]]
            proposal = ix[j]
            timed = {}
            for step in e.get("lifted", []):
                for a in step["info"]:
                    timed[a["mesh"], a["key"]] = a["sec"]
            r6 = sum(f["sec"] for f in e["calls"])
            lift_sec = sum(timed.values())
            mac_sec = labels[20][0]["sec"]+labels[20][proposal]["sec"]
            time = base_sec+r6+lift_sec+mac_sec
            row = dict(selected=winner, proposal=proposal, R=float(r[winner]), R4=float(r4[winner]),
                       excess=float(r[winner]-r.min()), optimal=int(winner == detail["oracle"]),
                       floor=float(best-r.min()), selection=float(r[winner]-best),
                       mean=float(truth[:3, winner].mean()), worst=float(truth[:3, winner].max()),
                       proxy=float(truth[3, winner]), ports=len(e["calls"]), port_sec=r6,
                       lift_calls=len(timed), lift_sec=lift_sec, mac_sec=mac_sec, total_sec=time,
                       **{f"L{m}": labels[m][winner]["L"] for m in (*MESH, 35)})

            item["methods"][mode] = row
            for m in (*MESH, 35):
                f = labels[m][winner]
                decisions.append(dict(arm=name, stage=s, method=mode, mesh=m, selected=winner,
                                      proposal=proposal, key=f["key"], **{k: f[k] for k in METRICS},
                                      R=row["R"], mean=row["mean"], worst=row["worst"],
                                      R4=row["R4"], proxy=row["proxy"], excess=row["excess"]))
            if mode == "screen":
                baseline = extend(h0+(z[:, ix]-z[0, 0]))
                radius = extend(np.array(pre["remaining"]))
                err = mag(prior-baseline)
                mismatch = abs(losses(prior, goal)-losses(baseline, goal))
                item["refinement"] = dict(calls=len(e["calls"])-12, active=int((radius > 0.).sum()),
                                          misses=int((err > radius+1.e-11).sum()),
                                          loss_misses=int((mismatch > radius+1.e-11).sum()),
                                          singleton=int(len(pre["screen"][-1]["active"]) == 1))
            if mode == "adaptive":
                label = s+"_"+name
                pair = lifts[label+"_pair"]
                rad = extend(lifts[label+"_error"])
                exact = full[:, [0, proposal]]
                estimates = extend(pair)
                err = mag(estimates-exact)
                per = losses(exact, goal)
                spread = per[:, 1]-per[:, 0]
                delta = spread.min()+spread.max()
                actual = 0 if delta > 0 else proposal
                lo, hi = e["history"][-1]["limits"]
                resolved = e["history"][-1]["resolved"]
                item["pair"] = dict(initial=int(e["history"][0]["resolved"]), resolved=int(resolved),
                                    strict=int(resolved and not e["untouched"]),
                                    steps=len(e["history"])-1, correct=int(actual == winner),
                                    false=int(resolved and actual != winner),
                                    field_cover=int(np.all(err <= rad+1.e-11)),
                                    sign_cover=int(lo-1.e-11 <= delta <= hi+1.e-11),
                                    sign=float(delta), width=float(hi-lo),
                                    loss_MAE=float(np.mean(abs(per[1:]-losses(estimates, goal)[1:]))))
    return detail


def summarize(cases, fit, bounds):
    output = dict(R_star=float(np.mean([v["R_star"] for v in cases.values()])),
                  N=sum(v["count"] for v in cases.values()), methods={}, errors={}, diagnostics={})
    for stage in STAGES:
        d = [case["stages"][stage] for case in cases.values()]
        output["diagnostics"][stage] = {k: mean([a[k] for a in d]) for k in ("pair", "refinement")}
        for mode in MODES:
            key = stage+"_"+mode
            output["methods"][key] = mean([{k: v for k, v in a["methods"][mode].items()
                                           if k not in ("selected", "proposal")} for a in d])
            if mode != "adaptive":
                output["errors"][key] = {m: mean([a["predictions"][mode][m] for a in d])
                                         for m in (*MESH, "proxy")}
    output["transfer"] = {}
    for m in (33, 35, 40):
        part = [t for t in fit if t["mesh"] == m]
        output["transfer"][m] = {k: mean([{f: t[f] for f in ("abs_L", "field")}
                                         for t in part if t["method"] == k])
                                 for k in transport_weights(REF, m)}
    output["lift"] = {m: dict(count=len(p), covered=sum(t["covered"] for t in p),
                              clipped=sum(t["clipped"] for t in p),
                              max_ratio=float(max(t["error"]/t["radius"] for t in p)),
                              **mean([{k: t[k] for k in ("error", "radius", "sec")} for t in p]))
                      for m in MESH[1:] for p in [[t for t in bounds if t["mesh"] == m]]}
    return output


def main():
    meta = read(DATA/"limit_results.json")
    panel, decisions, bounds, fit, limits = [], [], [], [], []
    result = {}
    with (np.load(DATA/"limit_mac.npz") as mac, np.load(DATA/"limit_ports.npz") as ports,
          np.load(DATA/"limit_upgrades.npz") as lifts):
        for name, rec in meta["cases"].items():
            result[name] = ranking(name, rec, mac, ports, lifts, decisions, panel, bounds)
            extrapolation(name, rec, mac, meta, fit, limits)
    summary = summarize(result, fit, bounds)
    dump(DATA/"limit_statistics.json", dict(summary=summary, cases=result))
    for key, data in (("panel", panel), ("decisions", decisions), ("bounds", bounds),
                      ("transfer", fit), ("projections", limits)):
        rows("limit_"+key+".csv", data)
    for mode, item in summary["methods"].items():
        print(mode, *(round(item[k], 7) for k in ("R", "excess", "mean", "L35", "optimal")))


if __name__ == "__main__":
    main()
