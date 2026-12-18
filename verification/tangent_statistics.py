"""Replay all R6 and correction decisions against independent device data."""
import numpy as np

from .collect_limit import read
from .grid_forecast import digest
from .grid_policy import losses, risk
from .limit_policy import pair_interval
from .limit_search import extend
from .limit_statistics import METRICS, mag, rows
from .limit_wall import MESH
from .limit_work import blocks_for_arm, charge
from .neighbor_fields import DATA
from .tangent_design import outcome
from .tangent_model import fit, predict, scale
from .tangent_policy import BUDGET, choose


def pairs(x, y):
    i, j = np.triu_indices(len(x), 1)
    return (1.+np.mean(np.sign(x[i]-x[j])*np.sign(y[i]-y[j])))/2.


def generation(name, rec, ids, fields, z, h, goal, out):
    obj = rec["stages"]["plain"]
    pilots = [obj["index"][t] for t in obj["pilots"]]
    anchor = pilots.index(0)
    model = fit(ids[pilots], fields[pilots], z[:, pilots], anchor, scale(fields[pilots], anchor))
    start = h[0, 0]+(z[:, 0]-z[0, 0])
    hat, radius = [], []
    for i, d in zip(ids, fields, strict=True):
        delta, dist = predict(*model, i, d)
        hat.append(delta)
        radius.append(dist)
    hat = np.stack(hat, axis=1)
    np.testing.assert_allclose(hat[:, pilots], z[:, pilots]-z[:, [0]], atol=1.e-10)
    original = np.broadcast_to(fields-fields[0], z.shape)
    valid = [i for i in range(len(ids)) if i not in pilots]
    actual = h-h[:, [0]]
    truth = losses(extend(h), goal)
    for mode, base in (("shared", original), ("integral", hat), ("all_R6", z-z[:, [0]])):
        target = extend(start[:, None]+base)
        err = mag(target-extend(h))
        cost = losses(target, goal)
        for g, m in enumerate((*MESH, "proxy")):
            mm = extend(base-base[0])[g]-extend(actual-actual[0])[g]
            zz = extend(base-base[0])[g]-extend(z-z[:, [0]]-z[0]+z[0, 0])[g]
            out.append(dict(arm=name, model=mode, mesh=m, count=len(valid),
                MAE=np.abs(cost[g, valid]-truth[g, valid]).mean(), field=err[g, valid].mean(),
                pairs=pairs(cost[g, valid], truth[g, valid]), mixed_mac=np.sum(mm[valid]**2),
                mixed_r6=np.sum(zz[valid]**2), projection=np.mean(np.array(radius)[valid])))
    return pilots


def work_row(key, bg, blocks, sec, obj, rec, labels, j):
    search = obj["search"]
    timing = search["timing"]
    row = dict(**key, darcy=search["unique"], evaluations=sum(len(r["trace"]) for r in search["runs"]),
               search_sec=timing["search"]-timing["anchor"]-search["generation"]["pilot_sec"])
    assert row["evaluations"] == 288
    charge(row, "mac", [labels[20][i] for i in (0, j)]+[dict(mesh=20, key=bg, sec=sec)], bg, blocks)
    charge(row, "port", rec["calls"], bg, blocks)
    charge(row, "lift", [x for q in rec["corrections"].values() for x in q["info"]], bg, blocks)
    assert (row["mac_calls"], row["port_calls"], row["lift_calls"]) == (3, BUDGET, 6)
    row["total_proxy_sec"] = row["search_sec"]+sum(row[k+"_proxy_sec"] for k in ("mac", "port", "lift"))
    return row


def arm(name, rec, layouts, mac, ports, lifts, sec, out):
    keys = rec["keys"]
    ids, fields = layouts[name], layouts[name+"_D"]
    bg, blocks = blocks_for_arm(name, keys, layouts)
    h = np.stack([mac[f"{name}_{m}"] for m in MESH])
    z = np.stack([ports[f"{name}_{m}"] for m in MESH])
    goal = np.array(rec["goal"])
    labels = {int(m): {q["i"]: q for q in rows_} for m, rows_ in rec["metrics"].items()}
    truth = losses(extend(h), goal)
    r, r4 = risk(truth[:3], "robust"), risk(truth, "robust")
    pilots = generation(name, rec, ids, fields, z, h, goal, out["generation"])
    for m, data in labels.items():
        for i, v in data.items():
            out["panel"].append(dict(arm=name, mesh=m, i=i, key=keys[i], pilot=int(i in pilots),
                R=r[i], R4=r4[i], proxy=truth[3, i], res=v["res"], **{k: v[k] for k in METRICS}))
    for tag, a in rec["corrections"].items():
        m, i = map(int, tag.split("_"))
        diff = lifts[name+"_"+tag]-h[MESH.index(m), i]
        err = np.array([np.linalg.norm(v, 2) for v in (diff[:-2], diff[-2:])])
        eps = a["bounds"]
        out["bounds"].append(dict(arm=name, mesh=m, i=i, field=mag(diff), radius=np.linalg.norm(eps),
            covered=int(np.all(err <= eps)), W=err[0], C=err[1], bW=eps[0], bC=eps[1]))
    for s, obj in rec["stages"].items():
        ip, ix = obj["pilots"], obj["index"]
        assert [ix[i] for i in ip] == pilots and ix[0] == 0
        test = [i for i in range(len(ix)) if i not in ip]
        for policy, rec0 in obj["decisions"].items():
            key = dict(arm=name, stage=s, policy=policy)
            called = set()

            def lookup(g, i):
                if (g, i) in called:
                    raise AssertionError("double count")
                called.add((g, i))
                return z[g, ix[i]]

            local, hat, trace = choose(h[0, 0], goal, ids[ix], ip, policy, lookup)
            j = ix[local]
            assert local == rec0["proposal"] and j != 0
            assert rec0["pre"]["fields"] == digest(h[0, 0], goal, hat)
            assert len(trace) == len(rec0["pre"]["trace"])
            uses = {(c["mesh"], c["key"]) for c in rec0["calls"]}
            expected = {(MESH[g], keys[ix[i]]) for g, i in called} | {(m, bg) for m in MESH}
            assert expected == uses and len(uses) == BUDGET
            assert {(c["mesh"], c["key"]) for c in obj["search"]["generation"]["r6"]} <= uses
            y = extend(h[0, 0]+(hat-hat[0, 0]))
            for t, old in zip(trace, rec0["pre"]["trace"], strict=True):
                assert t.get("query") == old.get("query") and t["j"] == old["j"]
                np.testing.assert_allclose(t["losses"], old["losses"], atol=1.e-10)
            losses_pre = losses(y, goal)
            for g, m in enumerate((*MESH, "proxy")):
                a = truth[g, np.array(ix)[test]]
                b = losses_pre[g, test]
                prior = np.array(trace[0]["losses"])[g, test]
                diff = y[g, test]-extend(h)[g, np.array(ix)[test]]
                out["prediction"].append(dict(**key, mesh=m, count=len(test),
                    before=abs(prior-a).mean(), MAE=abs(b-a).mean(),
                    field=mag(diff).mean(), pairs=pairs(a, b), hit=int(a.argmin() == b.argmin())))
            pair = np.stack([h[0, 0], h[0, j]])[None]+(hat[:, [0, local]]-hat[0, [0, local]])
            np.testing.assert_allclose(rec0["post"], outcome(pair, goal), atol=1.e-10)
            radius = np.zeros((3, 2))
            for g, m in enumerate(MESH[1:], 1):
                for a, cand in enumerate((0, j)):
                    tag = f"{m}_{cand}"
                    pair[g, a] = lifts[name+"_"+tag]
                    eps = rec["corrections"][tag]["bounds"]
                    np.testing.assert_array_equal(eps, rec0["corrections"][f"{g}_{a}"]["bounds"])
                    radius[g, a] = np.linalg.norm(eps)
            state = pair_interval(pair, radius, goal)
            for item in ("upper", "limits", "values", "widths"):
                np.testing.assert_allclose(state[item], rec0["state"][item], atol=1.e-11)
            margin = outcome(h[:, [0, j]], goal)
            lo, hi = state["limits"]
            assert lo-1.e-9 <= margin <= hi+1.e-9
            i = ix[rec0["selected"]]
            assert i == (j if state["upper"][1] <= state["upper"][0] else 0)
            assert keys[i] == rec0["key"]
            best = r[ix].min()
            out["decisions"].append(dict(**key, n=len(ix), proposal=j, selected=i, oracle=r.argmin(),
                menu_best=ix[r[ix].argmin()], R=r[i], R4=r4[i], excess=r[i]-r.min(),
                floor=best-r.min(), selection=r[i]-best, pair_floor=min(r[0], r[j])-best,
                pair_cost=r[i]-min(r[0], r[j]), optimal=int(r[i] <= r.min()+1.e-12),
                unlifted=ix[rec0["unlifted"]], mean=truth[:3, i].mean(), worst=truth[:3, i].max(),
                proxy=truth[-1, i], resolved=int(state["resolved"]),
                correct=int(i == (j if margin <= 0 else 0)), margin=margin, lo=lo, hi=hi,
                **{f"L{m}": labels[m][i]["L"] for m in labels}))
            for m in labels:
                v = labels[m][i]
                out["metrics"].append(dict(**key, selected=i, mesh=m, **{k: v[k] for k in METRICS}))
            out["work"].append(work_row(key, bg, blocks, sec, obj, rec0, labels, j))


def main():
    archive = read(DATA/"tangent_results.json")
    out = {k: [] for k in ("generation", "panel", "bounds", "prediction", "decisions", "work", "metrics")}
    with (np.load(DATA/"tangent_layouts.npz") as layouts, np.load(DATA/"tangent_mac.npz") as mac,
          np.load(DATA/"tangent_ports.npz") as ports, np.load(DATA/"tangent_lift.npz") as lifts):
        for name, rec in archive["cases"].items():
            arm(name, rec, layouts, mac, ports, lifts, archive["background_sec"], out)
    assert len(out["decisions"]) == 180
    for key, values in out.items():
        rows("tangent_"+key+".csv", values)
    print("Mean R, excess, generation, selection, M35, M40")
    for s, p in dict.fromkeys((d["stage"], d["policy"]) for d in out["decisions"]):
        subset = [d for d in out["decisions"] if (d["stage"], d["policy"]) == (s, p)]
        print(s, p, *(round(np.mean([d[k] for d in subset]), 7)
                      for k in ("R", "excess", "floor", "selection", "L35", "L40")))


if __name__ == "__main__":
    main()
