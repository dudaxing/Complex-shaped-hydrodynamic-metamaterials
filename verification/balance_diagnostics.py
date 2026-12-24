"""Fixed-pool counterfactuals, verification-only MAC predictions and endpoint identities."""
from itertools import product
import numpy as np
from .balance_model import DATA, PRIORITY, CASES, MESHES, TOL, names, anchor, limits, values, function
from .fab_panel import read
from .joint_select import EXTRA


def loss_terms(q, goal):
    """All terms are nonnegative for an orientation-preserving transfer."""
    x, y, z, w = (float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy"))
    a = complex(x+w, z-y)/2
    b = abs(complex(x-w, z+y))/2
    target = complex(goal[0, 0], goal[1, 0])
    if abs(a) <= b or not abs(target) > 0:
        raise ValueError("Orientation or target")
    j = abs(a-target)+b
    terms = np.array([float(q["E"])**2, (abs(a)-abs(target))**2,
                      4*abs(a*target)*np.sin(np.angle(a/target)/2)**2, b*(2*j-b)])
    if not (abs(j-float(q["J"])) < 1.e-10 and abs(terms.sum()-float(q["L"])**2) < 1.e-11):
        raise ArithmeticError("Loss decomposition")
    return terms


def endpoints(d, bank, obs, goal):
    winner, = [k for k, r in bank.items() if int(r["chosen"])]
    for name in ("guard", "joint"):
        v = anchor(d, name)
        for row, ref in zip(obs[winner], obs[v], strict=True):
            if (row["mesh"], row["scenario"]) != (ref["mesh"], ref["scenario"]):
                raise ValueError("Endpoint mismatch")
            terms = loss_terms(row, goal)-loss_terms(ref, goal)
            yield dict(device=d, baseline=name, tag=winner, mesh=row["mesh"], scenario=row["scenario"],
                       **{"delta_"+k: float(row[k])-float(ref[k]) for k in ("L", "gain", "F", "b")},
                       delta_L2=float(row["L"])**2-float(ref["L"])**2,
                       **dict(zip(("exterior", "scale", "angle", "skew"), terms, strict=True)))


def policies(d, bank, obs):
    """Toggle the crossed training case, the extra nominal cap and the regret term."""
    _, n, _, _, ref = limits(d)
    g = anchor(d, "guard")
    loss = {t: values(d, entries)[0] for t, entries in obs.items()}
    for cross, nominal, regret in product((0, 1), repeat=3):
        ii = [i for i in range(len(CASES)) if cross or i % 6 != 5]
        tail = [i for i in ii if i % 6]
        w = max(loss[g][ii])
        scale = min(w, max(loss["joint"][ii]))
        pool, points = [], []
        for t, r in bank.items():
            if not int(r["functional" if cross else "old_ok"]):
                continue
            a = float(r["N"])/n
            if nominal and a > 1+TOL:
                continue
            b = max(loss[t][ii])/scale
            c = max(loss[t][tail]/ref[tail])
            s = (max(a, b, 1+.35*(c-1))+.12*(a+b+c) if regret else max(a, b)+.12*(a+b))
            safe = int(max(loss[t][ii])/w <= 1+TOL)
            points.append((-safe, s, a, b, c if regret else 0))
            pool.append(t)
        tag = pool[min(range(len(pool)), key=points.__getitem__)] if pool else ""
        if cross and nominal and regret and (not tag or not int(bank[tag]["chosen"])):
            raise ArithmeticError("Decision mismatch")
        yield dict(device=d, cross=cross, nominal=nominal, regret=regret, valid=len(pool),
                   protected=sum(-p[0] for p in points), tag=tag, **{
                       k: bank[tag][k] if tag else "" for k in ("N", "W", "R", "feasible", "chosen")})


def analyze(front, direct, folder=DATA):
    out = dict(effects=[], toggles=[], transfer=[])
    with np.load(folder/"balance_observations.npz", allow_pickle=False) as file:
        for d in PRIORITY:
            bank = {r["tag"]: dict(r) for r in front if r["device"] == d}
            obs = {t: [q for q in direct if q["device"] == d and q["tag"] == t] for t in bank}
            for entry in bank.values():
                entry["old_ok"] = int(all(float(entry[k]) <= (1+TOL)*float(bank["fab"][k])
                                          for k in names(d)[:-2]))
            out["effects"].extend(endpoints(d, bank, obs, file[d+"__goal"]))
            out["toggles"].extend(policies(d, bank, obs))
    for q in read(folder/"balance_panel.csv"):
        if q["scenario"] not in EXTRA:
            continue
        if q["method"] != "MAC":
            raise ValueError("Expected two extra MAC channels")
        actual, pred = [function(q["device"], *(float(q[p+k]) for k in ("E", "angle_deg", "gain")))
                        for p in ("", "estimate_")]
        out["transfer"].append(dict(device=q["device"], mesh=q["mesh"], scenario=q["scenario"],
                                    direct_L=float(q["L"]), predicted_L=float(q["estimate_L"]),
                                    delta_L=float(q["estimate_L"])-float(q["L"]), direct_F=actual,
                                    predicted_F=pred, delta_F=pred-actual))
    return out
