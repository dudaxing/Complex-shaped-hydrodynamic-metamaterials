"""Counterfactual single-cell and joint R6 solves of the nine first pair proposals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from reproduction import geometry
from . import bridge_cloak as bc
from .bridge_fields import SYSTEMS, GROUPS, LIB, SHELL, background, field, refs, library, ids_for
from .bridge_model import ARMS, STARTS, TRAIN, DATA, frozen, folder, grade, observed, scale
from .bridge_library import signature
from .fab_adjoint import evaluate
from .fab_search import unpack
from .joint_catalog import domain
from .neighbor_fields import geometry_id, masks, persist
from .tol_response import couple, write_table

D = bc.DEVICE
NAMES = ("start", "a", "b", "pair")
MASK = dict(inc=3, alt=0, repair=12)
CHANNEL = {s: SHELL if s == SHELL else LIB[s] for _, s in SYSTEMS}
EXPECTED = tuple((arm, start) for arm in ARMS for start in STARTS)
GOAL = np.eye(2)*np.exp(-1.)


def proposals(base, sid, params, menu, sig):
    info = {}
    layouts = bc.layouts()
    for arm, start in EXPECTED:
        path = folder(base, arm)/f"run_{D}_{start}"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if (meta["device"], meta["arm"], meta["variant"], meta["anchor"],
                tuple(meta["signatures"])) != (D, arm, start, start, sig):
            raise ValueError("Unexpected search history")
        np.testing.assert_allclose(meta["goal"], GOAL, rtol=0., atol=1.e-14)
        center, probe = (meta["rows"][i] for i in (0, 4))
        edits = [move for step in probe["history"] for move in step]
        if (len(edits) != 2 or probe["radius"] != 2 or probe["rule"] != "pair"
                or center["rule"] != "center" or center["radius"] != 0):
            raise ValueError("Expected first radius-two pair")
        with np.load(path.with_suffix(".npz")) as f:
            cur, both = f["indices"][[0, 4]]
        codes = np.tile(cur, (4, 1))
        for i, (p, dest) in enumerate(edits, start=1):
            if dest not in menu[:, p] or dest == cur[p]:
                raise ValueError("Move outside domain")
            codes[i, p] = codes[-1, p] = dest
        if not np.array_equal(codes[-1], both) or np.count_nonzero(cur != both) != 2:
            raise ValueError("Counterfactual displacement mismatch")
        keys = [geometry_id(*unpack(x, sid, params)) for x in codes]
        if (keys[0] != center["key"] or keys[3] != probe["key"]
                or keys[0] != geometry_id(*layouts[MASK[start]])
                or keys[0] != geometry_id(*frozen()[D, start])):
            raise ValueError("Input layouts changed")
        info[arm, start] = dict(codes=codes, keys=keys, edits=edits, atoms=len(probe["history"]),
                                start_z=center["z"], pair_z=probe["z"], tangent=probe["tangent"])
    return info


def stamp(m, s, sig, key, runs):
    ids = [[arm, v, *rec["keys"]] for (arm, v), rec in runs.items()]
    return hashlib.sha256(json.dumps([m, s, sig, key, ids, 6]).encode()).hexdigest()


def solve(job):
    base, m, s = job
    sid, params, _, menu, sig = domain(base.parent/"Joint1", D)
    key = signature(sid, params)
    runs = proposals(base, sid, params, menu, sig)
    path = base.with_name(base.name+"_local")/f"M{m}_{s}.npz"
    tag = stamp(m, s, sig, key, runs)
    if path.is_file():
        with np.load(path) as f:
            if f["stamp"].item() != tag:
                raise ValueError("Stale joint cache")
        return
    t = perf_counter()
    core, shell, outer = masks(geometry, D)
    obs = core.ravel(), outer.ravel(), GOAL
    lib = library(base, D, m, s, sig, key)
    bg = refs(background(base.parent, D, m, s), s)
    load = perf_counter()-t
    results = []
    for rec in runs.values():
        for x in rec["codes"][1:]:
            active = ids_for(x, s, shell.ravel(), len(sid))
            t = perf_counter()
            u, _, _, residual = evaluate(lib, active, bg, obs)
            results.append((u.reshape(50, 50, 2, 2), residual, perf_counter()-t))
    fields, residual, seconds = map(np.stack, zip(*results, strict=True))
    persist(path, fields=fields, residual=residual, seconds=seconds, load=load, stamp=tag,
            digest=hashlib.sha256(fields.tobytes()).hexdigest())
    print(m, s, len(results), round(seconds.sum(), 3), flush=True)


def read_fields(base, m, s, sig, key, runs):
    with np.load(base.with_name(base.name+"_local")/f"M{m}_{s}.npz") as f:
        u = f["fields"]
        if (f["stamp"].item() != stamp(m, s, sig, key, runs) or u.shape != (27, 50, 50, 2, 2)
                or not np.isfinite(u).all() or hashlib.sha256(u.tobytes()).hexdigest() != f["digest"]
                or not np.all((f["residual"] >= 0.) & (f["residual"] < 1.e-7))
                or not np.all(f["seconds"] > 0.)):
            raise ValueError("Invalid joint cache")
        return u, f["residual"], f["seconds"], float(f["load"])


def regional(edits):
    (p, x), (q, y) = edits
    a, b = [np.array(divmod(i, 50)) for i in (p, q)]
    pa, pb = .8*(a-24.5), .8*(b-24.5)
    return dict(cell_a=p, cell_b=q, dest_a=x, dest_b=y, distance_mm=np.linalg.norm(pa-pb),
                radius_a_mm=np.linalg.norm(pa), radius_b_mm=np.linalg.norm(pb),
                inverse=int(p+q == 2499), distant=int(np.sum((a-b)**2) >= 100))


def inspect(q, ref, probe, state_idx):
    vectors, scores, z = {}, {}, []
    for k, u in zip(NAMES, q, strict=True):
        vectors[k] = bc.parts(u, ref)
        r = scores[k] = bc.score(D, u, ref)
        z.append([r["Gxx"], r["Gxy"], r["Gyy"], r["Cxx"]-GOAL[0, 0], r["Cxy"],
                  r["Cyx"], r["Cyy"]-GOAL[1, 1]])
    for i, name in ((0, "start_z"), (3, "pair_z")):
        np.testing.assert_allclose(z[i], probe[name][state_idx], rtol=0., atol=2.e-11)
    out = bc.interaction(vectors, scores, NAMES)
    tangent = np.asarray(probe["tangent"][state_idx])
    tl, te, _ = observed(D, tangent, GOAL)
    xx, xy, yy = tangent[:3]
    out["tangent_min_eig"] = .5*(xx+yy-np.hypot(xx-yy, 2*xy))
    out["L_tangent"], out["E_tangent"] = tl, te
    for k in ("E", "L", "J"):
        h, a, b, p = [scores[m][k] for m in NAMES]
        out.update({k+"_start": h, k+"_a": a-h, k+"_b": b-h, k+"_pair": p-h,
                    k+"_interaction": p-a-b+h, k+"_better_both": int(p < min(a, b, h)),
                    k+"_rescue": int(p < h <= max(a, b)), k+"_opposite": int((a-h)*(b-h) < 0.)})
    for tag, section in (("outer", slice(0, 2)), ("inner", slice(2, 3))):
        h, a, b, p = [np.vstack(vectors[k][section]) for k in NAMES]
        x, y, both = a-h, b-h, p-h
        norm = np.linalg.norm(x)+np.linalg.norm(y)
        out[tag+"_cancel"] = 1.-np.linalg.norm(x+y)/norm
        out[tag+"_relative_cross"] = np.linalg.norm(both-x-y)/norm
    # Store differences directly. Recovering a tiny mixed field from four
    # absolute Grams would amplify roundoff before taking its norm.
    h, a, b, p = (np.vstack(vectors[k]) for k in NAMES)
    changes = (h, a-h, b-h, p-a-b+h)
    n = len(vectors["start"][0])
    increment = [(x[:n], x[n:2*n], x[2*n:]) for x in changes]
    return out, np.stack(z), bc.gram(increment)


def export(base, root):
    sid, params, _, menu, sig = domain(base.parent/"Joint1", D)
    key = signature(sid, params)
    runs = proposals(base, sid, params, menu, sig)
    old = bc.layouts()
    costs, table, summary, grades, grams, pred = [], [], [], [], {}, {}
    results = {case: [] for case in runs}
    for m, s in SYSTEMS:
        raw, residual, seconds, load = read_fields(base, m, s, sig, key, runs)
        starts, _ = bc.model_fields(root, m, CHANNEL[s], old)
        for i, ((arm, v), run) in enumerate(runs.items()):
            meta = dict(arm=arm, start=v, mesh=m)
            for k in range(3):
                j = i*3+k
                costs.append(dict(**meta, source=s, kind=NAMES[k+1], key=run["keys"][k+1],
                                  residual=residual[j], seconds=seconds[j], load=load if j == 0 else 0.,
                                  raw_sha256=hashlib.sha256(raw[j].tobytes()).hexdigest()))
            truth = field(folder(base, arm), D, v, frozen()[D, v], m, s)
            u = np.concatenate([truth[None], truth[None]+(raw[3*i:3*i+3]-starts[MASK[v]])])
            for name, (h, g, bg) in zip(GROUPS[s], refs(background(base.parent, D, m, s), s), strict=True):
                idx = TRAIN.index((m, name))
                if len(results[arm, v]) != idx:
                    raise ValueError("Unexpected state order")
                flows = [couple(item, h, g) for item in u]
                q, z, gram = inspect(flows, couple(bg, h, g), run, idx)
                table.append(dict(**meta, scenario=name, **q))
                results[arm, v].append(z)
                grams[f"{arm}_{v}_M{m}_{name}"] = gram
    for (arm, v), run in runs.items():
        all_z = np.stack(results[arm, v], axis=1)
        tangent = np.asarray(run["tangent"])
        meta = dict(arm=arm, start=v)
        for kind, token, z in zip((*NAMES, "tangent"), (*run["keys"], run["keys"][-1]),
                                  (*all_z, tangent), strict=True):
            grades.append(dict(**meta, kind=kind, key=token, **grade(D, "bridge", z, GOAL)))
        pred[f"{arm}_{v}"] = np.concatenate([all_z, tangent[None]])
        panel = [q for q in table if q["arm"] == arm and q["start"] == v]
        point = dict(**meta, key=run["keys"][-1], atoms=run["atoms"], **regional(run["edits"]))
        for k in ("E", "L"):
            for sub in ("opposite", "rescue", "better_both"):
                point[k+"_"+sub] = sum(r[k+"_"+sub] for r in panel)
            point[k+"_positive"] = sum(r[k+"_pair"] > 0. for r in panel)
            for sub in ("a", "b", "pair", "interaction"):
                point[k+"_"+sub+"_um_s"] = max(scale(r["scenario"])*r[k+"_"+sub] for r in panel)
            gap = [r[k+"_start"]+r[k+"_pair"]-r[k+"_tangent"] for r in panel]
            cross = [r[k+"_interaction"] for r in panel]
            point[k+"_tangent_mae"] = np.mean(np.abs(gap))
            point[k+"_additive_mae"] = np.mean(np.abs(cross))
            point[k+"_rest_mae"] = np.mean(np.abs(np.subtract(gap, cross)))
            point[k+"_sign_mismatch"] = sum((r[k+"_pair"] > 0.) != (r[k+"_tangent"] > r[k+"_start"])
                                            for r in panel)
        for k in ("outer_cancel", "inner_cancel", "outer_relative_cross", "inner_relative_cross",
                  "even_cos", "odd_cos", "odd_amplitude"):
            y = [r[k] for r in panel]
            point[k+"_mean"] = np.mean(y)
            point[k+"_max"] = max(y)
        summary.append(point)
    if len(costs) != 270 or len(table) != 162 or len(grades) != 45:
        raise ArithmeticError("Incomplete first-pair audit")
    for name, rows in (("cost", costs), ("metrics", table), ("summary", summary), ("grades", grades)):
        write_table(DATA/f"bridge_local_{name}.csv", rows)
    np.savez_compressed(DATA/"bridge_local_gram.npz", **grams, **pred)
    print("First pair audit", len(costs), len(table), len(grades), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("output/Bridge1"))
    p.add_argument("--root", type=Path, default=bc.ROOT, help="bridge_cloak_fields cache")
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    base = args.base.resolve()
    base.with_name(base.name+"_local").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(solve, [(base, m, s) for m, s in SYSTEMS]))
    export(base, args.root.resolve())
    from .bridge_local_plot import plot
    from .bridge_local_split import export as split_errors
    split_errors()
    plot()
