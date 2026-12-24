"""Independently reconstruct the finite balance experiment from the repository."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import unittest

import numpy as np
from .test_guard_search import (DATA, DEVICES, MESHES, SYSTEMS, SOURCES,
                                actions, by, digest, goal, layouts, metrics, records)


OLD = ("fab", "joint", "secondary", "robustness", "nominal", "margin", "update")
STARTS = ("guard", "near", "joint")
SLOTS = ("balanced", "nom", "peak", "local")
SCENES = ("nominal", "short160", "mix_minus_1560_80", "mix_minus_1640_0", "plus5", "plus5_short160")
CASES = tuple(product(MESHES, SCENES))
TOL = 1.e-10
PLAN = (
    (("center", 0), ("balance", 2), ("balance", 6), ("balance", 18), ("balance", 44),
     ("regret", 8), ("peak", 12), ("margin", 4), ("nominal", 4), ("nominal", 16)),
    (("center", 0), ("balance", 1), ("balance", 4), ("balance", 12), ("balance", 28),
     ("margin", 3), ("peak", 6), ("nominal", 8)),
    (("center", 0), ("balance", 1), ("balance", 2), ("balance", 4), ("balance", 8), ("balance", 16),
     ("margin", 1), ("margin", 3), ("margin", 7), ("regret", 2), ("regret", 6), ("peak", 4), ("nominal", 4)),
)


def table(d, name):
    return by(records("balance_"+name), device=d)


@lru_cache(None)
def anchors(d):
    a = by(records("guard_front"), device=d)
    winner, = [q["tag"] for q in a if int(q["chosen"])]
    near = min((q for q in a if q["tag"] in OLD[3:] and q["tag"] != winner),
               key=lambda r: (max(0., float(r["max_ratio"])-1-TOL), float(r["N"])))
    return dict(guard=winner, near=near["tag"], joint="joint")


def decode(d, z, tangent=False):
    if z.shape != (12, 7) or not np.isfinite(z).all():
        raise ValueError("Invalid seven-observable array")
    vals = np.linalg.eigvalsh(z[:, [0, 1, 1, 2]].reshape(-1, 2, 2))
    C = z[:, 3:].reshape(-1, 2, 2)+goal(d)
    if (not tangent and vals.min() < -1.e-12) or np.min(np.linalg.det(C)) <= 0.:
        raise ValueError("Invalid Gram or core")
    return metrics(d, C, np.sqrt(np.maximum(0., vals[:, 1])))


def constraints(d, data):
    loss, func = (data[k].reshape(2, 6) for k in ("L", "F"))
    groups = dict(L0=loss[:, 0], F0=func[:, 0], Fpeak=func[:, :5].max(axis=1), Lplus=loss[:, 4])
    if d.endswith("rot"):
        groups["b0"] = data["b"][::6]
    groups["F6"] = func.max(axis=1)
    return {f"{k}_{m}": x for k, a in groups.items() for m, x in zip(MESHES, a, strict=True)}


@lru_cache(None)
def fixed(d):
    old = table(d, "history")
    reference = {}
    for tag in OLD:
        raw = by(old, tag=tag)
        if [(int(r["mesh"]), r["scenario"]) for r in raw] != list(CASES):
            raise ValueError("Unexpected historical grid or scenario")
        reference[tag] = {k: np.array([float(r[k]) for r in raw]) for k in ("L", "F", "b")}
    caps = constraints(d, reference["fab"])
    g, j = (reference[anchors(d)[s]]["L"] for s in ("guard", "joint"))
    nominal = min(max(g[::6]), max(j[::6]))
    ref = np.minimum(g, j)
    if not min(*caps.values(), *ref) > 1.e-12:
        raise ValueError("Nonpositive scale")
    return caps, nominal, max(g), min(max(g), max(j)), ref


def score(test, d, r, data, prefix=""):
    caps, n0, wg, w0, ref = fixed(d)
    h = constraints(d, data)
    ratios = {k: x/caps[k] for k, x in h.items()}
    loss = data["L"]
    n, w = max(loss[::6]), max(loss)
    regret = max(loss[i]/ref[i] for i in range(len(loss)) if i % 6)
    merit = max(n/n0, w/w0, .65+.35*regret)+.12*(n/n0+w/w0+regret)
    u = max(ratios.values())
    fields = dict(N=n, W=w, R=regret, score=merit, max_ratio=u, **h)
    np.testing.assert_allclose([float(r[prefix+k]) for k in fields], list(fields.values()),
                               rtol=1.e-11, atol=1.e-10)
    test.assertAlmostEqual(ratios[r[prefix+"binding"]], u, delta=1.e-10)
    test.assertEqual(int(r[prefix+"functional"]), int(u <= 1.+TOL))
    ok = u <= 1.+TOL and n <= n0*(1.+TOL)
    test.assertEqual(int(r[prefix+"feasible"]), int(ok))
    test.assertEqual(int(r[prefix+"protected"]), int(ok and w <= wg*(1.+TOL)))
    if "merit" in r and not prefix:
        excess = [max(0., x-.999) for x in ratios.values()]
        expected = (merit+7*max(excess)+2*sum(excess)+4*max(n/n0-.999, 0.)+max(w/wg-1., 0.))
        test.assertAlmostEqual(float(r["merit"]), expected, delta=2.e-9)


def rank(d, q, slot):
    _, n0, wg, _, _ = fixed(d)
    u, n, w, s = [float(q[k]) for k in ("max_ratio", "N", "W", "score")]
    if slot == "nom":
        return max(0., u-.998), n, s
    if slot == "local":
        return max(0., u-.999, n/n0-.999), max(0., w/wg-1.), s
    v = max(0., u-1-TOL, n/n0-1-TOL)
    return (v, w, s) if slot == "peak" else (v, max(0., w/wg-1-TOL), s)


def reserve(test, d, rows, front):
    banned = {r["key"] for r in by(records("joint_shortlist"), device=d)+table(d, "history")}
    pool = {}
    slots = {}
    for bank, labels in ((rows[:54], SLOTS[:3]), (rows[54:], SLOTS[3:])):
        pool.clear()
        for r in bank:
            if r["key"] not in banned:
                pool.setdefault(r["key"], r)
        for t in labels:
            item = min(pool.values(), key=lambda q: rank(d, q, t))
            slots[t] = pool.pop(item["key"])
            banned.add(item["key"])
    test.assertEqual([(r["slot"], r["label"]) for r in rows if r["slot"]],
                     [(tag, r["label"]) for r in rows for tag, x in slots.items() if x is r])
    seed = min((r for r in front if r["tag"] in SLOTS[:3]), key=lambda r: rank(d, r, "balanced"))
    test.assertEqual((rows[54]["key"], rows[54]["label"]), (seed["key"], "local_00"))
    return slots, seed


def fronts(test, rows):
    for flag, axes in (("front", ("N", "W", "R")), ("nw", ("N", "W"))):
        # Compare unrounded recorded coordinates. Equality never counts as strict dominance.
        coords = np.array([[float(q[k]) for k in axes] for q in rows])
        active = np.array([bool(int(q["functional"])) for q in rows])
        for i, x in enumerate(coords):
            dominated = np.any(active & (coords <= x).all(axis=1) & (coords < x).any(axis=1))
            test.assertEqual(int(rows[i][flag]), int(active[i] and not dominated))


def movements(test, d, rows, steps, library, prior, plans, seed):
    sid, p, menu = (library[d+"__"+k] for k in ("sid", "params", "menu"))
    lookup = {(int(k), a.tobytes()): i for i, (k, a) in enumerate(zip(sid, p, strict=True))}
    test.assertEqual(len(lookup), len(sid))
    test.assertEqual(menu.shape, (21, 2500))
    test.assertTrue(0 <= menu.min() <= menu.max() < len(sid))
    test.assertEqual(len(steps), 586)
    moves = defaultdict(list)
    for q in steps:
        moves[q["label"]].append(q)
    test.assertEqual([q["start"] for q in rows], [v for v in STARTS for _ in range(18)]+["local"]*13)
    for variant in (*STARTS, "local"):
        path = by(rows, start=variant)
        if variant == "local":
            sx, px = plans[d, seed["label"]]
            stages = (2,)
        else:
            sx, px = prior[d, anchors(d)[variant]]
            stages = (0, 1)
        center = np.array([lookup[int(k), a.tobytes()] for k, a in
                           zip(sx.flat, px.reshape(-1, 9), strict=True)])
        test.assertTrue((menu == center).any(axis=0).all())
        schedule = [(j, rule, rad) for j in stages for rule, rad in PLAN[j]]
        test.assertEqual([(int(r["stage"]), r["rule"], int(r["radius"])) for r in path], schedule)
        result = {}
        for j in stages:
            sub = by(path, stage=str(j))
            previous = {}
            for q in sub:
                i = int(q["record"])
                test.assertIs(path[i], q)
                test.assertEqual(q["label"], f"{variant}_{i:02d}")
                trace = moves.pop(q["label"], [])
                before, cnt = previous.get(q["rule"], ([], 0))
                test.assertGreaterEqual(int(q["rejected"]), cnt)
                test.assertEqual([tuple(r[k] for k in ("atom", "cell", "dest")) for r in trace[:len(before)]],
                                 [tuple(r[k] for k in ("atom", "cell", "dest")) for r in before])
                previous[q["rule"]] = trace, int(q["rejected"])
                code = actions(test, d, q, trace, center, menu, p)
                result[q["label"]] = code
                actual_k, actual_p = plans[d, q["label"]]
                test.assertEqual(digest(actual_k, actual_p), q["key"])
                test.assertEqual(sid[code].reshape(50, 50).tobytes(), actual_k.tobytes())
                test.assertEqual(p[code].reshape(50, 50, 9).tobytes(), actual_p.tobytes())
            best = min(sub, key=lambda r: (-int(r["feasible"]), -int(r["functional"]), float(r["merit"])))
            test.assertEqual([r["label"] for r in sub if int(r["chosen"])], [best["label"]])
            center = result[best["label"]]
    test.assertFalse(moves)


def direct_check(test, d, front, slots, seed, short, past, winners, z):
    logs = table(d, "direct")
    test.assertEqual([r["tag"] for r in front], [*OLD, *SLOTS])
    test.assertEqual(len({r["key"] for r in front}), 11)
    test.assertEqual([r["tag"] for r in front if int(r["anchor"])], [seed["tag"]])
    test.assertEqual(len(logs), 132)
    lookup = {tag: start for start, tag in anchors(d).items()}
    lookup[seed["tag"]] = "local"
    for r in front:
        tag = r["tag"]
        pred = slots.get(tag, r)
        test.assertEqual((r["key"], r["label"]), (pred["key"], pred["label"]))
        test.assertEqual(digest(*short[d, tag]), r["key"])
        if tag in OLD:
            test.assertEqual(digest(*past[d, tag]), r["key"])
            test.assertEqual(r["label"], "old_"+tag)
        for k in ("N", "W", "R", "score", "max_ratio", "feasible"):
            test.assertEqual(float(r["pred_"+k]), float(pred[k]))
        data = by(logs, tag=tag)
        test.assertEqual([(int(q["mesh"]), q["scenario"]) for q in data], list(CASES))
        for q in data:
            test.assertEqual((q["key"], q["label"]), (r["key"], r["label"]))
            test.assertEqual(q["source"], SOURCES[SCENES.index(q["scenario"])//2])
            test.assertTrue(0 < float(q["dP_Pa"]) < np.inf)
            test.assertTrue(0 <= float(q["E"]) < np.inf)
        C = np.array([[float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")] for q in data]).reshape(-1, 2, 2)
        test.assertTrue(np.all(np.linalg.det(C) > 0.))
        measured = metrics(d, C, np.array([float(q["E"]) for q in data]))
        for k in ("J", "L", "gain", "F", "b", "angle_deg"):
            np.testing.assert_allclose(measured[k], [float(q[k]) for q in data], atol=2.e-10, rtol=0.)
        score(test, d, r, measured)
        if tag in OLD:
            old = by(table(d, "history"), tag=tag)
            test.assertEqual(old, [{k: v for k, v in q.items() if k != "label"} for q in data])
        if tag in lookup:
            start = z[d+"__"+lookup[tag]+"_00__z"]
            np.testing.assert_allclose(start[:, 3:].reshape(-1, 2, 2)+goal(d), C, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(decode(d, start)["E"], measured["E"], atol=2.e-10, rtol=0.)
    fronts(test, front)
    valid = [q for q in front if int(q["feasible"])]
    test.assertTrue(valid)
    winner = min(valid, key=lambda q: (-int(q["protected"]), *(float(q[k]) for k in ("score", "N", "W", "R"))))
    test.assertEqual([q["key"] for q in front if int(q["chosen"])], [winner["key"]])
    test.assertEqual(int(winner["front"]), 1)
    test.assertEqual(digest(*winners[d, "robust"]), winner["key"])
    return winner


def budget(test, d, rows, slots, winner):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, SYSTEMS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product((*STARTS, "local"), MESHES, SYSTEMS))
    test.assertEqual(len(expected), 426)
    rhs = 0
    for q in table(d, "factors"):
        expected.remove((q["start"], int(q["record"]), q["rule"], int(q["mesh"]), q["state"]))
        test.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
        if q["rule"] == "center":
            rhs += 28  # Two scenarios, two loadings, seven functionals.
    test.assertFalse(expected)
    test.assertEqual(rhs, 1176)
    expected = {("trials", tag, slots[tag]["key"], m, s) for tag, m, s in product(SLOTS, MESHES, SOURCES)}
    expected.update(("checks", "robust", winner["key"], m, s)
                    for m, s in product(MESHES, ("minus5", "mix_minus_1560_0")))
    test.assertEqual(len(expected), 28)
    calls = table(d, "mac")
    test.assertEqual(len({q["field_sha256"] for q in calls}), 28)
    test.assertEqual(len({q["identity"] for q in calls}), 1)
    for q in calls:
        expected.remove((q["role"], q["tag"], q["key"], int(q["mesh"]), q["state"]))
        h, g = {"mix_minus_1560_80": (1560, 80), "mix_minus_1560_0": (1560, 0)}.get(q["state"], (1600, 0))
        test.assertEqual((int(q["height_um"]), int(q["gap_um"])), (h, g))
        test.assertAlmostEqual(float(q["drag"]), 12*(800/(h+g))**2, places=12)
        test.assertTrue(0 < int(q["ndof"]) <= int(q["nnz"]))
        test.assertTrue(0 <= int(q["sealed"]) < (50*int(q["mesh"]))**2)
        for name in ("residual_x", "residual_y"):
            test.assertTrue(0 <= float(q[name]) < 1.e-7)
        for name in ("seconds", "peak_mib"):
            test.assertTrue(0 < float(q[name]) < np.inf)
        for name in ("identity", "field_sha256"):
            test.assertRegex(q[name], r"^[0-9a-f]{64}$")
    test.assertFalse(expected)


class BalanceTrace(unittest.TestCase):
    def test_history(self):
        self.assertEqual(len(records("balance_history")), 504)
        old = {(q["device"], q["tag"], q["mesh"], q["scenario"]): q for q in records("guard_direct")}
        for d in DEVICES:
            self.assertEqual(len(set(anchors(d).values())), 3)
            fixed(d)
            for tag in OLD:
                a = by(table(d, "history"), tag=tag)
                self.assertEqual([(int(r["mesh"]), r["scenario"]) for r in a], list(CASES))
                for i, q in enumerate(a):
                    self.assertEqual(q["source"], SOURCES[(i % 6)//2])
                    if i % 6 == 5:
                        self.assertEqual(q["key"], a[i-1]["key"])
                        continue
                    previous = old.pop((d, tag, q["mesh"], q["scenario"]))
                    self.assertEqual(q["key"], previous["key"])
                    for k in ("E", "J", "L", "F", "b", "Cxx", "Cxy", "Cyx", "Cyy", "dP_Pa", "gain", "angle_deg"):
                        self.assertAlmostEqual(float(q[k]), float(previous[k]), delta=1.e-10)
        self.assertFalse(old)

    def test_search(self):
        for name, count in (("search", 402), ("factors", 2556), ("steps", 3516)):
            self.assertEqual(len(records("balance_"+name)), count)
        with np.load(DATA/"balance_observations.npz") as z:
            self.assertEqual(len(z.files), 1212)
            for d in DEVICES:
                with self.subTest(device=d):
                    rows = table(d, "search")
                    self.assertEqual(len(rows), 67)
                    np.testing.assert_allclose(z[d+"__goal"], goal(d), atol=1.e-14, rtol=0.)
                    for r in rows:
                        data = {k: z[d+"__"+r["label"]+"__"+k] for k in ("z", "legacy", "tangent")}
                        for k, src in data.items():
                            score(self, d, r, decode(d, src, k == "tangent"), "" if k == "z" else k+"_")
                        idx = [0, 1, 6, 7]
                        np.testing.assert_allclose(data["legacy"][idx], data["z"][idx], atol=1.e-12, rtol=0.)
                        if r["rule"] == "center":
                            np.testing.assert_array_equal(data["tangent"], data["z"])
                    fronts(self, rows)

    def test_layouts_and_decisions(self):
        plans = layouts("balance_candidates")
        past = layouts("guard_shortlist")
        short = layouts("balance_shortlist")
        winners = layouts("balance_winners")
        self.assertEqual((len(plans), len(short), len(winners)), (402, 66, 6))
        for name, count in (("front", 66), ("direct", 792), ("limits", 82), ("mac", 168)):
            self.assertEqual(len(records("balance_"+name)), count)
        with np.load(DATA/"balance_observations.npz") as z, np.load(DATA/"guard_domain.npz") as lib:
            for d in DEVICES:
                with self.subTest(device=d):
                    h, n, w, ideal, _ = fixed(d)
                    limits = dict(h, N=n, Wguard=w, Wideal=ideal)
                    self.assertEqual([q["bound"] for q in table(d, "limits")], list(limits))
                    np.testing.assert_allclose([float(q["value"]) for q in table(d, "limits")],
                                               list(limits.values()), rtol=0., atol=1.e-10)
                    rows, front = table(d, "search"), table(d, "front")
                    slots, seed = reserve(self, d, rows, front)
                    movements(self, d, rows, table(d, "steps"), lib, past, plans, seed)
                    win = direct_check(self, d, front, slots, seed, short, past, winners, z)
                    budget(self, d, rows, slots, win)

    def test_manufacturing_coverage(self):
        specs = {r["geometry"]: (r["bias_um"], r["radius_um"], r["shrink"])
                 for r in records("guard_winner_qa")}
        self.assertEqual(len(specs), 30)
        readings = {}
        for layouts_table, qa_table, count in (("candidates", "candidates_qa", 12060),
                                               ("winners", "winner_qa", 180)):
            keys = {k: digest(*pair) for k, pair in layouts("balance_"+layouts_table).items()}
            expected = set(product(keys, specs))
            self.assertEqual(len(expected), count)
            for q in records("balance_"+qa_table):
                case = (q["device"], q["variant"])
                state = q["geometry"]
                expected.remove((case, state))
                self.assertEqual(q["layout_sha256"], keys[case])
                self.assertEqual((q["bias_um"], q["radius_um"], q["shrink"]), specs[state])
                self.assertEqual((int(q["qa_ok"]), int(q["strict_ok"])), (1, 1))
                x = [float(q[k]) for k in ("h_min_um", "g_min_um", "wall_min_um")]
                self.assertTrue(np.isfinite(x).all() and min(x[:2]) >= 80.-1.e-8)
                prior = readings.setdefault((case[0], keys[case], state), x)
                self.assertLess(max(abs(a-b) for a, b in zip(x, prior, strict=True)), 1.e-8)
            self.assertFalse(expected)

    def test_tradeoffs(self):
        from .balance_select import select
        # All are functionally feasible except the last. The nominal gate and guard preference differ.
        rows = [dict(N=n, W=w, R=r, score=s, functional=h, feasible=f, protected=p)
                for n, w, r, s, h, f, p in ((2, 1, 1, 4, 1, 1, 1), (1, 2, 1, 3, 1, 1, 0),
                                             (3, .4, .5, 2, 1, 0, 0), (.1, .1, .1, 1, 0, 0, 0))]
        self.assertIs(select(rows), rows[0])
        self.assertEqual([q["front"] for q in rows], [1, 1, 1, 0])
        self.assertIs(select(rows[1:]), rows[1])
        self.assertIsNone(select(rows[2:]))
        from .balance_model import reduce_cases
        # A high sixth state must modify W and F6 while leaving the historical peak intact.
        r = np.array([.2, 1., 2., 3., 4., 10., .1, .2, .3, .4, .5, .6])
        n, w, regret, h, _, _ = reduce_cases("circ_cloak", r, r, None)
        self.assertEqual((n, w), (.2, 10.))
        np.testing.assert_array_equal(h[[4, 5, -2, -1]], [4., .5, 10., .6])
        ref = fixed("circ_cloak")[-1]
        self.assertEqual(regret, max(r[i]/ref[i] for i in range(12) if i % 6))


if __name__ == "__main__":
    unittest.main()
