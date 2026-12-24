"""Independent geometry, objectives and accounting for the three generated search arms."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import unittest

import numpy as np

from .test_balance_search import CASES, SCENES, anchors, constraints, decode
from .test_guard_search import (DATA, DEVICES, MESHES, SYSTEMS, SOURCES, actions, by,
                                digest, goal, layouts, metrics, records)


ARMS = ("full", "free", "five")
PRIOR = ("fab", "joint", "secondary", "robustness", "nominal", "margin", "update",
         "balanced", "nom", "peak", "local")
STARTS = ("local", "guard", "joint", "feedback")
SLOTS = ("trial", "refine")
AXES = ("N", "W", "R", "S", "X")
EPS = 1.e-10
FIRST = (("center", 0), ("risk", 2), ("risk", 6), ("risk", 16), ("risk", 36),
         ("repair", 3), ("repair", 10), ("repair", 26), ("margin", 4), ("margin", 12))
FEEDBACK = (("center", 0), ("risk", 1), ("risk", 3), ("risk", 7), ("risk", 14),
            ("repair", 2), ("repair", 6), ("repair", 12), ("margin", 3), ("margin", 8))


@lru_cache(None)
def index(name):
    groups = defaultdict(list)
    for q in records("floor_"+name):
        groups[q["device"], q["arm"]].append(q)
    if set(groups) != set(product(DEVICES, ARMS)):
        raise ValueError(f"Unexpected cohort in {name}")
    return dict(groups)


def source(d, start):
    return anchors(d)["guard"] if start == "guard" else start


@lru_cache(None)
def prior(d, tag):
    rows = by(records("balance_direct"), device=d, tag=tag)
    if [(int(q["mesh"]), q["scenario"]) for q in rows] != list(CASES):
        raise ValueError("Missing reference observations")
    return rows


@lru_cache(None)
def constants(d):
    def raw(tag):
        return {k: np.array([float(r[k]) for r in prior(d, tag)]) for k in ("L", "F", "b")}
    c = constraints(d, raw("fab"))
    baseline = raw("local")
    guard = raw(source(d, "guard"))["L"]
    n = min(max(guard[::6]), max(raw("joint")["L"][::6]))
    floor = baseline["F"][1::6]
    if not min(*c.values(), *floor, *baseline["L"], n) > 1.e-12:
        raise ValueError("Invalid normalizing reference")
    return c, baseline["L"], guard, n, floor


def reference(d, arm, obs, rule="risk"):
    """Scalar implementation from reconstructed SVD and Gram observables."""
    c, old, guard, n, floor = constants(d)
    h = constraints(d, obs)
    u = {k: v/c[k] for k, v in h.items() if arm != "five" or not k.startswith("F6_")}
    loss = obs["L"]
    active = [i for i in range(12) if i % 6 != 5 or arm != "five"]
    w = min(max(old[active]), max(guard[active]))
    N = max(loss[::6])
    W = max(loss[active])
    R = max(loss[i]/old[i] for i in active if i % 6)
    S = max(obs["F"][1::6]/floor) if arm != "free" else 1.
    X = max(loss[5::6]/old[5::6]) if arm != "five" else 1.
    rho = max(u.values())
    gate = max(rho, N/n, S if arm != "free" else 0.)
    a, b = N/max(old[::6]), W/w
    # Accumulate the active objectives explicitly. Omitted coordinates are not charges of one.
    terms = [(a, 1., .18), (b, 1., .40), (R, .35, .16)]
    if arm != "free":
        terms.append((S, .7, .36))
    if arm != "five":
        terms.append((X, .5, .16))
    value = max(1+v*(x-1) for x, v, _ in terms)+sum(c*x for x, _, c in terms)
    pad = .006 if rule == "margin" else .0008
    extra = [max(0., x-1+pad) for x in u.values()]
    merit = value+8*max(extra)+2*sum(extra)+5*max(0., N/n-1+pad)+1.5*max(0., b-1)
    if arm != "free":
        merit += 4*max(0., S-1+pad)
    if rule == "repair":
        merit += .25*b
        if arm != "free":
            merit += (1.65 if d.endswith("conc") else .30)*S
        if arm != "five":
            merit += (.80 if d.endswith("cloak") else .25)*X
    if rule == "margin":
        merit += .65*a
    limits = dict(functional=int(rho <= 1+EPS), feasible=int(gate <= 1+EPS),
                  protected=int(max(gate, a, W/max(old[active])) <= 1+EPS))
    return dict(N=N, W=W, R=R, S=S, X=X, rho=rho, gate=gate, score=value, merit=merit), limits, u


def check_row(test, d, arm, q, obs, prefix=""):
    numbers, flags, u = reference(d, arm, obs)
    np.testing.assert_allclose([float(q[prefix+k]) for k in numbers], list(numbers.values()),
                               atol=2.e-10, rtol=1.e-11)
    test.assertEqual({k: int(q[prefix+k]) for k in flags}, flags)
    test.assertAlmostEqual(u[q[prefix+"binding"]], max(u.values()), delta=1.e-10)


def rank(q):
    return (max(0., float(q["gate"])-1-EPS), -int(q["protected"]),
            float(q["merit"]), float(q["score"]))


def shortlist(test, d, rows):
    banned = {prior(d, tag)[0]["key"] for tag in PRIOR}
    test.assertEqual(len(banned), 11)
    selected = {}
    for tag, pool in zip(SLOTS, (rows[:30], rows[30:]), strict=True):
        unique = {}
        for q in pool:
            if q["key"] not in banned:
                unique.setdefault(q["key"], q)
        picked = min(unique.values(), key=rank)
        test.assertEqual([(q["slot"], q["label"]) for q in pool if q["slot"]], [(tag, picked["label"])])
        selected[tag] = picked
        banned.add(picked["key"])
    test.assertEqual(rows[30]["key"], selected["trial"]["key"])
    return selected


def direct_metrics(test, d, rows):
    test.assertEqual([(int(q["mesh"]), q["scenario"]) for q in rows], list(CASES))
    for r in rows:
        test.assertEqual(r["source"], SOURCES[SCENES.index(r["scenario"])//2])
        test.assertTrue(0 <= float(r["E"]) < np.inf and 0 < float(r["dP_Pa"]) < np.inf)
    C = np.array([[float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")] for q in rows]).reshape(-1, 2, 2)
    test.assertTrue(np.all(np.linalg.det(C) > 0.))
    data = metrics(d, C, np.array([float(q["E"]) for q in rows]))
    for k in ("L", "J", "b", "gain", "angle_deg", "F"):
        np.testing.assert_allclose([float(q[k]) for q in rows], data[k], atol=2.e-10, rtol=0.)
    return C, data


def geometry(test, d, arm, bank, lib, plans, previous, slots):
    sid, p, menu = (lib[d+"__"+k] for k in ("sid", "params", "menu"))
    lookup = {(int(k), a.tobytes()): i for i, (k, a) in enumerate(zip(sid, p, strict=True))}
    test.assertEqual(len(lookup), len(sid))
    test.assertEqual(menu.shape, (21, 2500))
    steps = index("steps")[d, arm]
    test.assertEqual(len(steps), 3*115+56)
    traces = defaultdict(list)
    for q in steps:
        traces[q["label"]].append(q)
    for start in STARTS:
        run = by(bank, start=start)
        if start == "feedback":
            sx, px = plans[d, arm+"_"+slots["trial"]["label"]]
            schedule = FEEDBACK
        else:
            sx, px = previous[d, source(d, start)]
            schedule = FIRST
        center = np.array([lookup[int(k), a.tobytes()] for k, a in
                           zip(sx.flat, px.reshape(-1, 9), strict=True)])
        test.assertTrue((menu == center).any(axis=0).all())
        test.assertEqual([(q["rule"], int(q["radius"])) for q in run], list(schedule))
        seen = {}
        for i, q in enumerate(run):
            label = q["label"]
            test.assertEqual((label, int(q["record"])), (f"{start}_{i:02d}", i))
            path = traces.pop(label, [])
            before, rejected = seen.get(q["rule"], ([], 0))
            sequence = [(r["atom"], r["cell"], r["dest"]) for r in path]
            test.assertEqual(sequence[:len(before)], before)
            test.assertGreaterEqual(int(q["rejected"]), rejected)
            seen[q["rule"]] = sequence, int(q["rejected"])
            atoms = len({item[0] for item in sequence})
            if "atoms" in q:
                test.assertEqual(int(q["atoms"]), atoms)
            ids = actions(test, d, dict(q, atoms=atoms), path, center, menu, p)
            k, par = plans[d, arm+"_"+label]
            test.assertEqual(sid[ids].reshape(50, 50).tobytes(), k.tobytes())
            test.assertEqual(p[ids].reshape(50, 50, 9).tobytes(), par.tobytes())
            test.assertEqual(digest(k, par), q["key"])
    test.assertFalse(traces)


def decision(test, d, arm, slots, past, winners, z):
    rows, logs = (index(name)[d, arm] for name in ("front", "direct"))
    test.assertEqual(len(logs), 13*12)
    test.assertEqual([q["tag"] for q in rows], [*PRIOR, *SLOTS])
    test.assertEqual(len({q["key"] for q in rows}), 13)
    centers = {source(d, t): t for t in STARTS[:3]}
    centers["trial"] = "feedback"
    for q in rows:
        tag = q["tag"]
        data = by(logs, tag=tag)
        test.assertTrue(all(r["key"] == q["key"] and r["label"] == q["label"] for r in data))
        if tag in PRIOR:
            test.assertEqual(q["key"], digest(*past[d, tag]))
            for a, b in zip(data, prior(d, tag), strict=True):
                for k in ("mesh", "scenario", "key", "source"):
                    test.assertEqual(a[k], b[k])
                for k in ("L", "J", "E", "F", "b", "gain", "angle_deg", "Cxx", "Cxy", "Cyx", "Cyy", "dP_Pa"):
                    test.assertEqual(float(a[k]), float(b[k]))
        else:
            test.assertEqual(q["key"], slots[tag]["key"])
            test.assertEqual(q["label"], slots[tag]["label"])
        C, obs = direct_metrics(test, d, data)
        # All generated arms face the identical six-state, short-pillar-constrained acceptance.
        check_row(test, d, "full", q, obs)
        check_row(test, d, arm, q, obs, "native_")
        if tag in centers:
            start = z[f"{d}__{arm}_{centers[tag]}_00__z"]
            np.testing.assert_allclose(start[:, 3:].reshape(-1, 2, 2)+goal(d), C, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(decode(d, start)["E"], obs["E"], atol=2.e-10, rtol=0.)
    active = np.array([bool(int(r["functional"])) for r in rows])
    for flag, axes in (("front", AXES), ("nw", AXES[:2])):
        coords = np.array([[float(q[k]) for k in axes] for q in rows])
        for i, x in enumerate(coords):
            dominated = np.any(active & (coords <= x).all(axis=1) & (coords < x).any(axis=1))
            test.assertEqual(int(rows[i][flag]), int(active[i] and not dominated))
    def key(q):
        return (-int(q["protected"]), *(float(q[k]) for k in ("score", *AXES)))
    possible = [q for q in rows if int(q["feasible"])]
    winner = min(possible, key=key)
    test.assertEqual([r["key"] for r in rows if int(r["chosen"])], [winner["key"]])
    test.assertEqual(winner["key"], digest(*winners[d, arm]))
    test.assertEqual((int(winner["protected"]), int(winner["front"])), (1, 1))
    base, = by(rows, tag="local")
    test.assertEqual(int(base["protected"]), 1)
    for k in ("N", "W", "score"):
        test.assertLessEqual(float(winner[k]), float(base[k])*(1+EPS))
    return winner


def budget(test, d, arm, rows, slots, winner):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, SYSTEMS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product(STARTS, MESHES, SYSTEMS))
    test.assertEqual(len(expected), 264)
    rhs = 0
    for q in index("factors")[d, arm]:
        expected.remove((q["start"], int(q["record"]), q["rule"], int(q["mesh"]), q["state"]))
        test.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
        if q["rule"] == "center":
            rhs += 28  # Two states per channel, two loadings, seven observables.
    test.assertFalse(expected)
    test.assertEqual(rhs, 672)
    expected = {("trials", tag, slots[tag]["key"], m, s) for tag, m, s in product(SLOTS, MESHES, SOURCES)}
    expected.update(("checks", "robust", winner["key"], m, s)
                    for m, s in product(MESHES, ("minus5", "mix_minus_1560_0")))
    test.assertEqual(len(expected), 16)
    calls = index("mac")[d, arm]
    test.assertEqual(len({q["field_sha256"] for q in calls}), 16)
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


class FloorTrace(unittest.TestCase):
    def test_frozen_reference(self):
        for d in DEVICES:
            c, _, _, n, _ = constants(d)
            original = by(records("balance_limits"), device=d)
            for k, v in dict(c, N=n).items():
                item, = by(original, bound=k)
                self.assertAlmostEqual(float(item["value"]), v, delta=1.e-12)
            self.assertEqual([q["tag"] for q in by(records("balance_front"), device=d) if int(q["chosen"])],
                             ["local"])
            for tag in (source(d, s) for s in STARTS[:3]):
                _, data = direct_metrics(self, d, prior(d, tag))
                if tag == "local":
                    for arm in ARMS:
                        numbers, flags, _ = reference(d, arm, data)
                        self.assertEqual(flags, dict(functional=1, feasible=1, protected=1))
                        for k in ("R", "S", "X"):
                            self.assertAlmostEqual(numbers[k], 1., delta=1.e-10)

    def test_scores_and_proposals(self):
        with np.load(DATA/"floor_observations.npz", allow_pickle=False) as z:
            self.assertEqual(len(z.files), 2166)
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    self.assertEqual([q["start"] for q in rows], [s for s in STARTS for _ in range(10)])
                    np.testing.assert_allclose(z[d+"__goal"], goal(d), rtol=0., atol=1.e-14)
                    for q in rows:
                        prefix = f"{d}__{arm}_{q['label']}__"
                        a, old, tangent = (z[prefix+k] for k in ("z", "legacy", "tangent"))
                        data = decode(d, a)
                        check_row(self, d, arm, q, data)
                        check_row(self, d, "full", q, data, "common_")
                        check_row(self, d, arm, q, decode(d, old), "legacy_")
                        check_row(self, d, arm, q, decode(d, tangent, True), "tangent_")
                        idx = [0, 1, 6, 7]
                        np.testing.assert_allclose(old[idx], a[idx], rtol=0., atol=1.e-12)
                        if q["rule"] == "center":
                            np.testing.assert_array_equal(tangent, a)
                            if q["start"] != "feedback":
                                np.testing.assert_allclose(a, z[f"{d}__full_{q['label']}__z"],
                                                           atol=2.e-10, rtol=0.)
                    shortlist(self, d, rows)

    def test_trajectory(self):
        plans, previous = layouts("floor_candidates"), layouts("balance_shortlist")
        self.assertEqual(len(plans), 720)
        with np.load(DATA/"guard_domain.npz", allow_pickle=False) as lib:
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    geometry(self, d, arm, rows, lib, plans, previous, shortlist(self, d, rows))

    def test_controlled_decisions_and_budgets(self):
        winners, past = layouts("floor_winners"), layouts("balance_shortlist")
        nominees = layouts("floor_shortlist")
        self.assertEqual(len(winners), 18)
        self.assertEqual(len(nominees), 36)
        self.assertEqual(len(records("floor_limits")), 160)
        with np.load(DATA/"floor_observations.npz", allow_pickle=False) as z:
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    caps, ref, guard, n, short = constants(d)
                    limits = dict(caps, N=n, Wtarget=min(max(guard), max(ref)), S30=short[0], S40=short[1])
                    limits.update({f"ref{i}": x for i, x in enumerate(ref)})
                    bounds = by(records("floor_limits"), device=d)
                    self.assertEqual(list(limits), [q["bound"] for q in bounds])
                    np.testing.assert_allclose([float(q["value"]) for q in bounds], list(limits.values()),
                                               rtol=0., atol=1.e-12)
                    rows = index("search")[d, arm]
                    slots = shortlist(self, d, rows)
                    for tag, row in slots.items():
                        self.assertEqual(digest(*nominees[d, arm+"_"+tag]), row["key"])
                    win = decision(self, d, arm, slots, past, winners, z)
                    budget(self, d, arm, rows, slots, win)

    def test_geometric_coverage(self):
        spec = {r["geometry"]: (r["bias_um"], r["radius_um"], r["shrink"])
                for r in records("balance_winner_qa")}
        self.assertEqual(len(spec), 30)
        readings = {}
        for layout, report, count in (("candidates", "candidates_qa", 21600), ("winners", "winner_qa", 540)):
            keys = {case: digest(*pair) for case, pair in layouts("floor_"+layout).items()}
            expected = set(product(keys, spec))
            self.assertEqual(len(expected), count)
            for q in records("floor_"+report):
                case, state = (q["device"], q["variant"]), q["geometry"]
                expected.remove((case, state))
                self.assertEqual(q["layout_sha256"], keys[case])
                self.assertEqual((q["bias_um"], q["radius_um"], q["shrink"]), spec[state])
                self.assertEqual((int(q["qa_ok"]), int(q["strict_ok"])), (1, 1))
                x = [float(q[k]) for k in ("h_min_um", "g_min_um", "wall_min_um")]
                self.assertTrue(np.isfinite(x).all() and min(x[:2]) >= 80.-1.e-8)
                previous = readings.setdefault((case[0], keys[case], state), x)
                self.assertLess(max(abs(a-b) for a, b in zip(x, previous, strict=True)), 1.e-8)
            self.assertFalse(expected)

    def test_ablations_and_penalties(self):
        # Keep the withheld responses in memory and prove the scorer ignores only declared terms.
        from .floor_model import reduce, score, report
        for d, arm in product(DEVICES, ARMS):
            with self.subTest(device=d, arm=arm):
                data = {k: np.array([float(q[k]) for q in prior(d, "local")]) for k in ("L", "F", "b")}
                shifted = {k: x.copy() for k, x in data.items()}
                shifted["L"][5::6] *= 3
                shifted["F"][5::6] += 2
                short = {k: x.copy() for k, x in data.items()}
                short["F"][1::6] *= 1.25
                test_cases = (data, shifted, short)
                batch = [np.column_stack([a[k] for a in test_cases]) for k in ("L", "F", "b")]
                if not d.endswith("rot"):
                    batch[-1] = None
                obs = reduce(d, arm, *batch)
                for rule in ("risk", "repair", "margin"):
                    scores = score(d, arm, obs, rule)
                    expected = [reference(d, arm, x, rule)[0]["merit"] for x in test_cases]
                    np.testing.assert_allclose(scores, expected, atol=1.e-10, rtol=1.e-12)
                    self.assertEqual(bool(scores[0] == scores[1]), arm == "five")
                for i, x in enumerate(test_cases):
                    result = report(d, arm, tuple(y[..., i] for y in obs))
                    check_row(self, d, arm, result, x)
                self.assertAlmostEqual(float(obs[3][2]), 1. if arm == "free" else 1.25)
                self.assertAlmostEqual(float(obs[4][1]), 1. if arm == "five" else 3.)


if __name__ == "__main__":
    unittest.main()
