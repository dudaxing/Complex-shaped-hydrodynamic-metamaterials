"""Offline reconstruction of the Coop search, up to the common 12-observation decision."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import unittest

import numpy as np

from .test_guard_search import (DATA, DEVICES, MESHES, SYSTEMS, SOURCES, by,
                                digest, goal, layouts, records)
from .test_balance_search import CASES, constraints, decode
from .test_floor_search import constants as floor_limits, prior, direct_metrics


ARMS = ("coop", "fixed", "peak")
OLD = ("full", "free", "five")
STARTS = (*OLD, "feedback")
SLOTS = ("trial", "refine")
AXES = ("N", "W", "S", "X", "P", "A", "Q")
EPS = 1.e-10
FIRST = (("center", 0), ("risk", 2), ("risk", 5), ("risk", 12), ("risk", 24),
         ("couple", 2), ("couple", 6), ("couple", 14), ("margin", 3), ("margin", 9))
LOCAL = (("center", 0), ("risk", 1), ("risk", 3), ("risk", 6), ("risk", 12),
         ("couple", 2), ("couple", 4), ("couple", 8), ("margin", 2), ("margin", 5))
SEEDS = (682, 716, 783, 835, 863, 1636, 1664, 1783, 1817)


@lru_cache(None)
def index(name):
    groups = defaultdict(list)
    for row in records("coop_"+name):
        groups[row["device"], row["arm"]].append(row)
    if set(groups) != set(product(DEVICES, ARMS)):
        raise ValueError(f"Unexpected cohort in {name}")
    return dict(groups)


@lru_cache(None)
def origin(d, tag):
    picked, = [q for q in by(records("floor_front"), device=d, arm=tag) if int(q["chosen"])]
    rows = by(records("floor_direct"), device=d, arm=tag, tag=picked["tag"])
    if ([(int(q["mesh"]), q["scenario"]) for q in rows] != list(CASES)
            or any(q["key"] != picked["key"] for q in rows)):
        raise ValueError("Wrong historical observations")
    return rows


@lru_cache(None)
def constants(d):
    c, previous, guard, n, floor = floor_limits(d)
    loss, func = (np.array([float(q[k]) for q in origin(d, "full")]) for k in ("L", "F"))
    aim = np.array([float(q["gain"]) for q in prior(d, "joint")[1::6]])
    if min(*loss, *func, *aim) <= 1.e-12:
        raise ValueError("Nonpositive risk reference")
    return c, loss, func, n, floor, aim, min(max(previous), max(guard))


def reference(d, arm, obs):
    """Recover the per-mesh maxima before taking any ratios of maxima."""
    c, l0, f0, n, short, *_ = constants(d)
    L, F = obs["L"], obs["F"]
    N, W = max(L[::6]), max(L)
    S, X = max(F[1::6]/f0[1::6]), max(L[5::6]/l0[5::6])
    P, A, Z = max(L/l0), sum(L/l0)/12, max(F/f0)
    Q = max(max(F[i:i+6])/max(f0[i:i+6]) for i in (0, 6))
    rho = max(x/c[k] for k, x in constraints(d, obs).items())
    hard = max(rho, N/n, S, Q, max(F[1::6]/short))
    gate = hard if arm == "peak" else max(hard, P)
    terms = (N/max(l0[::6]), W/max(l0), S, X, Q)
    score = sum(x*y for x, y in zip(terms, (.24, .40, .38, .15, .23), strict=True))
    score += max(terms) if arm == "peak" else max(*terms, P)+.20*P+.24*A
    return dict(N=N, W=W, S=S, X=X, P=P, A=A, Q=Q, Z=Z, rho=rho, hard=hard, gate=gate,
                score=score, feasible=int(gate <= 1+EPS), strict=int(max(hard, P, Z) <= 1+EPS))


def merit(d, arm, obs, rule):
    """Scalar path score, with a complex norm for the gain-shift counterfactual."""
    q = reference(d, arm, obs)
    _, l0, _, n, _, joint, w = constants(d)
    S, X = q["S"], q["X"]
    pad = .002 if rule == "margin" else .00015
    value = q["score"]+9*max(q["hard"]-1+pad, 0.)
    if arm != "peak":
        value += 8*max(q["P"]-1+pad, 0.)
    if rule == "margin":
        return value+.5*q["N"]/max(l0[::6])
    L, b, E = (obs[k] for k in ("L", "b", "E"))
    if arm == "fixed":
        return value+(.75*S+.55*X if rule == "couple" else 0.)
    if d.endswith("conc"):
        target = goal(d)[0, 0]
        aim = joint if d == "comp_conc" else (target, target)
        price, costs = [], []
        for m, i in enumerate((4, 10)):
            shift = max(aim[m]-obs["gain"][i-3], 0.)
            u = np.hypot(obs["gain"][i]+shift, b[i])*np.exp(1j*np.deg2rad(obs["angle_deg"][i]))
            price.append(np.hypot(E[i], abs(u-target)+b[i])/l0[i])
            costs.append((E[i]+b[i])/l0[i])
        guide = 1.8*S+1.25*max(price)+.2*sum(costs)
    elif d == "circ_cloak":
        guide = 1.65*max(L[6]/n, L[5]/w)+.5*X+.35*q["Z"]
    elif d == "comp_cloak":
        guide = 1.5*q["Z"]+.75*X
    else:
        guide = .8*S+.6*max(b/l0)+.55*max(E/l0)
    return value+(.30 if rule == "risk" else 1.)*guide


def check_row(test, d, arm, q, obs, prefix=""):
    values = reference(d, arm, obs)
    for k in ("strict", "feasible"):
        test.assertEqual(int(q[prefix+k]), values.pop(k))
    np.testing.assert_allclose([float(q[prefix+k]) for k in values], list(values.values()),
                               atol=2.e-10, rtol=1.e-11)


def shortlist(test, d, arm, rows):
    banned = {q["key"] for q in by(records("floor_direct"), device=d)}
    test.assertEqual(banned, {q["key"] for q in by(records("floor_front"), device=d)})
    selected = {}
    for tag, bank in zip(SLOTS, (rows[:30], rows[30:]), strict=True):
        restrict = tag == "trial" and d == "circ_cloak" and arm != "fixed"
        unique = {}
        for q in bank:
            if q["key"] not in banned and (not restrict or q["rule"] == "couple"):
                unique.setdefault(q["key"], q)
        chosen = min(unique.values(), key=lambda q: (max(0., float(q["gate"])-1-EPS), float(q["score"])))
        test.assertEqual([(q["slot"], q["label"]) for q in bank if q["slot"]], [(tag, chosen["label"])])
        selected[tag] = chosen
        banned.add(chosen["key"])
    test.assertEqual(rows[30]["key"], selected["trial"]["key"])
    return selected


def dist(a, b):
    return max(abs(a//50-b//50), abs(a%50-b%50))


def rebuild(test, d, arm, q, trace, center, menu, params):
    """Allow independent destinations only for an ordered seed / direct-neighbor pair."""
    test.assertEqual(len(trace), int(q["radius"]))
    active = d == "circ_cloak" and arm != "fixed"
    zone = active and q["rule"] == "couple"
    ids = center.copy()
    groups = defaultdict(list)
    for r in trace:
        i, c, t = (int(r[k]) for k in ("atom", "cell", "dest"))
        test.assertTrue(0 <= c < 2500 and 0 <= t < len(params))
        test.assertEqual(ids[c], center[c])
        test.assertIn(t, menu[:, c])
        test.assertNotEqual(t, center[c])
        if zone:
            test.assertLessEqual(min(dist(c, s) for s in SEEDS), 2)
        if d == "circ_rot" and q["rule"] == "margin":
            if 7 <= np.hypot(c//50-24.5, c%50-24.5) < 7+8/3:
                test.assertGreaterEqual(params[t, 0], params[center[c], 0])
        ids[c] = t
        groups[i].append(c)
    test.assertEqual([int(r["atom"]) for r in trace],
                     [i for i in range(len(groups)) for _ in groups[i]])
    for i, cells in groups.items():
        pair = (active and len(cells) == 2 and cells[0] in SEEDS and cells[1] not in SEEDS
                and dist(*cells) == 1)
        if zone and i == 0:
            test.assertTrue(pair)
        if pair or len(cells) == 1:
            continue
        x, y = divmod(cells[0], 50)
        corner = (x//2)*100+2*(y//2)
        block = [corner+j for j in (0, 1, 50, 51)]
        orbit = [cells[0], 50*(49-y)+x, 50*(49-x)+49-y, 50*y+49-x]
        # A standard group must match one complete menu row on its orbit or block.
        changed = center.copy()
        changed[cells] = ids[cells]
        test.assertTrue(any(set(cells) <= set(g) and (menu[:, g] == changed[g]).all(axis=1).any()
                            for g in (block, orbit)))
    return ids


def geometry(test, d, arm, rows, lib, plans, previous, slots):
    sid, params, menu = (lib[d+"__"+k] for k in ("sid", "params", "menu"))
    lookup = {(int(k), a.tobytes()): i for i, (k, a) in enumerate(zip(sid, params, strict=True))}
    test.assertEqual(len(lookup), len(sid))
    test.assertEqual(menu.shape, (21, 2500))
    steps = index("steps")[d, arm]
    test.assertEqual(len(steps), 3*77+43)
    traces = defaultdict(list)
    for r in steps:
        traces[r["label"]].append(r)
    for start in STARTS:
        if start == "feedback":
            sx, px = plans[d, arm+"_"+slots["trial"]["label"]]
        else:
            sx, px = previous[d, start]
        center = np.array([lookup[int(k), a.tobytes()] for k, a in
                           zip(sx.flat, px.reshape(-1, 9), strict=True)])
        test.assertTrue((menu == center).any(axis=0).all())
        run = by(rows, start=start)
        schedule = LOCAL if start == "feedback" else FIRST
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
            ids = rebuild(test, d, arm, q, path, center, menu, params)
            k, par = plans[d, arm+"_"+label]
            test.assertEqual((k.shape, par.shape), ((50, 50), (50, 50, 9)))
            test.assertEqual(sid[ids].tobytes(), k.tobytes())
            test.assertEqual(params[ids].tobytes(), par.tobytes())
            test.assertEqual(digest(k, par), q["key"])
    test.assertFalse(traces)


def decision(test, d, arm, slots, past, winners, z):
    rows, logs = (index(name)[d, arm] for name in ("front", "direct"))
    test.assertEqual(len(logs), 5*12)
    test.assertEqual([q["tag"] for q in rows], [*OLD, *SLOTS])
    test.assertEqual(len({q["key"] for q in rows}), 5)
    for q in rows:
        tag = q["tag"]
        data = by(logs, tag=tag)
        test.assertTrue(all(r["key"] == q["key"] and r["label"] == q["label"] for r in data))
        if tag in OLD:
            test.assertEqual(q["key"], digest(*past[d, tag]))
            test.assertEqual(q["label"], "old_"+tag)
            for a, b in zip(data, origin(d, tag), strict=True):
                for k in ("mesh", "scenario", "key", "source"):
                    test.assertEqual(a[k], b[k])
                for k in ("L", "J", "E", "F", "b", "gain", "angle_deg", "Cxx", "Cxy", "Cyx", "Cyy", "dP_Pa"):
                    test.assertEqual(float(a[k]), float(b[k]))
        else:
            test.assertEqual((q["key"], q["label"]), (slots[tag]["key"], slots[tag]["label"]))
        C, obs = direct_metrics(test, d, data)
        check_row(test, d, "coop", q, obs)
        check_row(test, d, arm, q, obs, "native_")
        if tag != "refine":
            start = tag if tag in OLD else "feedback"
            a = z[f"{d}__{arm}_{start}_00__z"]
            np.testing.assert_allclose(a[:, 3:].reshape(-1, 2, 2)+goal(d), C, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(decode(d, a)["E"], obs["E"], atol=2.e-10, rtol=0.)
    active = np.array([bool(int(r["feasible"])) for r in rows])
    for flag, axes in (("front", AXES), ("nw", AXES[:2])):
        coords = np.array([[float(q[k]) for k in axes] for q in rows])
        for i, x in enumerate(coords):
            dominated = np.any(active & (coords <= x).all(axis=1) & (coords < x).any(axis=1))
            test.assertEqual(int(rows[i][flag]), int(active[i] and not dominated))
    valid = [q for q in rows if int(q["feasible"])]
    win = min(valid, key=lambda q: tuple(float(q[k]) for k in ("score", *AXES)))
    test.assertEqual([r["tag"] for r in rows if int(r["chosen"])], [win["tag"]])
    test.assertEqual(win["key"], digest(*winners[d, arm]))
    test.assertEqual((int(win["front"]), int(rows[0]["strict"])), (1, 1))
    for k in (*AXES, "score"):
        test.assertLessEqual(float(win[k]), float(rows[0][k])*(1+EPS))


def budget(test, d, arm, rows, slots):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, SYSTEMS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product(STARTS, MESHES, SYSTEMS))
    test.assertEqual(len(expected), 264)
    rhs = 0
    for q in index("factors")[d, arm]:
        expected.remove((q["start"], int(q["record"]), q["rule"], int(q["mesh"]), q["state"]))
        test.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
        rhs += 28 if q["rule"] == "center" else 0
    test.assertFalse(expected)
    test.assertEqual(rhs, 672)
    expected = {(role, tag, slots[tag]["key"], m, s)
                for role, states in (("trials", SOURCES), ("checks", ("minus5", "mix_minus_1560_0")))
                for tag, m, s in product(SLOTS, MESHES, states)}
    calls = index("mac")[d, arm]
    test.assertEqual(len({q["field_sha256"] for q in calls}), 20)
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


class CoopTrace(unittest.TestCase):
    def test_frozen_reference(self):
        past = layouts("floor_winners")
        self.assertEqual(set(past), set(product(DEVICES, OLD)))
        for d in DEVICES:
            for tag in OLD:
                rows = origin(d, tag)
                self.assertEqual(digest(*past[d, tag]), rows[0]["key"])
                _, obs = direct_metrics(self, d, rows)
                if tag == "full":
                    q = reference(d, "coop", obs)
                    self.assertEqual(q["strict"], 1)
                    for k in ("S", "X", "P", "A", "Q", "Z"):
                        self.assertAlmostEqual(q[k], 1., delta=EPS)
        region = records("coop_cloak_region")
        self.assertEqual(tuple(int(q["cell"]) for q in region if int(q["distance"]) == 0), SEEDS)
        for q in region:
            cell = int(q["cell"])
            self.assertEqual(divmod(cell, 50), (int(q["i"]), int(q["j"])))
            self.assertEqual(min(dist(cell, s) for s in SEEDS), int(q["distance"]))

    def test_generation_objectives(self):
        # Synthetic Gram matrices preserve the observed spectral norm. No PDE runs.
        from . import coop_model
        for d in DEVICES:
            columns = []
            for tag in OLD:
                C, data = direct_metrics(self, d, origin(d, tag))
                columns.append(np.column_stack((data["E"]**2, np.zeros((12, 2)),
                                                (C-goal(d)).reshape(12, 4))))
            # Increase a single nonpeak, nonnominal loss while leaving W unchanged.
            extra = columns[0].copy()
            i = min((2, 3, 8, 9), key=lambda j: float(origin(d, "full")[j]["L"]))
            L = constants(d)[1]
            extra[i, 0] += ((L[i]+max(L))/2)**2-L[i]**2
            columns.append(extra)
            observations = [decode(d, a) for a in columns]
            for arm in ARMS:
                with self.subTest(device=d, arm=arm):
                    for z, obs in zip(columns, observations, strict=True):
                        check_row(self, d, arm, coop_model.grade(d, arm, z, goal(d)), obs)
                    for rule in ("risk", "couple", "margin"):
                        scores = coop_model.merit(d, arm, np.stack(columns, axis=1), goal(d), rule)
                        expected = [merit(d, arm, q, rule) for q in observations]
                        np.testing.assert_allclose(scores, expected, atol=2.e-10, rtol=1.e-11)
                    # Vary L alone at the risk interface to isolate P and A from the F gate.
                    orig = observations[0]
                    batch = [np.column_stack([orig[k], orig[k]]) for k in ("L", "F", "b")]
                    batch[0][i, 1] = (L[i]+max(L))/2
                    terms, hard, *_ = coop_model.risks(d, *batch)
                    self.assertGreater(terms[4][1], 1.+EPS)
                    self.assertEqual(hard[0], hard[1])
                    score = coop_model.objective(d, terms, arm == "peak")
                    self.assertEqual(bool(score[0] == score[1]), arm == "peak")

    def test_scores_and_nominations(self):
        with np.load(DATA/"coop_observations.npz", allow_pickle=False) as z:
            self.assertEqual(len(z.files), 2166)
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    self.assertEqual([q["start"] for q in rows], [s for s in STARTS for _ in range(10)])
                    np.testing.assert_allclose(z[d+"__goal"], goal(d), rtol=0., atol=1.e-14)
                    for q in rows:
                        prefix = f"{d}__{arm}_{q['label']}__"
                        a, old, tangent = (z[prefix+k] for k in ("z", "legacy", "tangent"))
                        obs = decode(d, a)
                        check_row(self, d, arm, q, obs)
                        check_row(self, d, "coop", q, obs, "common_")
                        check_row(self, d, arm, q, decode(d, old), "legacy_")
                        check_row(self, d, arm, q, decode(d, tangent, True), "tangent_")
                        idx = [0, 1, 6, 7]
                        np.testing.assert_allclose(old[idx], a[idx], rtol=0., atol=1.e-12)
                        if q["rule"] == "center":
                            np.testing.assert_array_equal(tangent, a)
                            if q["start"] in OLD:
                                np.testing.assert_allclose(a, z[f"{d}__coop_{q['label']}__z"],
                                                           atol=2.e-10, rtol=0.)
                    shortlist(self, d, arm, rows)

    def test_trajectory(self):
        plans, past = layouts("coop_candidates"), layouts("floor_winners")
        self.assertEqual(len(plans), 720)
        with np.load(DATA/"guard_domain.npz", allow_pickle=False) as lib:
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    geometry(self, d, arm, rows, lib, plans, past, shortlist(self, d, arm, rows))

    def test_direct_decisions_and_budgets(self):
        winners, past = layouts("coop_winners"), layouts("floor_winners")
        nominees = layouts("coop_shortlist")
        self.assertEqual(len(winners), 18)
        self.assertEqual(len(nominees), 36)
        self.assertEqual(len(records("coop_limits")), 238)
        with np.load(DATA/"coop_observations.npz", allow_pickle=False) as z:
            for d in DEVICES:
                caps, L, F, n, short, aim, _ = constants(d)
                limits = dict(caps, N=n, S30=short[0], S40=short[1], joint30=aim[0], joint40=aim[1])
                limits.update({k+str(i): v for k, col in (("L", L), ("F", F)) for i, v in enumerate(col)})
                bounds = by(records("coop_limits"), device=d)
                self.assertEqual(list(limits), [q["bound"] for q in bounds])
                np.testing.assert_allclose([float(q["value"]) for q in bounds], list(limits.values()),
                                           rtol=0., atol=1.e-12)
                for arm in ARMS:
                    with self.subTest(device=d, arm=arm):
                        rows = index("search")[d, arm]
                        slots = shortlist(self, d, arm, rows)
                        for tag, q in slots.items():
                            self.assertEqual(digest(*nominees[d, arm+"_"+tag]), q["key"])
                        decision(self, d, arm, slots, past, winners, z)
                        budget(self, d, arm, rows, slots)

    def test_geometry_coverage(self):
        spec = {r["geometry"]: (r["bias_um"], r["radius_um"], r["shrink"])
                for r in records("floor_winner_qa")}
        self.assertEqual(len(spec), 30)
        readings = {}
        for layout, report, count in (("candidates", "candidates", 21600), ("shortlist", "shortlist", 1080),
                                      ("winners", "winner", 540)):
            keys = {case: digest(*pair) for case, pair in layouts("coop_"+layout).items()}
            expected = set(product(keys, spec))
            self.assertEqual(len(expected), count)
            for q in records("coop_"+report+"_qa"):
                case, state = (q["device"], q["variant"]), q["geometry"]
                expected.remove((case, state))
                self.assertEqual(q["layout_sha256"], keys[case])
                self.assertEqual((q["bias_um"], q["radius_um"], q["shrink"]), spec[state])
                self.assertEqual((int(q["qa_ok"]), int(q["strict_ok"])), (1, 1))
                x = [float(q[k]) for k in ("h_min_um", "g_min_um", "wall_min_um")]
                self.assertTrue(np.isfinite(x).all() and min(x[:2]) >= 80.-1.e-8)
                previous = readings.setdefault((case[0], keys[case], state), x)
                np.testing.assert_allclose(x, previous, atol=1.e-8, rtol=0.)
            self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
