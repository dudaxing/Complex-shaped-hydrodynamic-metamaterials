"""Independent offline audit of the three Reserve search trajectories and update ledgers."""
import cmath
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
import math
import unittest

import numpy as np
from . import test_bridge_search as old
from .test_guard_search import DATA, DEVICES, MESHES, by, digest, layouts, goal, records


ARMS = ("adaptive", "strict", "tangent")
OLD = ("inc", "elite", "buffer")
STARTS = (*OLD, "feedback")
SLOTS = ("trial", "refine")
ORIGIN = dict(comp_conc=("inc", "plain_refine", "zero_refine"),
              circ_cloak=("inc", "zero_refine", "plain_trial"),
              comp_cloak=("inc", "bridge_refine", "zero_trial"),
              circ_conc=("inc", "bridge_trial", "zero_refine"),
              circ_rot=("inc", "zero_refine", "bridge_refine"),
              comp_rot=("inc", "alt", "zero_trial"))
TOL = 1.e-10
GROUPS = [(i,) for i in range(6)]+list(combinations(range(6), 2))
KEYS = ("edits", "finite", "linear", "picked", "admissible", "ledger")
FIRST = (("center", 0), ("risk", 1), ("risk", 3), ("risk", 6), ("pair", 2), ("pair", 4),
         ("margin", 1), ("margin", 3), ("single_update", 1), ("pair_update", 2))
LOCAL = (("center", 0), ("risk", 1), ("risk", 2), ("risk", 4), ("pair", 2), ("pair", 4),
         ("margin", 1), ("margin", 2), ("single_update", 1), ("pair_update", 2))


@lru_cache(None)
def index(name):
    grouped = defaultdict(list)
    for row in records("reserve_"+name):
        grouped[row["device"], row["arm"]].append(row)
    if set(grouped) != set(product(DEVICES, ARMS)):
        raise ValueError(f"Unexpected arms in {name}")
    return dict(grouped)


def centers():
    bank = {**old.centers(), **layouts("bridge_shortlist")}
    return {(d, t): bank[d, v] for d in DEVICES for t, v in zip(OLD, ORIGIN[d], strict=True)}


def number(d, k, x):
    if k == "F" and d.endswith("rot"):
        return abs(1-cmath.exp(1j*math.radians(float(x))))
    return float(x)


@lru_cache(None)
def limits(d, arm, measured=False):
    """Scalar, geometry-matched calibration over the prior Bridge library only."""
    if arm == "strict":
        return 0., 0.
    if arm == "common":
        return .10, .10
    if arm not in ("adaptive", "tangent"):
        raise ValueError(arm)
    bank = {(q["variant"], q["mesh"], q["scenario"]): q
            for q in by(records("bridge_matched"), device=d)}
    for q in by(records("bridge_outside"), device=d):
        i = q["variant"], q["mesh"], q["scenario"]
        assert bank[i]["key"] == q["key"]
        bank[i] = dict(bank[i], **q, method="MAC")
    training = by(records("bridge_proposals"), device=d, method="z")
    assert len(training) == 6
    results = []
    for metric in ("L", "F"):
        err = [0.]
        for f in ("bridge_held", "bridge_outside_errors"):
            for q in by(records(f), device=d, metric=metric):
                if q["variant"] != "inc":
                    err.append(float(q["delta"])-float(q["est_delta"]))
        deviations = [0.]
        for row in training:
            label = row["arm"]+"_"+row["tag"]
            changes = []
            for (tag, m, s), x in bank.items():
                if tag != label:
                    continue
                y = bank["inc", m, s]
                assert x["method"] == y["method"] and row["key"] == x["key"]
                change = float(y["speed"])*(number(d, metric, x[metric])-number(d, metric, y[metric]))
                changes.append(change+(max(err) if x["method"] == "prediction" else 0.))
            assert len(changes) == 114
            deviations.append(max(changes)-float(row[("D" if measured else "pred_D")+metric]))
        results.append(.10-max(deviations))
    return tuple(results)


def grade(d, a, obs, measured=False):
    stats = old.reference(d, "bridge", obs)
    l, f = limits(d, a, measured)
    gate = max(stats["hard"], 1+(stats["DL"]-l)/10., 1+(stats["DF"]-f)/10.)
    return dict(stats, gate=gate, feasible=int(gate <= 1.+TOL))


def score(d, a, z, rule):
    obs = old.decode(d, z, True)
    # The Bridge guide is unchanged. Only the last positive-part penalty uses the new allowance.
    value = old.merit(d, "bridge", obs, rule)
    pad = .001 if rule == "margin" else .00015
    previous = old.reference(d, "bridge", obs)["gate"]
    actual = grade(d, a, obs)["gate"]
    return value+8*(max(0., actual-1.+pad)-max(0., previous-1.+pad))


def check(test, d, a, row, obs, prefix="", measured=False):
    result = grade(d, a, obs, measured)
    for k in ("feasible", "zero"):
        test.assertEqual(int(row[prefix+k]), result[k])
    np.testing.assert_allclose([float(row[prefix+k]) for k in result], list(result.values()),
                               atol=2.e-10, rtol=1.e-11)


def shortlist(test, d, a, rows):
    banned = {q["key"] for k in ("floor_front", "coop_front", "bridge_front")
              for q in by(records(k), device=d)}
    selected = {}
    for slot, bank in zip(SLOTS, (rows[:30], rows[30:]), strict=True):
        options = {}
        for q in bank:
            if q["key"] not in banned:
                options.setdefault(q["key"], q)
        pool = list(options.values())
        if slot == "trial":
            priority = [r for r in pool if r["rule"] in ("single_update", "pair_update")]
            if priority:
                pool = priority
        winner = min(pool, key=lambda x: (max(0., float(x["gate"])-1.-TOL), float(x["score"])))
        test.assertEqual([(x["slot"], x["label"]) for x in bank if x["slot"]], [(slot, winner["label"])])
        selected[slot] = winner
        banned.add(winner["key"])
    test.assertEqual(rows[30]["key"], selected["trial"]["key"])
    return selected


def batch(test, d, a, start, archive, obs, center, menu, plans):
    """Reconstruct both picked sets, their tie breakers and all pair tangents."""
    prefix = f"{d}__{a}__{start}__"
    edits, finite, linear, picks, allowed, stats = (archive[prefix+k] for k in KEYS)
    test.assertEqual((edits.shape, linear.shape, finite.shape), ((6, 2), (21, 18, 7), (21, 18, 7)))
    test.assertTrue(np.isfinite(linear).all() and np.isfinite(finite).all())
    test.assertEqual(len(set(edits[:, 0])), 6)
    for c, t in edits:
        test.assertTrue(0 <= c < 2500 and t in menu[:, c] and t != center[c])
    test.assertEqual((allowed.shape, picks.shape), ((21,), (2,)))
    test.assertTrue(np.isin(allowed, (0, 1)).all() and np.all(allowed[:6] == 1))
    expected = {(str(m), s) for m, s in product(MESHES, old.CHANNELS)}
    for m, s, proj, cols in stats:
        expected.remove((m, s))
        test.assertTrue(0. <= float(proj) < math.inf)
        test.assertEqual(int(cols), 38)
    test.assertFalse(expected)
    anchor = obs[f"{d}__{a}_{start}_00__z"]
    for i, (j, k) in enumerate(GROUPS[6:], 6):
        np.testing.assert_allclose(linear[i], linear[j]+linear[k]-anchor, atol=2.e-14, rtol=2.e-14)
    forecast = linear if a == "tangent" else finite
    scores = [score(d, a, z, "risk") for z in forecast]
    for size, selected in enumerate(picks, 1):
        def assembly(j):
            ids = center.copy()
            for i in GROUPS[j]:
                c, t = edits[i]
                ids[c] = t
            return ids

        candidates = [i for i, g in enumerate(GROUPS) if len(g) == size and allowed[i]]
        def key(j):
            return (any(np.array_equal(x, assembly(j)) for x in plans[:7+size]), scores[j])
        test.assertEqual(selected, min(candidates, key=key))
        np.testing.assert_array_equal(plans[7+size], assembly(selected))
        q = obs[f"{d}__{a}_{start}_{7+size:02d}__tangent"]
        np.testing.assert_array_equal(q, linear[selected])


def trajectory(test, d, a, rows, slots, lib, candidates, prior, updates, obs):
    sid, params, menu = (lib[d+"__"+k] for k in ("sid", "params", "menu"))
    lookup = {(int(k), p.tobytes()): i for i, (k, p) in enumerate(zip(sid, params, strict=True))}
    test.assertEqual(len(lookup), len(sid))
    test.assertEqual(menu.shape, (21, 2500))
    traces = defaultdict(list)
    for row in index("steps")[d, a]:
        traces[row["label"]].append(row)
    for start in STARTS:
        if start == "feedback":
            sx, px = candidates[d, a+"_"+slots["trial"]["label"]]
        else:
            sx, px = prior[d, start]
        center = np.array([lookup[int(k), p.tobytes()] for k, p in zip(sx.flat, px.reshape(-1, 9), strict=True)])
        test.assertTrue((menu == center).any(axis=0).all())
        run = by(rows, start=start)
        schedule = LOCAL if start == "feedback" else FIRST
        test.assertEqual([(q["rule"], int(q["radius"])) for q in run], list(schedule))
        plans, seen = [], {}
        for i, q in enumerate(run):
            label = q["label"]
            test.assertEqual((label, int(q["record"])), (f"{start}_{i:02d}", i))
            test.assertTrue(0 < float(q["seconds"]) < np.inf if i == 0 else float(q["seconds"]) == 0.)
            path = traces.pop(label, [])
            before, rejected = seen.get(q["rule"], ([], 0))
            sequence = [(r["atom"], r["cell"], r["dest"]) for r in path]
            test.assertEqual(sequence[:len(before)], before)
            test.assertGreaterEqual(int(q["rejected"]), rejected)
            seen[q["rule"]] = sequence, int(q["rejected"])
            if q["rule"].endswith("_update"):
                # Finite pairing may combine any two admissible menu points, including neighbours.
                ids = center.copy()
                test.assertEqual(len(path), int(q["radius"]))
                for atom, c, t in sequence:
                    c, t = int(c), int(t)
                    test.assertEqual(int(atom), 0)
                    test.assertTrue(0 <= c < 2500 and t in menu[:, c] and ids[c] == center[c] and t != center[c])
                    ids[c] = t
            else:
                ids = old.rebuild(test, d, a, q, path, center, menu, params)
            plans.append(ids)
            k, par = candidates[d, a+"_"+label]
            test.assertEqual((k.shape, par.shape), ((50, 50), (50, 50, 9)))
            test.assertEqual(sid[ids].tobytes(), k.tobytes())
            test.assertEqual(params[ids].tobytes(), par.tobytes())
            test.assertEqual(digest(k, par), q["key"])
        batch(test, d, a, start, updates, obs, center, menu, plans)
    test.assertFalse(traces)


AXES, CHANNELS, MIX, SHELL = old.AXES, old.CHANNELS, old.MIX, old.SHELL


def origin(d, tag):
    source = ORIGIN[d][OLD.index(tag)]
    a, v = source.split("_") if "_" in source else ("bridge", source)
    return by(records("bridge_direct"), device=d, tag=v, arm=a)


def decision(test, d, arm, slots, past, winners, z):
    rows, logs = (index(name)[d, arm] for name in ("front", "direct"))
    test.assertEqual(len(logs), 5*18)
    test.assertEqual([q["tag"] for q in rows], [*OLD, *SLOTS])
    test.assertEqual(len({q["key"] for q in rows}), 5)
    for q in rows:
        tag = q["tag"]
        data = by(logs, tag=tag)
        test.assertTrue(all(r["key"] == q["key"] and r["label"] == q["label"] for r in data))
        test.assertTrue(all("b" in r and "source" in r for r in data))
        if tag in OLD:
            test.assertEqual(q["key"], digest(*past[d, tag]))
            test.assertEqual(q["label"], "old_"+tag)
            for a, b in zip(data, origin(d, tag), strict=True):
                for k in ("mesh", "scenario", "key"):
                    test.assertEqual(a[k], b[k])
                for k in ("L", "J", "E", "F", "gain", "angle_deg", "Cxx", "Cxy", "Cyx", "Cyy", "dP_Pa"):
                    test.assertAlmostEqual(float(a[k]), float(b[k]), delta=2.e-10)
        else:
            test.assertEqual((q["key"], q["label"]), (slots[tag]["key"], slots[tag]["label"]))
        C, obs = old.direct(test, d, data)
        check(test, d, "common", q, obs)
        check(test, d, "common" if tag == "inc" else arm, q, obs, "native_", measured=True)
        if tag != "refine":
            start = tag if tag in OLD else "feedback"
            a = z[f"{d}__{arm}_{start}_00__z"]
            np.testing.assert_allclose(a[:, 3:].reshape(-1, 2, 2)+goal(d), C, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(old.decode(d, a)["E"], obs["E"], atol=2.e-10, rtol=0.)
    active = np.array([bool(int(r["feasible"])) for r in rows])
    for flag, axes in (("front", AXES), ("nw", AXES[:2])):
        coords = np.array([[float(q[k]) for k in axes] for q in rows])
        for i, x in enumerate(coords):
            dominated = np.any(active & (coords <= x).all(axis=1) & (coords < x).any(axis=1))
            test.assertEqual(int(rows[i][flag]), int(active[i] and not dominated))
    valid = [q for q in rows if int(q["native_feasible"])]
    win = min(valid, key=lambda q: tuple(float(q[k]) for k in ("score", *AXES)))
    test.assertEqual([r["tag"] for r in rows if int(r["chosen"])], [win["tag"]])
    test.assertEqual(win["key"], digest(*winners[d, arm]))
    test.assertEqual((int(win["feasible"]), int(rows[0]["zero"])), (1, 1))
    for k in ("N", "W", "K", "score"):
        test.assertLessEqual(float(win[k]), float(rows[0][k])*(1+TOL))
    for k in ("DL", "DF"):
        test.assertLessEqual(float(win[k]), .10+10*TOL)


def budget(test, d, arm, rows, slots):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, CHANNELS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product(STARTS, MESHES, CHANNELS))
    expected.update((v, -2, "finite", m, s) for v, m, s in product(STARTS, MESHES, CHANNELS))
    test.assertEqual(len(expected), 480)
    rhs = 0
    for q in index("factors")[d, arm]:
        expected.remove((q["start"], int(q["record"]), q["rule"], int(q["mesh"]), q["state"]))
        test.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
        if q["rule"] == "center":
            rhs += 14 if q["state"] == SHELL else 28
    test.assertFalse(expected)
    test.assertEqual(rhs, 1008)
    expected = {(role, tag, slots[tag]["key"], m, s)
                for role, states in (("trials", CHANNELS), ("checks", ("minus5", "mix_minus_1560_0")))
                for tag, m, s in product(SLOTS, MESHES, states)}
    calls = index("mac")[d, arm]
    test.assertEqual(len({q["field_sha256"] for q in calls}), 28)
    maps = {q["map_sha256"] for q in by(records("coop_shell_mac"), device=d)}
    test.assertEqual(len(maps), 1)
    ids = {shell: {q["identity"] for q in calls if (q["state"] == SHELL) == shell}
           for shell in (False, True)}
    test.assertEqual([len(ids[b]) for b in (True, False)], [1, 1])
    test.assertNotEqual(ids[False], ids[True])
    for q in calls:
        s = q["state"]
        expected.remove((q["role"], q["tag"], q["key"], int(q["mesh"]), s))
        h, g = {"mix_minus_1560_80": (1560, 80), "mix_minus_1560_0": (1560, 0),
                MIX: (1640, 0)}.get(s, (1600, 0))
        test.assertEqual((int(q["height_um"]), int(q["gap_um"])), (h, g))
        test.assertAlmostEqual(float(q["drag"]), 12*(800/(h+g))**2, places=12)
        test.assertEqual(q["map_sha256"], next(iter(maps)) if s == SHELL else "")
        test.assertTrue(0 < int(q["ndof"]) <= int(q["nnz"]))
        test.assertTrue(0 <= int(q["sealed"]) < (50*int(q["mesh"]))**2)
        for name in ("residual_x", "residual_y"):
            test.assertTrue(0 <= float(q[name]) < 1.e-7)
        for name in ("seconds", "peak_mib"):
            test.assertTrue(0 < float(q[name]) < np.inf)
        for name in ("identity", "field_sha256"):
            test.assertRegex(q[name], r"^[0-9a-f]{64}$")
    test.assertFalse(expected)


class ReserveTrace(unittest.TestCase):
    def test_frozen_reference(self):
        past = centers()
        self.assertEqual(set(past), set(product(DEVICES, OLD)))
        for d in DEVICES:
            for tag in OLD:
                raw = origin(d, tag)
                self.assertEqual(digest(*past[d, tag]), raw[0]["key"])
                _, obs = old.direct(self, d, raw)
                if tag == "inc":
                    q = grade(d, "common", obs)
                    self.assertEqual(q["zero"], 1)
                    for k in ("S", "X", "A", "K"):
                        self.assertAlmostEqual(q[k], 1., delta=TOL)
                    for k in ("DL", "DF"):
                        self.assertAlmostEqual(q[k], 0., delta=TOL)

    def test_scalar(self):
        from . import reserve_model
        for d in DEVICES:
            cols = [old.synthetic(self, d, t) for t in old.OLD]
            extra = cols[0].copy()
            extra[14, 0] += 5.e-6
            extra[12:14, 4:6] += .0004
            cols.append(extra)
            for a in (*ARMS, "common"):
                with self.subTest(device=d, arm=a):
                    for measured in (False, True):
                        np.testing.assert_allclose(limits(d, a, measured),
                                                   reserve_model.allowance(d, a, measured), atol=2.e-10, rtol=0.)
                    for z in cols:
                        check(self, d, a, reserve_model.grade(d, a, z, goal(d)), old.decode(d, z))
                    for rule in ("risk", "pair", "margin"):
                        scores = reserve_model.merit(d, a, np.stack(cols, axis=1), goal(d), rule)
                        expected = [score(d, a, z, rule) for z in cols]
                        np.testing.assert_allclose(scores, expected, atol=2.e-10, rtol=1.e-11)

    def test_scores_and_nominations(self):
        with np.load(DATA/"reserve_observations.npz", allow_pickle=False) as z:
            self.assertEqual(len(z.files), 2166)
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    self.assertEqual([q["start"] for q in rows], [s for s in STARTS for _ in range(10)])
                    np.testing.assert_allclose(z[d+"__goal"], goal(d), rtol=0., atol=1.e-14)
                    for q in rows:
                        prefix = f"{d}__{arm}_{q['label']}__"
                        a, legacy, tangent = (z[prefix+k] for k in ("z", "legacy", "tangent"))
                        obs = old.decode(d, a)
                        check(self, d, arm, q, obs)
                        check(self, d, "common", q, obs, "common_")
                        check(self, d, arm, q, old.decode(d, legacy), "legacy_")
                        check(self, d, arm, q, old.decode(d, tangent, True), "tangent_")
                        idx = [0, 1, 6, 7]
                        np.testing.assert_allclose(legacy[idx], a[idx], rtol=0., atol=1.e-12)
                        if q["rule"] == "center":
                            np.testing.assert_array_equal(tangent, a)
                            if q["start"] in OLD:
                                np.testing.assert_allclose(a, z[f"{d}__adaptive_{q['label']}__z"],
                                                           atol=2.e-10, rtol=0.)
                    shortlist(self, d, arm, rows)


    def test_trajectory(self):
        plans, past = layouts("reserve_candidates"), centers()
        self.assertEqual(len(plans), 720)
        with (np.load(DATA/"guard_domain.npz", allow_pickle=False) as lib,
              np.load(DATA/"reserve_updates.npz", allow_pickle=False) as updates,
              np.load(DATA/"reserve_observations.npz", allow_pickle=False) as obs):
            self.assertEqual(len(updates.files), 432)
            for d, a in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=a):
                    rows = index("search")[d, a]
                    trajectory(self, d, a, rows, shortlist(self, d, a, rows), lib, plans, past, updates, obs)

    def test_direct_decisions_and_budgets(self):
        winners, past = layouts("reserve_winners"), centers()
        nominees = layouts("reserve_shortlist")
        self.assertEqual(len(winners), 18)
        self.assertEqual(len(nominees), 36)
        with np.load(DATA/"reserve_observations.npz", allow_pickle=False) as z:
            for d, arm in product(DEVICES, ARMS):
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
            keys = {case: digest(*pair) for case, pair in layouts("reserve_"+layout).items()}
            expected = set(product(keys, spec))
            self.assertEqual(len(expected), count)
            for q in records("reserve_"+report+"_qa"):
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
