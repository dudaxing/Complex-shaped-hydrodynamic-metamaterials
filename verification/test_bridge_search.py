"""Scalar checks of the bridge search using published archives only. No PDE calls."""
import cmath
from collections import defaultdict
from functools import lru_cache
from itertools import product
import math
import unittest

import numpy as np

from .test_guard_search import (DATA, DEVICES, MESHES, SOURCES, by, digest, goal,
                                layouts, metrics, records)
from .test_balance_search import CASES, constraints
from .test_floor_search import constants as floor_limits, prior


ARMS = ("bridge", "plain", "zero")
OLD = ("inc", "alt", "repair")
STARTS = (*OLD, "feedback")
SLOTS = ("trial", "refine")
ORIGINAL = dict(comp_conc=("full", "free", "fixed_refine"),
                circ_cloak=("fixed_refine", "full", "coop_refine"),
                comp_cloak=("coop_refine", "full", "peak_refine"),
                circ_conc=("full", "fixed_refine", "coop_refine"),
                circ_rot=("fixed_refine", "coop_refine", "peak_refine"),
                comp_rot=("full", "coop_refine", "peak_trial"))
AXES = ("N", "W", "S", "X", "A", "K", "DL", "DF")
SHELL = "plus2_shell"
MIX = "mix_plus_1640_0"
CHANNELS = (*SOURCES, MIX, SHELL)
TRAIN = (*CASES, *product(MESHES, (MIX, "mix_plus_1560_80", SHELL)))
EPS = 1.e-10
FIRST = (("center", 0), ("risk", 1), ("risk", 4), ("risk", 9),
         ("pair", 2), ("pair", 4), ("pair", 8), ("margin", 2), ("margin", 6))
LOCAL = (("center", 0), ("risk", 1), ("risk", 3), ("risk", 6),
         ("pair", 2), ("pair", 4), ("pair", 6), ("margin", 1), ("margin", 4))


@lru_cache(None)
def index(name):
    grouped = defaultdict(list)
    for row in records("bridge_"+name):
        grouped[row["device"], row["arm"]].append(row)
    if set(grouped) != set(product(DEVICES, ARMS)):
        raise ValueError(f"Unexpected arms in {name}")
    return dict(grouped)


def centers():
    all_pairs = {**layouts("floor_winners"), **layouts("coop_shortlist")}
    return {(d, t): all_pairs[d, v] for d in DEVICES for t, v in zip(OLD, ORIGINAL[d], strict=True)}


@lru_cache(None)
def origin(d, tag):
    label = ORIGINAL[d][OLD.index(tag)]
    if "_" in label:
        arm, slot = label.split("_")
        raw = by(records("coop_direct"), device=d, tag=slot, arm=arm)
    else:
        raw = by(records("coop_direct"), device=d, tag=label, arm="coop")
    raw += by(records("coop_plus"), device=d, variant=label)
    raw += by(records("coop_shell"), device=d, variant=label)
    lookup = {(int(r["mesh"]), r["scenario"]): r for r in raw}
    if len(raw) != len(TRAIN) or set(lookup) != set(TRAIN) or len({r["key"] for r in raw}) != 1:
        raise ValueError("Invalid historical center")
    return [lookup[t] for t in TRAIN]


def direct(test, d, raw):
    test.assertEqual([(int(r["mesh"]), r["scenario"]) for r in raw], list(TRAIN))
    C = np.array([[float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")] for q in raw]).reshape(-1, 2, 2)
    test.assertTrue(np.all(np.linalg.det(C) > 0.))
    e = np.array([float(q["E"]) for q in raw])
    test.assertTrue(np.isfinite(e).all() and np.all(e >= 0))
    data = metrics(d, C, e)
    for q, (_, s) in zip(raw, TRAIN, strict=True):
        if "source" in q:
            src = {"short160": "nominal", "mix_minus_1640_0": SOURCES[1],
                   "plus5_short160": "plus5", "mix_plus_1560_80": MIX}.get(s, s)
            test.assertEqual(q["source"], src)
        test.assertTrue(0 < float(q["dP_Pa"]) < np.inf)
    for k in ("L", "J", "gain", "angle_deg", "F", "b"):
        for q, v in zip(raw, data[k], strict=True):
            if k != "b" or "b" in q:
                test.assertAlmostEqual(float(q[k]), v, delta=2.e-10)
    return C, data


def decode(d, z, tangent=False):
    if z.shape != (18, 7) or not np.isfinite(z).all():
        raise ValueError("Invalid seven-observable array")
    vals = np.linalg.eigvalsh(z[:, [0, 1, 1, 2]].reshape(-1, 2, 2))
    C = z[:, 3:].reshape(-1, 2, 2)+goal(d)
    if (not tangent and vals.min() < -1.e-12) or np.min(np.linalg.det(C)) <= 0.:
        raise ValueError("Invalid Gram matrix or core")
    return metrics(d, C, np.sqrt(np.maximum(0., vals[:, 1])))


@lru_cache(None)
def constants(d):
    caps, _, _, n, short = floor_limits(d)
    joint = [float(r["gain"]) for r in prior(d, "joint")[1::6]]
    raw = origin(d, "inc")
    C = np.array([[float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")] for q in raw]).reshape(-1, 2, 2)
    ref = metrics(d, C, np.array([float(q["E"]) for q in raw]))
    if min(*ref["L"], *ref["F"], *joint) <= 0:
        raise ValueError("Undefined score")
    return caps, n, short, joint, ref


def reference(d, arm, obs):
    """Recompute the eight objectives and the three nested eligibility tests."""
    caps, n, short, _, ref = constants(d)
    L, F, l0, f0 = obs["L"], obs["F"], ref["L"], ref["F"]
    fab = max(x/caps[k] for k, x in constraints(d, {k: v[:12] for k, v in obs.items()}).items())
    N, W = max(L[0], L[6]), max(L)
    S = max(F[i]/f0[i] for i in (1, 7))
    X = max(L[i]/l0[i] for i in (5, 11))
    A, K = sum(L/l0)/len(L), max(F)/max(f0)

    def phi(x):
        return abs(1-cmath.exp(1j*math.radians(x))) if d.endswith("rot") else x

    dl, df = [], []
    for i, (_, s) in enumerate(TRAIN):
        depth_mm = 1.64 if s.startswith("mix_") else 1.60
        velocity = 1624.*1000/(60*40*depth_mm)
        dl.append(velocity*(L[i]-l0[i]))
        df.append(velocity*(phi(F[i])-phi(f0[i])))
    DL, DF = max(dl), max(df)
    u, w = N/max(l0[0], l0[6]), W/max(l0)
    hard = max(u, w, K, N/n, F[1]/short[0], F[7]/short[1], fab)
    tol = 0. if arm == "zero" else .10
    gate = max(hard, 1+(DL-tol)/10., 1+(DF-tol)/10.)
    coeff = (.30, .45, .50, .19, .24, .25, .012, .012)
    score = max(u, w, S, X, K)+sum(a*x for a, x in zip(coeff, (u, w, S, X, A, K, DL, DF), strict=True))
    return dict(N=N, W=W, S=S, X=X, A=A, K=K, DL=DL, DF=DF, score=score, gate=gate,
                hard=hard, fab=fab, zero=int(hard <= 1+EPS and max(DL, DF) <= 10*EPS),
                feasible=int(hard <= 1+EPS and max(DL, DF) <= tol+10*EPS))


def merit(d, arm, obs, rule):
    """The anti-linear increment is checked independently via singular-value differences."""
    q = reference(d, arm, obs)
    _, _, _, joint, ref = constants(d)
    S, X, l0 = q["S"], q["X"], ref["L"]
    pad = .001 if rule == "margin" else .00015
    value = q["score"]+9*max(q["hard"]-1+pad, 0.)+8*max(q["gate"]-1+pad, 0.)
    if rule == "margin":
        return value+.7*q["N"]/max(l0[0], l0[6])
    if arm == "plain":
        return value+(.70*S+.55*X if rule == "pair" else 0.)
    e, b = obs["E"], obs["b"]
    growth = [i for i, (_, s) in enumerate(TRAIN) if s in ("plus5", MIX, "mix_plus_1560_80", SHELL)]
    debt = max(0., *((b[i]**2-ref["b"][i]**2)/l0[i]**2 for i in growth))
    if d.endswith("conc"):
        target = goal(d)[0, 0]
        costs = []
        for i in growth:
            j = MESHES.index(TRAIN[i][0])
            base = joint[j] if d == "comp_conc" else target
            price = max(0., base-obs["gain"][1+6*j])
            a = math.hypot(obs["gain"][i]+price, b[i])
            residual = abs(cmath.rect(a, math.radians(obs["angle_deg"][i]))-target)+b[i]
            costs.append(math.hypot(e[i], residual)/l0[i])
        guide = 1.55*S+1.45*max(costs)+.5*sum(costs)/len(costs)
    elif d.endswith("cloak"):
        guide = 1.20*X+.75*max(e/l0)+.35*max(b[i]/l0[i] for i in growth)
    else:
        guide = .90*S+.45*max(e/l0)+.50*max(b/l0)
    weight = .75 if d.endswith("rot") else 1.4
    return value+(.28 if rule == "risk" else 1.)*(guide+weight*debt)


def check_row(test, d, arm, q, obs, prefix=""):
    values = reference(d, arm, obs)
    for k in ("zero", "feasible"):
        test.assertEqual(int(q[prefix+k]), values.pop(k))
    np.testing.assert_allclose([float(q[prefix+k]) for k in values], list(values.values()),
                               atol=2.e-10, rtol=1.e-11)


def shortlist(test, d, arm, rows):
    banned = {q["key"] for source in ("floor_front", "coop_front") for q in by(records(source), device=d)}
    selected = {}
    for tag, bank in zip(SLOTS, (rows[:27], rows[27:]), strict=True):
        restrict = tag == "trial" and d == "circ_cloak" and arm != "plain"
        unique = {}
        for q in bank:
            if q["key"] not in banned and (not restrict or q["rule"] == "pair"):
                unique.setdefault(q["key"], q)
        chosen = min(unique.values(), key=lambda r: (max(0., float(r["gate"])-1-EPS), float(r["score"])))
        test.assertEqual([(q["slot"], q["label"]) for q in bank if q["slot"]], [(tag, chosen["label"])])
        selected[tag] = chosen
        banned.add(chosen["key"])
    test.assertEqual(rows[27]["key"], selected["trial"]["key"])
    return selected


def rebuild(test, d, arm, q, trace, center, menu, params):
    """Check ordered site pairs separately from standard blocks and symmetry orbits."""
    test.assertEqual(len(trace), int(q["radius"]))
    pair_rule = q["rule"] == "pair" and arm != "plain"
    ids = center.copy()
    groups = defaultdict(list)
    for r in trace:
        i, c, t = (int(r[k]) for k in ("atom", "cell", "dest"))
        test.assertTrue(0 <= c < 2500 and 0 <= t < len(params))
        test.assertEqual(ids[c], center[c])
        test.assertIn(t, menu[:, c])
        test.assertNotEqual(t, center[c])
        if d == "circ_rot" and q["rule"] == "margin":
            if 7 <= math.hypot(c//50-24.5, c%50-24.5) < 7+8/3:
                test.assertGreaterEqual(params[t, 0], params[center[c], 0])
        ids[c] = t
        groups[i].append(c)
    test.assertEqual([int(r["atom"]) for r in trace],
                     [i for i in range(len(groups)) for _ in groups[i]])
    for cells in groups.values():
        if pair_rule:
            test.assertEqual(len(cells), 2)
            p, r = cells
            test.assertLess(p, r)
            test.assertTrue(p+r == 2499 or math.hypot(p//50-r//50, p%50-r%50) >= 10)
            continue
        if len(cells) == 1:
            continue
        x, y = divmod(cells[0], 50)
        corner = (x//2)*100+2*(y//2)
        block = [corner+j for j in (0, 1, 50, 51)]
        orbit = [cells[0], 50*(49-y)+x, 50*(49-x)+49-y, 50*y+49-x]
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
    test.assertEqual(len(steps), 3*36+27)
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
            test.assertTrue(0 < float(q["seconds"]) < np.inf if i == 0 else float(q["seconds"]) == 0.)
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
        C, obs = direct(test, d, data)
        check_row(test, d, "bridge", q, obs)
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
    test.assertEqual((int(win["front"]), int(rows[0]["zero"])), (1, 1))
    for k in ("N", "W", "K", "score"):
        test.assertLessEqual(float(win[k]), float(rows[0][k])*(1+EPS))
    for k in ("DL", "DF"):
        test.assertLessEqual(float(win[k]), .10+10*EPS)


def budget(test, d, arm, rows, slots):
    expected = {(r["start"], int(r["record"]), r["rule"], m, s)
                for r in rows for m, s in product(MESHES, CHANNELS)}
    expected.update((v, -1, "anchor", m, s) for v, m, s in product(STARTS, MESHES, CHANNELS))
    test.assertEqual(len(expected), 400)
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


def synthetic(test, d, tag):
    C, data = direct(test, d, origin(d, tag))
    return np.column_stack((data["E"]**2, np.zeros((18, 2)), (C-goal(d)).reshape(18, 4)))


class BridgeTrace(unittest.TestCase):
    def test_frozen_reference(self):
        past = centers()
        self.assertEqual(set(past), set(product(DEVICES, OLD)))
        for d in DEVICES:
            for tag in OLD:
                raw = origin(d, tag)
                self.assertEqual(digest(*past[d, tag]), raw[0]["key"])
                _, obs = direct(self, d, raw)
                if tag == "inc":
                    q = reference(d, "bridge", obs)
                    self.assertEqual(q["zero"], 1)
                    for k in ("S", "X", "A", "K"):
                        self.assertAlmostEqual(q[k], 1., delta=EPS)
                    for k in ("DL", "DF"):
                        self.assertAlmostEqual(q[k], 0., delta=EPS)

    def test_generation_objectives(self):
        from . import bridge_model
        for d in DEVICES:
            cols = [synthetic(self, d, t) for t in OLD]
            # Add a non-peak perturbation on a new channel, and turn the anti-linear part.
            extra = cols[0].copy()
            extra[14, 0] += 5.e-6
            extra[12:14, 4:6] += .0004
            cols.append(extra)
            observations = [decode(d, a) for a in cols]
            for arm in ARMS:
                with self.subTest(device=d, arm=arm):
                    for z, obs in zip(cols, observations, strict=True):
                        check_row(self, d, arm, bridge_model.grade(d, arm, z, goal(d)), obs)
                    for rule in ("risk", "pair", "margin"):
                        scores = bridge_model.merit(d, arm, np.stack(cols, axis=1), goal(d), rule)
                        expected = [merit(d, arm, q, rule) for q in observations]
                        np.testing.assert_allclose(scores, expected, atol=2.e-10, rtol=1.e-11)
            # Preserve all training objectives except A, DL, score and the gate.
            L, F, b = (np.copy(observations[0][k]) for k in ("L", "F", "b"))
            j = min((12, 13, 14, 15, 16, 17), key=lambda i: L[i])
            speed = 1624.*1000/(60*40*(1.6 if TRAIN[j][1] == SHELL else 1.64))
            original = L[j]
            for excess in (.05, .100001):
                L[j] = original+excess/speed
                self.assertLess(L[j], max(L))
                q = bridge_model.report(bridge_model.criterion(d, L, F, b))
                self.assertAlmostEqual(q["DL"], excess, delta=EPS)
                self.assertEqual((q["feasible"], q["zero"]), (int(excess <= .10), 0))

    def test_pair_generation(self):
        """Independent exhaustive check on a small, nonuniform, synthetic move set."""
        from .bridge_search import cross_pairs
        d = "circ_cloak"
        z = synthetic(self, d, "inc")
        cells = (1224, 1275, 724, 1775, 900, 1599, 708, 1302, 824, 984, 1180, 672, 521, 1805)
        moves = np.array(list(product(cells, range(1, 8))))
        menu = np.arange(8)[:, None]*np.ones((1, 2500), int)
        grad = np.random.default_rng(191).normal(0., 1.e-6, size=(len(moves), 18, 7))
        # The first Gram diagonal stays positive. Stabilize the other one as well.
        grad[:, :, 2] = np.abs(grad[:, :, 2])+1.e-6
        obs = [decode(d, z+g) for g in grad]
        for arm in ("bridge", "zero"):
            order = sorted(range(len(moves)), key=lambda i: merit(d, arm, obs[i], "pair"))
            local = {c: [i for i in order if moves[i, 0] == c][:3] for c in cells}
            selected = set(order[:48])
            for j, (_, s) in enumerate(TRAIN):
                if s in ("nominal", "short160", "plus5", "plus5_short160", MIX, SHELL):
                    for k in ("L", "F"):
                        selected.update(sorted(range(len(moves)), key=lambda i: obs[i][k][j])[:6])
            expected = set()
            for i, (p, u) in enumerate(moves):
                for j, (r, v) in enumerate(moves):
                    if p < r:
                        mirrored = p+r == 2499 and (u == v or (i in local[p] and j in local[r]))
                        far = i in selected and j in selected and math.hypot(p//50-r//50, p%50-r%50) >= 10
                        if mirrored or far:
                            expected.add((i, j))
            pairs = cross_pairs(d, arm, moves, menu, z, grad.transpose(1, 0, 2), goal(d))
            self.assertEqual(len(pairs), len(expected))
            self.assertEqual(set(pairs), expected)

    def test_scores_and_nominations(self):
        with np.load(DATA/"bridge_observations.npz", allow_pickle=False) as z:
            self.assertEqual(len(z.files), 1950)
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    self.assertEqual([q["start"] for q in rows], [s for s in STARTS for _ in range(9)])
                    np.testing.assert_allclose(z[d+"__goal"], goal(d), rtol=0., atol=1.e-14)
                    for q in rows:
                        prefix = f"{d}__{arm}_{q['label']}__"
                        a, old, tangent = (z[prefix+k] for k in ("z", "legacy", "tangent"))
                        obs = decode(d, a)
                        check_row(self, d, arm, q, obs)
                        check_row(self, d, "bridge", q, obs, "common_")
                        check_row(self, d, arm, q, decode(d, old), "legacy_")
                        check_row(self, d, arm, q, decode(d, tangent, True), "tangent_")
                        idx = [0, 1, 6, 7]
                        np.testing.assert_allclose(old[idx], a[idx], rtol=0., atol=1.e-12)
                        if q["rule"] == "center":
                            np.testing.assert_array_equal(tangent, a)
                            if q["start"] in OLD:
                                np.testing.assert_allclose(a, z[f"{d}__bridge_{q['label']}__z"],
                                                           atol=2.e-10, rtol=0.)
                    shortlist(self, d, arm, rows)

    def test_trajectory(self):
        plans, past = layouts("bridge_candidates"), centers()
        self.assertEqual(len(plans), 648)
        with np.load(DATA/"guard_domain.npz", allow_pickle=False) as lib:
            for d, arm in product(DEVICES, ARMS):
                with self.subTest(device=d, arm=arm):
                    rows = index("search")[d, arm]
                    geometry(self, d, arm, rows, lib, plans, past, shortlist(self, d, arm, rows))

    def test_direct_decisions_and_budgets(self):
        winners, past = layouts("bridge_winners"), centers()
        nominees = layouts("bridge_shortlist")
        self.assertEqual(len(winners), 18)
        self.assertEqual(len(nominees), 36)
        with np.load(DATA/"bridge_observations.npz", allow_pickle=False) as z:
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
        for layout, report, count in (("candidates", "candidates", 19440), ("shortlist", "shortlist", 1080),
                                      ("winners", "winner", 540)):
            keys = {case: digest(*pair) for case, pair in layouts("bridge_"+layout).items()}
            expected = set(product(keys, spec))
            self.assertEqual(len(expected), count)
            for q in records("bridge_"+report+"_qa"):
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
