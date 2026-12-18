"""NumPy-only reconstruction of the two-menu uniform-wall experiment.

The proposal sees a single M20 anchor and a lazy R6 accessor. Its replay
requests the M20 challenger only after the archived proposal has been checked.
Full validation labels and the M33/M35/M40 subsets are tested separately.
"""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


DATA = Path(__file__).resolve().parent/"data"
DEVICES = tuple(f"{s}_{d}" for s in ("circ", "comp") for d in ("cloak", "conc", "rot"))
ARMS = tuple(d+"_"+k for d in DEVICES for k in ("free", "matched"))
STAGES = ("plain", "early")
MODES = ("legacy", "shared", "all", "phase", "screen", "adaptive")
MESHES = (20, 25, 30)
K = np.array([.00829809363295123, .008141831320777827, .008944865370782137])
REF = .008620743707167627
# Minimum length weights with sum(w)=1 and dot(w,K)=REF.
W = 1./3+(K-K.mean())*((REF-K.mean())/np.sum((K-K.mean())**2))


def close(actual, expected, tol=2.e-11):
    assert_allclose(actual, expected, rtol=1.e-10, atol=tol, equal_nan=False)


def digest(*values):
    return hashlib.sha256(b"".join(np.asarray(x, dtype="<f8").tobytes() for x in values)).hexdigest()


def background():
    params = np.zeros((50, 50, 9), dtype="<f8")
    params[..., :2] = .56
    return np.zeros((50, 50), dtype="<i4"), params


def key(sid, p):
    return hashlib.sha256(sid.tobytes()+p.tobytes()).hexdigest()


BG = key(*background())


def geometry(db, name):
    ids = db["ids"]
    mask = db[name+"_shell"]
    keys = []
    for indices in db[name]:
        loc = np.searchsorted(ids, indices)
        assert_array_equal(ids[loc], indices)
        sid, p = background()
        sid[mask], p[mask] = db["shape_id"][loc], db["params"][loc]
        keys.append(key(sid, p))
    return keys


def masks(dev):
    c = np.linspace(-1.96, 1.96, 50)
    x, y = np.meshgrid(c, c, indexing="ij")
    r, t = np.hypot(x, y), np.arctan2(y, x)
    a, b = .7, 1.5
    if dev.startswith("comp"):
        a = (.3 if dev.endswith("conc") else .4)*(17+2*np.cos(t)+np.sin(2*t)-2*np.sin(3*t))/12
        b = .4*(15+np.sin(t)-np.sin(2*t)+2*np.cos(5*t))/4.8
    return r <= a, (r > a) & (r < b), (r >= b) & (abs(x) < 1.84) & (abs(y) < 1.84)


def target(dev):
    if dev.endswith("cloak"):
        return np.eye(2)/np.e
    if dev.endswith("conc"):
        return np.eye(2)*(1.5 if dev == "circ_conc" else np.exp(.5))
    t = np.pi/(3 if dev == "circ_rot" else 8)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def opnorm(x):
    return np.linalg.svd(x, compute_uv=False)[..., 0]


def loss(y, goal):
    return np.hypot(opnorm(y[..., :-2, :]), opnorm(y[..., -2:, :]-goal))


def append_phase(x):
    return np.concatenate((x, sum(w*f for w, f in zip(W, x, strict=True))[None]))


def score(table, mode):
    if mode == "legacy":
        return table[0]
    if mode in ("shared", "all"):
        table = table[:3]
    return np.array([max(row[i]-min(row) for row in table) for i in range(table.shape[1])])


def regret_limits(lo, hi):
    """Individual extrema, excluding an impossible comparison with one's other endpoint."""
    def extremes(a, b):
        return np.array([max(0., max(a[g, i]-min(np.delete(b[g], i)) for g in range(4)))
                         for i in range(7)])
    return extremes(lo, hi), extremes(hi, lo)


def predict(h0, goal, fetch, mode):
    """Recompute every request and screen, without accepting a MAC panel."""
    base = np.stack([fetch(0, i) for i in range(7)])
    if mode == "legacy":
        drift = np.zeros((3, *h0.shape))
    else:
        drift = np.stack([fetch(g, 0)-base[0] for g in range(3)])
    z = base[None]+drift[:, None]
    scale = .10*float(np.median(loss(h0+(z-base[0]), goal)))
    error = np.zeros((3, 7))
    if mode in ("all", "phase"):
        for g in (1, 2):
            for i in range(1, 7):
                z[g, i] = fetch(g, i)
    else:
        error[1:, 1:] = scale
    steps = []
    for iteration in range(5):
        y = h0+(z-base[0])
        table = loss(append_phase(y), goal)
        risk = score(table, mode)
        j = min(range(1, 7), key=lambda i: (risk[i], i))
        if mode not in ("screen", "adaptive"):
            break
        width = append_phase(error)
        lower, upper = regret_limits(np.maximum(0., table-width), table+width)
        active = [i for i in range(1, 7) if lower[i] <= min(upper[1:])]
        step = dict(proposal=j, lower=lower, upper=upper, active=active)
        steps.append(step)
        if len(active) == 1 or iteration == 4:
            break
        unresolved = [i for i in range(1, 7) if max(error[:, i]) > 0.]
        options = [i for i in active if i in unresolved] or unresolved
        if not options:
            break
        i = min(options, key=lambda k: (risk[k], k))
        g = max((g for g in (1, 2) if error[g, i] > 0.),
                key=lambda g: (table[g, i]-min(table[g])+scale*W[g], -g))
        z[g, i] = fetch(g, i)
        error[g, i] = 0.
        step["request"] = [g, i]
    return z, dict(proposal=j, scale=scale, forecast=table, remaining=error, screen=steps)


def update(h0, trial, z, j, mode, goal):
    y = h0+(z-z[0, 0])
    y[:, j] = trial+(z[:, j]-z[0, j])
    table = loss(append_phase(y), goal)
    risk = score(table, mode)
    return (j if risk[j] <= risk[0] else 0), y, table


def adaptive(y, goal, j, scale, request):
    """Recompute two-layout box risks from scratch after each discrete correction."""
    pair = y[:, [0, j]].copy()
    error = np.full((3, 2), scale)
    error[0] = 0.
    history, available = [], [1, 2]
    while True:
        widths = append_phase(error)
        table = loss(append_phase(pair), goal)
        lo, hi = np.maximum(0., table-widths), table+widths
        # The trial wins when max(delta) + min(delta) <= 0.
        delta_min, delta_max = lo[:, 1]-hi[:, 0], hi[:, 1]-lo[:, 0]
        limits = [float(min(d)+max(d)) for d in (delta_min, delta_max)]
        risks = [max(0., max(hi[:, i]-lo[:, 1-i])) for i in (0, 1)]
        finished = bool(limits[1] < 0. or limits[0] > 0.)
        step = dict(values=table, widths=widths, limits=limits, upper=risks, resolved=finished)
        history.append(step)
        if finished or not available:
            break
        g = max(available, key=lambda t: (abs(table[t, 1]-table[t, 0])+scale*W[t], t))
        available.remove(g)
        step["request"] = g
        for k, i in enumerate((0, j)):
            pair[g, k], radii = request(g, i)
            error[g, k] = np.hypot(*radii)
    return (j if risks[1] <= risks[0] else 0), history, available, pair, error


def check_measurement(y, goal, met):
    close(y[-2:], met["C"])
    close([opnorm(y[:-2]), opnorm(y[-2:]-goal), loss(y, goal)], [met[k] for k in ("E", "J", "L")])


def magnitude(delta):
    return np.hypot(opnorm(delta[..., :-2, :]), opnorm(delta[..., -2:, :]))


def records(table, *indices):
    with (DATA/f"limit_{table}.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    items = {tuple(r[k] for k in indices): r for r in rows}
    if len(items) != len(rows):
        raise AssertionError(f"Duplicate rows in {table}")
    return items


class ArchiveReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))
        cls.cases = cls.report["cases"]
        # Missing archives are errors. No dependency on an intermediate work directory.
        for name in ("layouts", "ports", "mac", "upgrades"):
            with np.load(DATA/f"limit_{name}.npz", allow_pickle=False) as f:
                setattr(cls, name, dict(f))

    def test_reference_and_geometry(self):
        self.assertEqual(self.report["V6"], "38a13bf75838086cfc32d3edddf1dfb49212e1e2")
        self.assertEqual(self.report["mesh"], list(MESHES))
        self.assertEqual(set(self.cases), set(ARMS))
        self.assertEqual(set(self.report["backgrounds"]), {"20", "25", "30", "33", "35", "40"})
        close(self.report["ref"], REF)
        close(self.report["weights"], W)
        self.assertTrue((W > 0.).all())
        close([W.sum(), W@K], [1., REF])
        close([self.report["backgrounds"][str(m)]["periodic"] for m in MESHES], K)
        for bg in self.report["backgrounds"].values():
            self.assertGreater(bg["speed"], 0.)
            self.assertGreater(bg["periodic"], 0.)
            self.assertGreaterEqual(min(bg["ties"]), 0)
        db = self.layouts
        assert_array_equal(db["ids"], np.unique(np.concatenate([db[k].ravel() for k in ARMS])))
        for name, rec in self.cases.items():
            with self.subTest(arm=name):
                dev = name.rsplit("_", 1)[0]
                close(rec["goal"], target(dev))
                _, shell, outer = masks(dev)
                assert_array_equal(db[name+"_shell"], shell)
                keys = geometry(db, name)
                self.assertEqual(keys, rec["keys"])
                self.assertEqual(len(set(keys)), len(keys))
                self.assertEqual(set(rec["stages"]), set(STAGES))
                seen = set()
                for stage in STAGES:
                    group = rec["stages"][stage]
                    index = group["index"]
                    self.assertEqual(index[0], 0)
                    self.assertEqual(len(set(index)), 7)
                    seen.update(index)
                    self.assertEqual([keys[i] for i in index], [r["key"] for r in group["search"]["rows"]])
                    self.assertEqual(db[f"{stage}_{name}_D"].shape, (7, 2*outer.sum()+2, 2))
                self.assertEqual(seen, set(range(len(keys))))
                self.assertEqual(rec["stages"]["plain"]["index"], list(range(7)))

    def test_generation(self):
        for name, rec in self.cases.items():
            dev, bc = name.rsplit("_", 1)
            goal = np.array(rec["goal"])
            h0 = self.mac[name+"_20"][0]
            z0 = np.stack([self.ports[f"{name}_{m}"][0] for m in MESHES])
            drift = append_phase(z0-z0[0])
            plain = rec["stages"]["plain"]["search"]
            for stage, group in rec["stages"].items():
                with self.subTest(arm=name, stage=stage):
                    s = group["search"]
                    self.assertEqual((s["device"], s["matched"]), (dev, bc == "matched"))
                    self.assertEqual(s["generation"]["stage"], stage)
                    self.assertEqual(s["anchor"]["key"], rec["keys"][0])
                    check_measurement(h0, goal, s["anchor"])
                    runs = s["runs"]
                    self.assertEqual([(q["stage"], q["seed"], len(q["trace"])) for q in runs],
                                     [(a, b, n) for a, n in enumerate((56, 40)) for b in range(3)])
                    self.assertEqual(len({tuple(q["start"]) for q in runs[:3]}), 3)
                    self.assertEqual(s["unique"], sum(q["solves"] for q in runs))
                    free = self.cases[dev+"_free"]["stages"][stage]["search"]
                    for n, run in enumerate(runs):
                        assert_array_equal(run["start"], plain["runs"][n]["start"])
                        if n < 3:
                            self.assertEqual(run["trace"], plain["runs"][n]["trace"])
                            assert_array_equal(np.array(run["start"])[s["active"]],
                                               np.array(free["runs"][n]["start"])[s["active"]])
                    rows = s["rows"]
                    self.assertEqual(rows[0]["role"], "anchor")
                    self.assertEqual([(x["role"], x["seed"]) for x in rows[1:]],
                                     [(role, i) for role in ("best", "diverse") for i in range(3)])
                    assert_array_equal(rows[0]["x"], runs[3+rows[0]["seed"]]["start"])
                    for i, row in enumerate(rows):
                        tr = runs[row["seed"]+(3 if i else 0)]["trace"]
                        self.assertIn(row["loss"], tr)
                        self.assertTrue(row["clearance"]["pass_8um"])
                        self.assertEqual(row["clearance"]["n_pts"], 320)
                        self.assertGreaterEqual(row["clearance"]["min_gap_um"], 8.-1.e-4)
                        self.assertGreaterEqual(row["thickness"], 8.-1.e-4)
                        cert = row["certificate"]
                        close(cert["sample_min"]-cert["interpolation_bound"], cert["lower_bound"])
                        self.assertGreater(cert["lower_bound"], .08)
                    darcy = self.layouts[f"{stage}_{name}_D"]
                    first = darcy[0].copy()
                    first[:-2] *= 1.02
                    close(row_loss := rows[0]["loss"], loss(first, goal))
                    self.assertEqual(row_loss, plain["rows"][0]["loss"])
                    calibrated = darcy+(h0-darcy[0])
                    if stage == "early":
                        # Only the selected anchor among the three first-stage Darcy
                        # finalists is archived. The remaining minima are frozen inputs.
                        bench = np.asarray(s["generation"]["benchmarks"])
                        self.assertEqual(bench.shape, (4,))
                        costs = loss(calibrated[None]+drift[:, None], goal)
                        self.assertTrue(np.all(bench <= costs[:, 0]+2.e-11))
                        costs = (costs-bench[:, None]).max(axis=0)
                    else:
                        self.assertNotIn("benchmarks", s["generation"])
                        costs = loss(calibrated, goal)
                    close(costs[0], runs[3+rows[0]["seed"]]["trace"][0])
                    close(costs[1:], [r["loss"] for r in rows[1:]])

    def check_steps(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual(set(a), set(b))
            for k, v in b.items():
                if k in ("request", "proposal", "active", "resolved"):
                    self.assertEqual(a[k], v)
                else:
                    close(a[k], v)

    def test_two_query_replay(self):
        for name, rec in self.cases.items():
            goal = np.array(rec["goal"])
            h0 = self.mac[name+"_20"][0]
            for stage, group in rec["stages"].items():
                ix = group["index"]
                keys = [rec["keys"][i] for i in ix]
                self.assertEqual(set(group["methods"]), set(MODES))
                for mode, e in group["methods"].items():
                    with self.subTest(arm=name, stage=stage, mode=mode):
                        calls = {}

                        def fetch(g, i):
                            m = MESHES[g]
                            for k in (keys[i], BG):
                                calls[m, k] = None
                            return self.ports[f"{name}_{m}"][ix[i]]

                        if stage == "early":
                            for g in range(3):
                                fetch(g, 0)
                        z, expected = predict(h0, goal, fetch, mode)
                        lock = e["lock"]
                        self.assertEqual(set(lock), set(expected) | {"stage", "mode", "keys", "digest"})
                        self.assertEqual((lock["stage"], lock["mode"], lock["keys"]), (stage, mode, keys))
                        self.assertEqual(lock["digest"], digest(h0, goal, z))
                        for k in ("forecast", "remaining", "scale"):
                            close(lock[k], expected[k])
                        self.check_steps(lock["screen"], expected["screen"])
                        self.assertEqual([(c["mesh"], c["key"]) for c in e["calls"]], list(calls))
                        self.assertTrue(all(c["order"] == 6 for c in e["calls"]))
                        n = {"legacy": 8 if stage == "plain" else 12,
                             "shared": 12, "all": 24, "phase": 24}.get(
                                 mode, 12+sum("request" in s for s in expected["screen"]))
                        self.assertEqual(len(calls), n)
                        self.assertLessEqual(len(expected["screen"]), 5)
                        j = expected["proposal"]
                        self.assertEqual((e["proposal"], lock["proposal"]), (j, j))
                        self.assertEqual(e["queries"], [[20, 0], [20, j]])
                        # The challenger is read only after reproducing the lock.
                        trial = self.mac[name+"_20"][ix[j]]
                        self.assertEqual(e["trial_digest"], digest(trial))
                        self.assertEqual((e["trial"]["mesh"], e["trial"]["key"]), (20, keys[j]))
                        check_measurement(trial, goal, e["trial"])
                        winner, y, post = update(h0, trial, z, j, mode, goal)
                        close(e["post"], post)
                        if mode == "adaptive":
                            lifted = []

                            def request(g, i):
                                k = f"{MESHES[g]}_{ix[i]}"
                                meta = rec["lifts"][k]
                                lifted.append(dict(g=g, i=i, radii=meta["radii"], info=meta["info"]))
                                return self.upgrades[name+"_"+k], meta["radii"]

                            winner, history, remaining, pair, error = adaptive(
                                y, goal, j, expected["scale"], request)
                            self.check_steps(e["history"], history)
                            self.assertEqual(e["untouched"], remaining)
                            self.assertEqual(e["lifted"], lifted)
                            self.assertEqual(len(lifted), 2*(2-len(remaining)))
                            close(self.upgrades[f"{stage}_{name}_pair"], pair)
                            close(self.upgrades[f"{stage}_{name}_error"], error)
                        else:
                            self.assertFalse({"lifted", "history", "untouched"} & set(e))
                        self.assertEqual((e["selected"], e["key"]), (winner, keys[winner]))

    def test_audit_scope(self):
        self.assertEqual(set(self.mac), {f"{a}_{m}" for a in ARMS for m in (*MESHES, 33, 35, 40)})
        self.assertEqual(set(self.ports), {f"{a}_{m}" for a in ARMS for m in MESHES})
        for name, rec in self.cases.items():
            with self.subTest(arm=name):
                goal, keys = np.array(rec["goal"]), rec["keys"]
                n = int(masks(name.rsplit("_", 1)[0])[2].sum())*2+2
                winners = {g["index"][e["selected"]] for g in rec["stages"].values()
                           for e in g["methods"].values()}
                use = {m: list(range(len(keys))) for m in MESHES}
                winners.update(g["index"][g["methods"]["screen"]["proposal"]] for g in rec["stages"].values())
                use.update({33: [0], 35: sorted(winners | {0}), 40: [0]})
                self.assertEqual(set(rec["metrics"]), set(map(str, use)))
                for m, indices in use.items():
                    h = self.mac[f"{name}_{m}"]
                    self.assertEqual(h.shape, (len(indices), n, 2))
                    self.assertTrue(np.isfinite(h).all())
                    rows = rec["metrics"][str(m)]
                    self.assertEqual([r["i"] for r in rows], indices)
                    for row, value in zip(rows, h, strict=True):
                        self.assertEqual((row["mesh"], row["key"]), (m, keys[row["i"]]))
                        self.assertGreaterEqual(min(row["ties"]), 0)
                        self.assertLess(row["res"], 1.e-7)
                        check_measurement(value, goal, row)
                    if m in MESHES:
                        z = self.ports[f"{name}_{m}"]
                        self.assertEqual(z.shape, h.shape)
                        self.assertTrue(np.isfinite(z).all())
                self.assertEqual([(c["mesh"], c["key"]) for c in rec["ports"]],
                                 [(m, k) for m in MESHES for k in [keys[0], BG, *keys[1:]]])

    def test_union_regret_decomposition(self):
        results = json.loads((DATA/"limit_statistics.json").read_text(encoding="utf8"))
        self.assertEqual(set(results["cases"]), set(ARMS))
        panel = records("panel", "arm", "mesh", "i")
        decisions = records("decisions", "arm", "stage", "method", "mesh")
        for name, rec in self.cases.items():
            with self.subTest(arm=name):
                goal = np.array(rec["goal"])
                h = append_phase(np.stack([self.mac[f"{name}_{m}"] for m in MESHES]))
                table = loss(h, goal)
                r, r4 = score(table, "all"), score(table, "phase")
                report = results["cases"][name]
                self.assertEqual((report["count"], report["oracle"]), (len(r), int(np.argmin(r))))
                close([report["R_star"], report["R4_star"]], [min(r), min(r4)])
                for g, m in enumerate(MESHES):
                    for i, k in enumerate(rec["keys"]):
                        row = panel.pop((name, str(m), str(i)))
                        self.assertEqual(row["key"], k)
                        close([float(row[x]) for x in ("R", "R4", "proxy", "L")],
                              [r[i], r4[i], table[3, i], table[g, i]])
                for stage, obj in rec["stages"].items():
                    ix = obj["index"]
                    best = min(r[ix])
                    report_stage = report["stages"][stage]
                    close([report_stage["best"], report_stage["floor"]], [best, best-min(r)])
                    for mode, e in obj["methods"].items():
                        w, j = ix[e["selected"]], ix[e["proposal"]]
                        info = report_stage["methods"][mode]
                        self.assertEqual((info["selected"], info["proposal"]), (w, j))
                        close([info[x] for x in ("R", "R4", "mean", "worst", "proxy")],
                              [r[w], r4[w], table[:3, w].mean(), max(table[:3, w]), table[3, w]])
                        close([info["floor"], info["selection"], info["excess"]],
                              [best-min(r), r[w]-best, r[w]-min(r)])
                        close(info["excess"], info["floor"]+info["selection"])
                        self.assertEqual(info["ports"], len(e["calls"]))
                        close(info["port_sec"], sum(a["sec"] for a in e["calls"]))
                        unique = {(p["mesh"], p["key"]): p["sec"]
                                  for x in e.get("lifted", []) for p in x["info"]}
                        self.assertEqual(info["lift_calls"], len(unique))
                        close(info["lift_sec"], sum(unique.values()))
                        for m in (*MESHES, 35):
                            row = decisions.pop((name, stage, mode, str(m)))
                            self.assertEqual((int(row["selected"]), int(row["proposal"]), row["key"]),
                                             (w, j, rec["keys"][w]))
                            truth = next(a for a in rec["metrics"][str(m)] if a["i"] == w)
                            close([float(row[x]) for x in ("L", "E", "J", "excess")],
                                  [truth["L"], truth["E"], truth["J"], r[w]-min(r)])
                            close(info[f"L{m}"], truth["L"])
                    self.check_pair(rec, name, stage, report_stage["pair"], h)
        self.assertFalse(panel)
        self.assertFalse(decisions)
        for stage in STAGES:
            for mode in MODES:
                group = results["summary"]["methods"][stage+"_"+mode]
                for k, v in group.items():
                    close(v, np.mean([x["stages"][stage]["methods"][mode][k]
                                      for x in results["cases"].values()]))

    def check_pair(self, rec, name, stage, diagnostics, h):
        obj = rec["stages"][stage]
        entry = obj["methods"]["adaptive"]
        j = obj["index"][entry["proposal"]]
        pair = append_phase(self.upgrades[f"{stage}_{name}_pair"])
        error = append_phase(self.upgrades[f"{stage}_{name}_error"])
        exact = h[:, [0, j]]
        goal = np.array(rec["goal"])
        table = loss(exact, goal)
        d = table[:, 1]-table[:, 0]
        sign = max(d)+min(d)
        lo, hi = entry["history"][-1]["limits"]
        covered = bool(np.all(magnitude(pair-exact) <= error+1.e-11))
        correct = (entry["selected"] != 0) == (sign <= 0.)
        resolved = entry["history"][-1]["resolved"]
        close([diagnostics["sign"], diagnostics["width"]], [sign, hi-lo])
        for key, v in dict(resolved=resolved, correct=correct, false=resolved and not correct,
                           field_cover=covered, sign_cover=lo-1.e-11 <= sign <= hi+1.e-11,
                           steps=len(entry["lifted"])//2).items():
            self.assertEqual(diagnostics[key], int(v))
        # Untouched grids carry empirical widths. Only fully upgraded, unaltered
        # pairs have energy-based radii on both fine grids and their convex proxy.
        if not entry["untouched"] and not any(p["altered_cells"] for a in entry["lifted"]
                                              for p in a["info"]):
            self.assertTrue(covered)
            self.assertTrue(lo-1.e-11 <= sign <= hi+1.e-11)
            if resolved:
                self.assertTrue(correct)

    def test_energy_applicability(self):
        rows = records("bounds", "arm", "mesh", "i")
        saved = {f"{s}_{a}_{k}" for a in ARMS for s in STAGES for k in ("pair", "error")}
        for name, rec in self.cases.items():
            use = {(25, 0), (30, 0)}
            for obj in rec["stages"].values():
                use.update((MESHES[x["g"]], obj["index"][x["i"]])
                           for x in obj["methods"]["adaptive"]["lifted"])
            self.assertEqual(set(rec["lifts"]), {f"{m}_{i}" for m, i in use})
            for m, i in use:
                with self.subTest(arm=name, mesh=m, index=i):
                    tag = f"{m}_{i}"
                    saved.add(name+"_"+tag)
                    item = rec["lifts"][tag]
                    self.assertEqual((item["i"], item["mesh"]), (i, m))
                    for p, k in zip(item["info"], (rec["keys"][i], BG), strict=True):
                        self.assertEqual((p["key"], p["mesh"], p["steps"]), (k, m, 6))
                        self.assertEqual((p["size_retained"], p["size_missing"]),
                                         (63802, 4*50*51*(m-6)))
                        self.assertGreater(p["alpha"], 0.)
                        self.assertLess(p["inverse_residual"], 1.)
                        self.assertLess(p["rel_res"], 1.e-7)
                        for k in ("energy_upper", "coarse_energy_upper", "local_pad",
                                  "altered_cells", "sealed_pressure_points"):
                            self.assertTrue(np.isfinite(p[k]) and p[k] >= 0.)
                    eps = np.array(item["radii"])
                    self.assertTrue(np.all((eps >= 0.) & np.isfinite(eps)))
                    truth = self.mac[f"{name}_{m}"][i]
                    estimate = self.upgrades[name+"_"+tag]
                    diff = estimate-truth
                    actual = np.array([opnorm(diff[:-2]), opnorm(diff[-2:])])
                    row = rows.pop((name, str(m), str(i)))
                    close([float(row[k]) for k in ("outer", "core", "E_bound", "J_bound",
                                                   "error", "radius")],
                          [*actual, *eps, np.hypot(*actual), np.hypot(*eps)])
                    self.assertEqual(int(row["covered"]), int(np.all(actual <= eps)))
                    self.assertEqual(int(row["clipped"]), item["info"][0]["altered_cells"])
                    # A clipped local problem controls its own geometry only.
                    if not any(p["altered_cells"] for p in item["info"]):
                        self.assertTrue(np.all(actual <= eps+1.e-11))
                        goal = np.array(rec["goal"])
                        self.assertLessEqual(abs(loss(estimate, goal)-loss(truth, goal)),
                                             np.hypot(*eps)+1.e-11)
        self.assertFalse(rows)
        self.assertEqual(saved, set(self.upgrades))

    def test_transfer_and_projections(self):
        rows = records("transfer", "arm", "mesh", "i", "method")
        proxies = records("projections", "arm", "i")
        h = 1./np.array(MESHES)

        def weights(x, at):
            # Two moment constraints, least Euclidean norm.
            return np.linalg.lstsq(np.stack((np.ones(3), x)), [1., at], rcond=None)[0]

        for name, rec in self.cases.items():
            goal = np.array(rec["goal"])
            panel = np.stack([self.mac[f"{name}_{m}"] for m in MESHES])
            for m in (33, 35, 40, None):
                # Only finite held-out meshes have observed target fields.
                q = self.report["backgrounds"][str(m)]["periodic"] if m else REF
                x = 1./m if m else 0.
                w = dict(carry=np.array([0., 0., 1.]), average=np.ones(3)/3,
                         linear=weights(h, x), quadratic=weights(h*h, x*x),
                         cell=weights(K, q), joint=np.linalg.solve(np.stack((np.ones(3), K, h)),
                                                                   [1., q, x]))
                if m is None:
                    w["refined"] = weights(K, .008623608013611634)
                y = {k: np.einsum("g,gnij->nij", v, panel) for k, v in w.items()}
                predicted = {k: loss(z, goal) for k, z in y.items()}
                if m is None:
                    for i, key_ in enumerate(rec["keys"]):
                        row = proxies.pop((name, str(i)))
                        self.assertEqual(row["key"], key_)
                        close([float(row[k]) for k in w], [predicted[k][i] for k in w])
                        close(float(row["ref_sensitivity"]), magnitude(y["refined"][i]-y["cell"][i]))
                    continue
                for a, label in enumerate(rec["metrics"][str(m)]):
                    i = label["i"]
                    truth = self.mac[f"{name}_{m}"][a]
                    for k in w:
                        row = rows.pop((name, str(m), str(i), k))
                        p = predicted[k][i]
                        err = magnitude(y[k][i]-truth)
                        close([float(row[f]) for f in ("predicted", "actual", "abs_L", "field")],
                              [p, label["L"], abs(p-label["L"]), err])
                        self.assertLessEqual(abs(p-label["L"]), err+1.e-11)
        self.assertFalse(rows)
        self.assertFalse(proxies)


if __name__ == "__main__":
    unittest.main()
