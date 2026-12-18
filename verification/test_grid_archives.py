"""Independent, solver-free replay of the frozen two-query grid experiment."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.geometry import device_region_masks, unit_centroids_mm


DATA = Path(__file__).resolve().parent/"data"
V6 = "38a13bf75838086cfc32d3edddf1dfb49212e1e2"
ARMS = tuple(f"{shape}_{kind}_{bc}" for shape in ("circ", "comp")
             for kind in ("cloak", "conc", "rot") for bc in ("free", "matched"))
GRIDS = (20, 25, 30)
POLICIES = ("legacy", "fine", "mean", "worst", "robust")
DRIFT = ("trace", "common")
DECISIONS = (*POLICIES, *DRIFT, "local")
SCORES = ("E", "J", "L", "cv", "Ep_worst_mPa", "polar_iso_gain", "polar_rot_deg", "res", "ndof")


def read(stem):
    return json.loads((DATA/(stem+".json")).read_text(encoding="utf8"))


def arrays(stem):
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as f:
        return dict(f)


def table(stem, columns):
    with (DATA/(stem+".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(row[k] for k in columns): row for row in rows}
    if len(indexed) != len(rows):
        raise AssertionError("duplicate CSV identifier in "+stem)
    return indexed


def close(actual, expected):
    assert_allclose(actual, expected, atol=2.e-11, rtol=1.e-10, equal_nan=False)


def digest(*values):
    return hashlib.sha256(b"".join(np.asarray(v, dtype="<f8").tobytes() for v in values)).hexdigest()


def geometry_keys(db, name):
    shell = db[name+"_shell"]
    assert_array_equal(shell, device_region_masks(*unit_centroids_mm(), name.rsplit("_", 1)[0])[1])
    assert_array_equal(db[name].shape, (7, shell.sum()))
    keys = []
    for rows in db[name]:
        where = np.searchsorted(db["ids"], rows)
        assert_array_equal(db["ids"][where], rows)
        sid = np.zeros((50, 50), dtype="<i4")
        params = np.zeros((50, 50, 9), dtype="<f8")
        params[..., :2] = .56
        sid[shell] = db["shape_id"][where]
        params[shell] = db["params"][where]
        keys.append(hashlib.sha256(sid.tobytes()+params.tobytes()).hexdigest())
    return keys


def target(name):
    if "_cloak_" in name:
        return np.eye(2)/np.e
    if "_conc_" in name:
        return np.eye(2)*(1.5 if name.startswith("circ") else np.exp(.5))
    t = np.deg2rad(60. if name.startswith("circ") else 22.5)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def norm(z):
    return np.linalg.svd(z, compute_uv=False)[..., 0]


def metrics(y, goal):
    """Two separate worst directions. Leading axes can index grids and candidates."""
    e = norm(y[..., :-2, :])
    j = norm(y[..., -2:, :]-goal)
    return np.stack([e, j, np.hypot(e, j)], axis=-1)


def check_metrics(y, goal, stored):
    close(metrics(y, goal), [stored[k] for k in ("E", "J", "L")])
    close(y[-2:], stored["C"])


def score(loss, method="robust"):
    # Include the anchor in all grid minima, including after updating the trial.
    if method == "legacy":
        return loss[0]
    if method == "fine":
        return loss[-1]
    if method == "mean":
        return loss.mean(axis=0)
    if method == "worst":
        return loss.max(axis=0)
    if method != "robust":
        raise ValueError(method)
    return np.array([max(row[j]-min(row) for row in loss) for j in range(7)])


def replay(y, z, goal, method, observe):
    """Read just the proposed M20 column. All other candidates stay predicted."""
    pre = metrics(y, goal)[..., 2]
    prior = score(pre, method)
    j = min(range(1, 7), key=lambda k: (prior[k], k))
    trial = observe(j)
    post = pre.copy()
    post[:, j] = metrics(trial+(z[:, j]-z[0, j]), goal)[:, 2]
    risk = score(post, method)
    i = j if risk[j] <= risk[0] else 0
    return dict(proposal=j, selected=i, predicted=post[:, i], updated=post[:, j], scores=risk,
                trial_digest=digest(trial), queries=[[20, 0], [20, j]])


class FrozenMenuTests(unittest.TestCase):
    def test_legacy_menu_geometry_seeds_and_budget(self):
        old = read("band_extra_results")
        audit = read("band_extra_audit")["cases"]
        db = arrays("band_extra_layouts")
        retained = arrays("band_extra_fields")
        mac = arrays("band_extra_audit")
        self.assertEqual((old["V6"], old["order"], old["mesh"]), (V6, 6, 20))
        self.assertEqual((old["seeds"], old["budget"]), ([0, 1, 2], [56, 40]))
        self.assertEqual(set(old["cases"]), set(ARMS))
        self.assertEqual(set(audit), set(ARMS))
        for name in ARMS:
            with self.subTest(arm=name):
                case = old["cases"][name]
                search, validation = case["search"], case["validation"]
                dev, bc = name.rsplit("_", 1)
                self.assertEqual((search["device"], search["matched"]), (dev, bc == "matched"))
                runs = search["runs"]
                self.assertEqual([(r["stage"], r["seed"], len(r["trace"])) for r in runs],
                                 [(s, i, n) for s, n in enumerate((56, 40)) for i in range(3)])
                self.assertEqual(len({tuple(r["start"]) for r in runs[:3]}), 3)
                other = old["cases"][dev+"_free"]["search"]["runs"]
                for run, base in zip(runs[:3], other[:3], strict=True):
                    active = search["active"]
                    assert_array_equal(np.array(run["start"])[active], np.array(base["start"])[active])
                rows = search["rows"]
                self.assertEqual(rows[0]["role"], "anchor")
                self.assertEqual([(r["role"], r["seed"]) for r in rows[1:]],
                                 [(role, i) for role in ("best", "diverse") for i in range(3)])
                keys = geometry_keys(db, name)
                self.assertEqual(len(set(keys)), 7)
                self.assertEqual(keys, [r["key"] for r in rows])
                self.assertEqual(keys, audit[name]["keys"])
                self.assertEqual(audit[name]["sha256"], validation["sha256"])
                self.assertEqual(case["decision"]["sha256"], validation["sha256"])
                self.assertEqual(validation["key"], keys[validation["selected"]])
                h = mac[name+"_H"]
                goal = retained[name+"_goal"]
                close(goal, target(name))
                assert_array_equal(retained[name+"_anchor"], h[0])
                assert_array_equal(retained[name+"_trial"], h[validation["proposal"]])
                for u, met in zip(h, audit[name]["M20"], strict=True):
                    check_metrics(u, goal, met)
                check_metrics(h[validation["selected"]], goal, validation["M20"])


class GridArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = read("band_extra_results")["cases"]
        cls.audit = read("band_extra_audit")["cases"]
        cls.retained = arrays("band_extra_fields")
        cls.mac = arrays("band_extra_audit")
        cls.panel = read("grid_results")
        cls.responses = arrays("grid_responses")
        cls.trials = arrays("grid_trials")
        cls.layouts = arrays("band_extra_layouts")

    @classmethod
    def fields(cls, name):
        r = cls.responses
        h = np.stack([cls.mac[name+"_H"], r[name+"_H25"], r[name+"_H30"]])
        goal = cls.retained[name+"_goal"]
        z = r[name+"_Z"]
        drift = z[:, 0]-z[0, 0]
        scalar = np.zeros_like(drift)
        for m, shift in enumerate(drift):
            scalar[m, -2:] = np.eye(2)*np.trace(shift[-2:])/2
        ops = dict(world=z, local=np.concatenate((z[:1], r[name+"_local"])),
                   common=z[:1]+drift[:, None], trace=z[:1]+scalar[:, None])
        forecasts = {k: h[0, 0]+(v-v[0, 0]) for k, v in ops.items()}
        forecasts.update(raw=z, carry=np.broadcast_to(forecasts["world"][:1], z.shape))
        return h, goal, ops, forecasts

    def test_candidate_and_audit_binding(self):
        self.assertEqual((self.panel["V6"], self.panel["order"], self.panel["grids"]),
                         (V6, 6, list(GRIDS)))
        self.assertEqual(set(self.panel["cases"]), set(ARMS))
        self.assertEqual(set(self.responses),
                         {n+s for n in ARMS for s in ("_Z", "_local", "_H25", "_H30")})
        for name in ARMS:
            with self.subTest(arm=name):
                rec = self.panel["cases"][name]
                keys = geometry_keys(self.layouts, name)
                self.assertEqual(rec["keys"], keys)
                self.assertEqual(rec["original"], self.old[name]["validation"]["selected"])
                h, goal, ops, _ = self.fields(name)
                self.assertEqual(h.shape[:2], (3, 7))
                self.assertEqual(h.shape[-1], 2)
                self.assertTrue(np.isfinite(h).all())
                assert_allclose(ops["world"][0], self.retained[name+"_Z6"], atol=1.e-9, rtol=1.e-6)
                self.assertEqual(set(rec["validation"]), {"25", "30"})
                for g, m in enumerate(GRIDS[1:], 1):
                    samples = rec["validation"][str(m)]
                    self.assertEqual([r["key"] for r in samples], keys)
                    for y, sample in zip(h[g], samples, strict=True):
                        self.assertEqual(sample["mesh"], m)
                        check_metrics(y, goal, sample["metrics"])
                    assert_allclose(h[g, rec["original"]], self.retained[f"{name}_M{m}"],
                                    atol=1.e-10, rtol=1.e-7)
                for mode in ("world", "local"):
                    operators = rec["modes"][mode]["operators"]
                    self.assertEqual([op["mesh"] for op in operators],
                                     list(GRIDS if mode == "world" else GRIDS[1:]))
                    for op in operators:
                        m = op["mesh"]
                        self.assertEqual((op["V6"], op["r"], op["aligned"]),
                                         (V6, 6, mode == "world" and m != 20))
                        self.assertEqual(len(op["diagnostics"]), 8)
                        self.assertEqual(op["keys"], keys)
                        self.assertEqual(op["digest"], digest(ops[mode][GRIDS.index(m)]))

    def test_two_query_decisions_from_frozen_forecasts(self):
        used = set()
        for name in ARMS:
            rec = self.panel["cases"][name]
            h, goal, ops, forecasts = self.fields(name)
            self.assertEqual(set(rec["modes"]), {"world", "local"})
            self.assertEqual(set(rec["drift"]), set(DRIFT))
            for mode, z in ops.items():
                source = rec["drift" if mode in DRIFT else "modes"][mode]
                lock = source["lock"]
                self.assertEqual((source["name"], source["world_fine"]), (name, mode != "local"))
                self.assertEqual(z.shape, h.shape)
                self.assertEqual(lock["keys"], rec["keys"])
                self.assertEqual(lock["digest"], digest(z, h[0, 0], goal))
                close(lock["loss"], metrics(forecasts[mode], goal)[..., 2])
                policies = ("robust",) if mode in DRIFT else POLICIES
                self.assertEqual(set(source["methods"]), set(policies))
                self.assertEqual(set(lock["proposals"]), set(policies))
                for method in policies:
                    with self.subTest(arm=name, mode=mode, policy=method):
                        entry = source["methods"][method]
                        def observed(j):
                            key = f"{name}_{j}"
                            used.add(key)
                            trial = self.trials[key]
                            assert_allclose(trial, h[0, j], atol=1.e-10, rtol=1.e-7)
                            return trial
                        result = replay(forecasts[mode], z, goal, method, observed)
                        for k in ("proposal", "selected", "queries", "trial_digest"):
                            self.assertEqual(entry[k], result[k], k)
                        for k in ("scores", "predicted", "updated"):
                            close(entry[k], result[k])
                        self.assertEqual(lock["proposals"][method], result["proposal"])
                        self.assertEqual(entry["key"], rec["keys"][result["selected"]])
                        if method == "legacy":
                            self.assertEqual(result["selected"], rec["original"])
                            self.assertEqual(result["proposal"], self.old[name]["validation"]["proposal"])
        self.assertEqual(used, set(self.trials))

    def test_holdout_only_has_two_world_policy_winners(self):
        data, obs = read("grid_holdout"), arrays("grid_holdout")
        self.assertEqual(data["mesh"], 35)
        self.assertEqual(set(data["cases"]), set(ARMS))
        expected = set()
        for name, row in data["cases"].items():
            self.assertEqual(set(row), {"legacy", "robust"})
            rec = self.panel["cases"][name]
            for method, sample in row.items():
                decision = rec["modes"]["world"]["methods"][method]
                i = decision["selected"]
                self.assertEqual((sample["index"], sample["key"], sample["mesh"]), (i, rec["keys"][i], 35))
                label = f"{name}_{i}"
                expected.add(label)
                self.assertEqual(obs[label].shape, self.retained[name+"_anchor"].shape)
                check_metrics(obs[label], self.retained[name+"_goal"], sample["metrics"])
        self.assertEqual(data["count"], len(expected))
        self.assertEqual(set(obs), expected)

    def test_historical_forecasts_and_geometry(self):
        source = read("band_fixed_results")["cases"]
        result = read("grid_controls")
        rules = result["rules"]
        self.assertEqual(rules, ["center", "average", "band", "conserve"])
        self.assertEqual(result["meshes"], list(GRIDS))
        self.assertEqual(set(result["cases"]), set(source))
        z = arrays("grid_controls")
        with np.load(DATA/"port_mfdco_fields.npz") as base:
            for name, row in result["cases"].items():
                case = source[name]
                self.assertEqual(row["keys"], [case[k]["key"] for k in rules])
                close(row["truth"], [[case[k][f"M{m}"]["L"] for k in rules] for m in GRIDS])
                h0 = base[name+"_H"][case["index"]]
                for mode in ("local", "world"):
                    op = z[name+"_"+mode]
                    close(row[mode], metrics(h0+(op-op[0, 0]), target(name))[..., 2])
                close(z[name+"_world"][0], z[name+"_local"][0])

    def test_live_search_fixture(self):
        proof = read("grid_live")
        arm = proof["arm"]
        self.assertEqual(arm, "comp_cloak_free")
        rec = self.panel["cases"][arm]["modes"]["world"]
        self.assertEqual(proof["keys"], rec["lock"]["keys"])
        self.assertEqual(proof["starts"], [dict(stage=s, seed=i, calls=n)
                                           for s, n in enumerate((56, 40)) for i in range(3)])
        self.assertLessEqual(proof["max_loss_change"], 1.e-8)
        for key in ("proposal", "selected", "queries", "key"):
            self.assertEqual(proof["decision"][key], rec["methods"]["robust"][key])
        for key in ("scores", "predicted", "updated"):
            assert_allclose(proof["decision"][key], rec["methods"]["robust"][key],
                            atol=1.e-10, rtol=1.e-7)

    def test_winners_clearance(self):
        gaps = read("grid_clearance")
        self.assertEqual(set(gaps), set(arrays("grid_holdout")))
        for label, check in gaps.items():
            arm, i = label.rsplit("_", 1)
            row = self.old[arm]["search"]["rows"][int(i)]
            self.assertEqual(check["key"], row["key"])
            self.assertEqual(check["320"], row["clearance"])
            for n in (320, 640, 1280):
                trial = check[str(n)]
                self.assertEqual(trial["n_pts"], n)
                self.assertEqual(trial["pass_8um"], trial["min_gap_um"] >= 8.)
                self.assertTrue(trial["pass_8um"])

    def test_panel_and_decision_tables(self):
        stats = read("grid_statistics")["cases"]
        panel = table("grid_panel", ("arm", "mesh", "candidate"))
        decisions = table("grid_decisions", ("arm", "method", "mesh"))
        self.assertEqual(set(stats), set(ARMS))
        self.assertEqual(len(panel), 12*3*7)
        self.assertEqual(len(decisions), 12*3*len(DECISIONS))
        for name in ARMS:
            case, rec = stats[name], self.panel["cases"][name]
            h, goal, _, forecasts = self.fields(name)
            loss = metrics(h, goal)[..., 2]
            close(case["loss"], loss)
            risk = score(loss)
            best = int(risk.argmin())
            self.assertEqual(case["oracle"], best)
            close(case["oracle_R"], risk[best])
            for g, m in enumerate(GRIDS):
                for j in range(7):
                    row = panel[name, str(m), str(j)]
                    self.assertEqual(row["key"], rec["keys"][j])
                    close(float(row["L"]), loss[g, j])
                    self.assertEqual(int(row["rank"]), 1+sum(loss[g] < loss[g, j]))
                    for mode in ("local", "world"):
                        close(float(row[mode]), metrics(forecasts[mode][g, j], goal)[2])
            self.assertEqual(set(case["decisions"]), set(DECISIONS))
            for method in DECISIONS:
                with self.subTest(arm=name, policy=method):
                    mode = "world" if method in POLICIES else method
                    source = rec["drift" if method in DRIFT else "modes"][mode]
                    entry = source["methods"][method if method in POLICIES else "robust"]
                    i, j = entry["selected"], entry["proposal"]
                    stat = case["decisions"][method]
                    self.assertEqual((stat["selected"], stat["proposal"]), (i, j))
                    ops = rec["modes"]["world"]["operators"]
                    if mode == "local":
                        ops = [ops[0], *source["operators"]]
                    if method == "legacy":
                        ops = ops[:1]
                    cost = sum(diag["sec"] for op in ops for diag in op["diagnostics"][
                        :2 if method in DRIFT and op["mesh"] != 20 else 8])
                    self.assertEqual(stat["r6_calls"], 8 if method == "legacy" else 12 if method in DRIFT else 24)
                    close(stat["r6_sec"], cost)
                    close(stat["design_sec"], cost+self.old[name]["search"]["timing"]["search"]
                          +self.audit[name]["seconds20"][str(j)])
                    close([stat[k] for k in ("R", "excess", "optimal", "mean", "worst")],
                          [risk[i], risk[i]-risk[best], int(i == best), loss[:, i].mean(), loss[:, i].max()])
                    for g, m in enumerate(GRIDS):
                        row = decisions[name, method, str(m)]
                        self.assertEqual((int(row["proposal"]), int(row["selected"]), int(row["oracle"])),
                                         (j, i, best))
                        self.assertEqual(row["key"], rec["keys"][i])
                        sample = (self.audit[name]["M20"][i] if m == 20
                                  else rec["validation"][str(m)][i]["metrics"])
                        close([float(row[k]) for k in SCORES], [sample[k] for k in SCORES])
                        if method == "legacy" and m != 20:
                            self.assertEqual(row["predicted"], "")
                        else:
                            close(float(row["predicted"]), entry["predicted"][g])
                        close([float(row[k]) for k in ("grid_regret", "R", "oracle_R")],
                              [loss[g, i]-min(loss[g]), risk[i], risk[best]])

    def test_predictions_reversals_and_bounds(self):
        for name, case in read("grid_statistics")["cases"].items():
            h, goal, _, forecasts = self.fields(name)
            exact = metrics(h, goal)
            truth = exact[..., 2]
            self.assertEqual(set(case["predictions"]), set(forecasts))
            for mode, y in forecasts.items():
                with self.subTest(arm=name, forecast=mode):
                    saved = case["predictions"][mode]
                    estimates = metrics(y, goal)
                    loss = estimates[..., 2]
                    for g, m in enumerate(GRIDS):
                        # Correlation scores exclude the anchor. Transitions below include it.
                        actual, model = truth[g], loss[g]
                        row = saved["metrics"][str(m)]
                        votes = [np.sign(actual[i]-actual[j])*np.sign(model[i]-model[j])
                                 for i, j in combinations(range(1, 7), 2)]
                        close(row["pairs"], (1+np.mean(votes))/2)
                        self.assertEqual(row["hit"], int(actual[1:].argmin() == model[1:].argmin()))
                        error = y[g, 1:]-h[g, 1:]
                        close([row["W"], row["C"]], [norm(error[:, :-2]).mean(), norm(error[:, -2:]).mean()])
                        close([row[k] for k in ("abs_E", "abs_J", "abs_L")],
                              np.abs(estimates[g, 1:]-exact[g, 1:]).mean(axis=0))
                    for g, k in combinations(range(3), 2):
                        counts = dict(total=21, reversals=0, detected=0, sign_correct_both=0,
                                      false_alarm=0, ties=0, predicted_ties=0)
                        for i, j in combinations(range(7), 2):
                            a, b = np.sign(truth[[g, k], i]-truth[[g, k], j])
                            u, v = np.sign(loss[[g, k], i]-loss[[g, k], j])
                            real, pred = a*b < 0, u*v < 0
                            counts["reversals"] += int(real)
                            counts["detected"] += int(real and pred)
                            counts["sign_correct_both"] += int(real and a == u and b == v)
                            counts["false_alarm"] += int(not real and pred)
                            counts["ties"] += int(a*b == 0)
                            counts["predicted_ties"] += int(u*v == 0)
                        self.assertEqual(saved["transitions"][f"{GRIDS[g]}-{GRIDS[k]}"], counts)
            y = forecasts["world"]
            main = self.panel["cases"][name]["modes"]["world"]["methods"]["robust"]
            i, j = main["selected"], main["proposal"]
            error = y-h
            eps = np.hypot(norm(error[:, :, :-2]), norm(error[:, :, -2:]))
            pre = metrics(y, goal)[..., 2]
            post = pre.copy()
            post[:, j] = main["updated"]
            self.assertTrue(np.all(np.abs(pre-truth) <= eps+2.e-11))
            spreads = [max(np.ptp(row) for row in q-truth) for q in (pre, post)]
            for q, s in zip((pre, post), spreads):
                self.assertLessEqual(abs(score(q)-score(truth)).max(), s+2.e-11)
            # The chosen candidate cannot incur regret relative to itself.
            box = max([0.]+[pre[g, i]+eps[g, i]-max(0., pre[g, k]-eps[g, k])
                            for g in range(3) for k in range(7) if i != k])
            excess = score(truth)[i]-min(score(truth))
            self.assertLessEqual(score(truth)[i], box+2.e-11)
            self.assertLessEqual(excess, 2*sum(spreads)+2.e-11)
            cert = case["certificate"]
            close([cert[k] for k in ("max_field", "max_abs", "spread", "spread_post",
                                     "bound", "box_upper", "actual")],
                  [eps.max(), abs(pre-truth).max(), *spreads, 2*sum(spreads), box, excess])

    def test_two_stage_regret(self):
        data = read("grid_regret")
        for name in ARMS:
            h, goal, _, y = self.fields(name)
            loss = metrics(h, goal)[..., 2]
            s = score(loss)
            methods = self.panel["cases"][name]["modes"]["world"]["methods"]
            for k, rec in data["cases"][name].items():
                source, gate = k.split("_")
                entry = methods[source]
                j = entry["proposal"]
                post = metrics(y["world"], goal)[..., 2]
                post[:, j] = entry["updated"]
                q = score(post, gate)
                i = j if q[j] <= q[0] else 0
                self.assertEqual((rec["proposal"], rec["selected"]), (j, i))
                best = min(s[0], s[j])
                close([rec["R"], rec["mean"], rec["missed"], rec["choice"], rec["excess"]],
                      [s[i], loss[:, i].mean(), best-s.min(), s[i]-best, s[i]-s.min()])
                for field in ("missed", "choice"):
                    self.assertLessEqual(rec[field], rec[field+"_bound"]+2.e-11)
                if source == gate == "robust":
                    self.assertGreaterEqual(min(rec["proposal_gap"], rec["final_gap"]), -1.e-12)
        for k, agg in data["summary"].items():
            for f in ("R", "missed", "choice", "excess", "mean"):
                close(agg[f], np.mean([v[k][f] for v in data["cases"].values()]))

    def test_all_pair_changes(self):
        pairs = table("grid_pairs", ("arm", "mesh", "i", "j"))
        self.assertEqual(len(pairs), 504)
        for name in ARMS:
            h, goal, _, _ = self.fields(name)
            loss2 = metrics(h, goal)[..., 2]**2
            for g, m in enumerate(GRIDS[1:], 1):
                for i, j in combinations(range(7), 2):
                    r = pairs[name, str(m), str(i), str(j)]
                    a, b = loss2[[0, g], j]-loss2[[0, g], i]
                    close([float(r["initial"]), float(r["final"])], [a, b])
                    self.assertEqual(int(r["flip"]), int(a*b < 0))
                    close(float(r["outer_change"])+float(r["core_change"]), b-a)
                    close(float(r["common"])+float(r["differential"]), b-a)

    def test_aggregate_statistics(self):
        data = read("grid_statistics")
        cases, summary = list(data["cases"].values()), data["summary"]
        rows = list(table("grid_decisions", ("arm", "method", "mesh")).values())
        close(summary["oracle_R"], np.mean([a["oracle_R"] for a in cases]))
        self.assertEqual(set(summary["methods"]), set(DECISIONS))
        self.assertEqual(set(summary["predictions"]), set(cases[0]["predictions"]))
        for mode, agg in summary["predictions"].items():
            predictions = [a["predictions"][mode] for a in cases]
            for section in ("metrics", "transitions"):
                self.assertEqual(set(agg[section]), set(predictions[0][section]))
                for label, info in agg[section].items():
                    self.assertEqual(set(info), set(predictions[0][section][label]))
                    for k, observed in info.items():
                        values = [p[section][label][k] for p in predictions]
                        close(observed, np.mean(values) if section == "metrics" else sum(values))
        for method, agg in summary["methods"].items():
            decisions = [c["decisions"][method] for c in cases]
            for k in set(decisions[0])-{"selected", "proposal"}:
                close(agg[k], np.mean([d[k] for d in decisions]))
            self.assertEqual(agg["accepted"], sum(d["selected"] != 0 for d in decisions))
            for m in GRIDS:
                selected = [r for r in rows if r["method"] == method and int(r["mesh"]) == m]
                self.assertEqual(len(selected), 12)
                for k in ("E", "J", "L", "cv", "grid_regret"):
                    close(agg["grids"][str(m)][k], np.mean([float(r[k]) for r in selected]))
            for k in ("R", "mean", "worst"):
                diff = [c["decisions"][method][k]-c["decisions"]["legacy"][k] for c in cases]
                self.assertEqual(agg[k+"_pairs"], dict(lower=sum(x < -1.e-12 for x in diff),
                                                        tied=sum(abs(x) <= 1.e-12 for x in diff),
                                                        higher=sum(x > 1.e-12 for x in diff)))


if __name__ == "__main__":
    unittest.main()
