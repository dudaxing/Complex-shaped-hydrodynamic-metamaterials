"""Read-only checks of the center, finite-band and conservative archives.

Run with python -B -m unittest verification.test_band_mfdco -v. These tests
require the archived results but no search workspace, V6 checkout or MAC solver.
"""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.geometry import device_region_masks, unit_centroids_mm
from . import port_maps
from .band_conserve import balance, groups
from .band_rule import QUAD, average, mixed
from .lattice_coupling import matrices

DATA = Path(__file__).resolve().parent / "data"
CENTER, BAND, CONSERVE = "port_mfdco", "band_mfdco", "band_extra"
DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
ARMS = {f"{dev}_{arm}": (dev, arm == "matched")
        for dev in DEVICES for arm in ("free", "matched")}
BUDGET = [56, 40]
SEEDS = [0, 1, 2]


def _json(stem):
    return json.loads((DATA/(stem+".json")).read_text(encoding="utf8"))


def _arrays(stem):
    with np.load(DATA/(stem+".npz"), allow_pickle=False) as data:
        return dict(data)


def _layout_key(layouts, shell, loc):
    sid = np.zeros(shell.shape, dtype="<i4")
    params = np.zeros((*shell.shape, 9), dtype="<f8")
    params[..., :2] = .56
    sid[shell] = layouts["shape_id"][loc]
    params[shell] = layouts["params"][loc]
    return hashlib.sha256(sid.tobytes()+params.tobytes()).hexdigest()


def _loss(field, goal, record=None):
    # Independent SVD calculation from the two archived unit-load columns.
    c = field[-2:]
    e = np.linalg.norm(field[:-2], 2)
    j = np.linalg.norm(c-goal, 2)
    loss = np.hypot(e, j)
    if record is not None:
        assert_allclose([e, j, loss], [record[k] for k in ("E", "J", "L")],
                        rtol=1.e-10, atol=2.e-12, equal_nan=False)
        assert_allclose(c, record["C"], rtol=1.e-10, atol=2.e-12, equal_nan=False)
    return loss


class BandArchives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.center = _json(CENTER+"_results")
        cls.reference_layouts = _arrays(CENTER+"_layouts")
        cls.refined = _json(CENTER+"_refinement")
        cls.fine = _arrays(CENTER+"_M30")

    def test_center(self):
        self.assertEqual(set(self.refined), set(ARMS))
        self._panel(CENTER)

    def test_finite_band(self):
        self._panel(BAND)

    def test_conservative(self):
        self._panel(CONSERVE)

    def _panel(self, stem):
        data = _json(stem+"_results")
        fields = _arrays(stem+"_fields")
        layouts = _arrays(stem+"_layouts")
        self.assertEqual(data["V6"], "38a13bf75838086cfc32d3edddf1dfb49212e1e2")
        self.assertEqual((data["seeds"], data["budget"], data["mesh"]), (SEEDS, BUDGET, 20))
        self.assertEqual(data["orders"][-1] if stem == CENTER else data["order"], 6)
        if stem == BAND:
            self.assertEqual((data["quadrature"], data["face_weight"]), (16, .25))
        cases = data["cases"]
        self.assertEqual(set(cases), set(ARMS))
        used = np.unique(np.concatenate([layouts[k].ravel() for k in ARMS]))
        assert_array_equal(layouts["ids"], used)
        self.assertGreaterEqual(used[0], 0)
        self.assertLess(used[-1], 100741)
        _, i, j = np.intersect1d(used, self.reference_layouts["ids"], return_indices=True)
        self.assertGreater(len(i), 0)
        for key in ("shape_id", "params", "h_eff_um", "Kxx", "Kxy", "Kyy"):
            self.assertTrue(np.isfinite(layouts[key]).all())
            assert_array_equal(layouts[key][i], self.reference_layouts[key][j])
        catalog = matrices(layouts["Kxx"], layouts["Kxy"], layouts["Kyy"])
        self.assertGreater(np.min(np.linalg.eigvalsh(catalog)), 0.)
        for name, (dev, matched) in ARMS.items():
            with self.subTest(archive=stem, arm=name):
                case = cases[name]
                search = case["search"]
                self._budget(name, dev, matched, search, cases[dev+"_free"]["search"])
                X, Y = unit_centroids_mm()
                _, shell, outside = device_region_masks(X, Y, dev)
                n_outer = np.count_nonzero(outside & (abs(X) < 1.84) & (abs(Y) < 1.84))
                loc = self._layouts(name, layouts, shell, search)
                self._decision(stem, name, fields, case, 2*n_outer+2)
                if stem == CONSERVE:
                    self._columns(dev, case, shell, catalog[loc])

    def _budget(self, name, dev, matched, search, free):
        baseline = self.center["cases"][name]["search"]
        self.assertEqual((search["device"], search["matched"]), (dev, matched))
        self.assertEqual(search["active"], port_maps.free(dev, matched))
        runs, rows = search["runs"], search["rows"]
        self.assertEqual(len(runs), 6)
        self.assertEqual(sum(r["solves"] for r in runs), search["unique"])
        for i, run in enumerate(runs):
            stage, seed = divmod(i, 3)
            self.assertEqual((run["stage"], run["seed"]), (stage, seed))
            self.assertEqual(len(run["trace"]), BUDGET[stage])
            valid = [v for v in run["trace"] if v is not None]
            self.assertTrue(np.isfinite(valid).all())
            self.assertTrue(0 <= run["solves"] <= run["unique"] <= len(valid))
            if not stage:
                assert_array_equal(run["start"], baseline["runs"][i]["start"])
                if matched:
                    assert_array_equal(run["start"], port_maps.project(dev, free["runs"][i]["start"]))
            if matched:
                assert_array_equal(run["start"], port_maps.project(dev, run["start"]))
        self.assertEqual([r["role"] for r in rows], ["anchor"]+["best"]*3+["diverse"]*3)
        self.assertEqual([r["seed"] for r in rows[1:]], SEEDS*2)
        self.assertIn(rows[0]["seed"], SEEDS)
        assert_array_equal(rows[0]["x"], runs[3+rows[0]["seed"]]["start"])
        self.assertEqual(len({r["key"] for r in rows}), 7)
        for i, row in enumerate(rows):
            if matched:
                assert_array_equal(row["x"], port_maps.project(dev, row["x"]))
            run = runs[(3 if i else 0)+row["seed"]]
            self.assertIn(row["loss"], run["trace"])

    def _layouts(self, name, ar, shell, search):
        assert_array_equal(ar[name+"_shell"], shell)
        self.assertEqual(ar[name].shape, (7, int(shell.sum())))
        loc = np.searchsorted(ar["ids"], ar[name])
        assert_array_equal(ar["ids"][loc], ar[name])
        for row, indices in zip(search["rows"], loc, strict=True):
            self.assertEqual(_layout_key(ar, shell, indices), row["key"])
            self.assertGreaterEqual(row["thickness"], 8.-1.e-4)
            self.assertAlmostEqual(float(ar["h_eff_um"][indices].min()), row["thickness"])
            gap, cert = row["clearance"], row["certificate"]
            self.assertTrue(gap["pass_8um"])
            self.assertGreaterEqual(gap["min_gap_um"], 8.)
            self.assertEqual(gap["n_pts"], 320)
            self.assertAlmostEqual(cert["sample_min"]-cert["interpolation_bound"],
                                   cert["lower_bound"], places=12)
            self.assertGreater(cert["lower_bound"], .08)
        return loc

    def _decision(self, stem, name, fields, case, n):
        dec, val, search = case["decision"], case["validation"], case["search"]
        center = stem == CENTER
        suffix = "6" if center else ""
        self.assertEqual((dec["mesh"], dec["r"][-1]) if center else (dec["m"], dec["r"]), (20, 6))
        diagnostics = dec["diagnostics"+suffix]
        self.assertEqual(len(diagnostics), 7)
        for diag in [dec["background"+suffix], *diagnostics]:
            self.assertEqual(diag["ndof"], 63802)
            self.assertLess(diag["rel_res"], 1.e-7)
            self.assertLess(diag["flux_res"], 1.e-7)
        get = lambda key: fields[name+"_"+key]
        goal, d, z = get("goal"), get("D"), get("Z6")
        dev = search["device"]
        gain = np.exp(-1.) if dev.endswith("cloak") else (
            1.5 if dev == "circ_conc" else np.exp(.5) if dev == "comp_conc" else 1.)
        angle = np.deg2rad({"circ_rot": 60., "comp_rot": 22.5}.get(dev, 0.))
        c, s = np.cos(angle), np.sin(angle)
        assert_allclose(goal, gain*np.array([[c, -s], [s, c]]), atol=1.e-14, rtol=0.)
        self.assertEqual(d.shape, (7, n, 2))
        self.assertEqual(z.shape, d.shape)
        anchor = get("anchor") if stem == CONSERVE else get("H")[0]
        self.assertEqual(anchor.shape, (n, 2))
        loss0 = _loss(anchor, goal, search["anchor"])
        pred = dict(field=anchor+(d-d[0]), raw6=z, port6=anchor+(z-z[0]))
        for method, field in pred.items():
            metrics = dec["predictions"][method]
            losses = [_loss(f, goal, r) for f, r in zip(field, metrics, strict=True)]
            self.assertEqual(1+int(np.argmin(losses[1:])), dec["proposal"][method])
        start = d[0].copy()
        start[:-2] *= 1.02
        search_loss = [_loss(start, goal)]+[_loss(f, goal) for f in pred["field"][1:]]
        assert_allclose(search_loss, [r["loss"] for r in search["rows"]], atol=1.e-12, rtol=1.e-10)
        j = dec["proposal"]["port6"]
        if stem == CONSERVE:
            _loss(anchor, goal, val["anchor"])
            self.assertEqual(get("trial").shape, anchor.shape)
            trial = _loss(get("trial"), goal, val["trial"])
            self.assertEqual(val["M20"], val["trial"] if trial <= loss0 else val["anchor"])
        else:
            self.assertEqual(get("H").shape, d.shape)
            losses = [_loss(f, goal, r) for f, r in zip(get("H"), val["M20"], strict=True)]
            trial = losses[j]
            ev = case["evaluation"]["port6"]
            self.assertEqual(ev["accepted"], j if trial <= loss0 else 0)
            self.assertAlmostEqual(ev["regret"], min(loss0, trial)-min(losses), places=12)
        chosen = j if trial <= loss0 else 0
        self.assertEqual(val["selected"]["port6"] if center else val["selected"], chosen)
        key = search["rows"][chosen]["key"]
        if center:
            ref = self.refined[name]
            self.assertEqual((ref["selected"], ref["key"]), (chosen, key))
            fine = [(get(f"M25_{chosen}"), val["M25"][str(chosen)]),
                    (self.fine[f"{name}_M30_{chosen}"], ref["M30"])]
        else:
            self.assertEqual((val["proposal"], val["key"], val["sha256"]), (j, key, dec["sha256"]))
            if stem == BAND:
                self.assertEqual(case["baseline_choice"], self.refined[name]["selected"])
            fine = [(get(mesh), val[mesh]) for mesh in ("M25", "M30")]
            sec = dec["background"]["sec"]+sum(r["sec"] for r in diagnostics)
            trial_sec = val["trial_sec"] if stem == CONSERVE else val["seconds20"][str(j)]
            self.assertAlmostEqual(sec, case["interface_sec"])
            self.assertAlmostEqual(search["timing"]["search"]+sec+trial_sec, case["pipeline_sec"])
        for field, metrics in fine:
            self.assertEqual(field.shape, anchor.shape)
            self.assertLess(metrics["res"], 1.e-8)
            _loss(field, goal, metrics)

    def _columns(self, dev, case, shell, catalog):
        # Recompute target and deployed errors from the geometry and local map.
        # The direct N40 catalogue is not part of these archives.
        X, Y = unit_centroids_mm()
        for row, grid, audit in zip(case["search"]["rows"], catalog, case["columns"], strict=True):
            base = port_maps.kfunc(None, dev, row["x"])
            for side, (use, g, normal, rho, dist) in zip(("inner", "outer"), groups(dev), strict=True):
                ref = audit[side]
                t = average(base, X, Y, use, normal, QUAD)
                z, alpha = balance(t, g, rho)
                self.assertEqual(ref["columns"], len(alpha))
                self.assertEqual(ref["limited"], int(np.sum(alpha < 1.)))
                self.assertAlmostEqual(ref["min_factor"], float(alpha.min()))
                self.assertAlmostEqual(ref["max_distance"], float(dist.max()))
                self.assertTrue(np.all(z[:, [0, 2]] >= t[:, [0, 2]]*.5-1.e-12))
                deployed = mixed(grid[use[shell]], normal)
                for kind, value in (("target", z), ("deployed", deployed)):
                    count = np.bincount(g)
                    sums = np.column_stack([np.bincount(g, weights=a) for a in (value-t).T])
                    a, b, d = (sums/count[:, None]).T
                    squared = (a*a+d*d)/2+b*b
                    expected = [np.sqrt(squared.mean()), np.sqrt(squared.max())]
                    assert_allclose(expected, [ref[kind]["rms"], ref[kind]["max"]],
                                    rtol=1.e-10, atol=1.e-12)
                self.assertLessEqual(ref["target"]["max"], 1.e-10)
                self.assertTrue(0. <= ref["direct"]["rms"] <= ref["direct"]["max"] < np.inf)


if __name__ == "__main__":
    unittest.main()
