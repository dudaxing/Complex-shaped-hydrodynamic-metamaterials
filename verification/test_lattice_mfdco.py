"""Checks that separate calibration, ranking, feedback and the final validation."""
import json
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .lattice_coupling import coordinates, permeability
from .study_lattice_mfdco import (DATA, DEGREES, DEVICES, MODELS, PANEL,
                                   deployed_surrogate, expand, predict_panel)


class PredictionTests(unittest.TestCase):
    def test_withheld_labels_are_not_read(self):
        k = permeability(np.random.default_rng(72).normal(size=(3, 10, 3)))
        correction = np.array([np.nan, .03, np.nan])
        for model, anchors in dict(rigid=[0], two=[0, 9], three=[0, 4, 9],
                                   five=[0, 2, 4, 7, 9], hybrid=[0, 4, 9], zero_beta=[0, 4, 9]).items():
            hidden = np.full_like(k, np.nan)
            hidden[:, anchors] = k[:, anchors]
            if model in ("hybrid", "zero_beta"):
                hidden[1, 1:] = np.nan
            x = predict_panel(model, hidden, correction)
            self.assertTrue(np.isfinite(x).all())
            assert_array_equal(x, predict_panel(model, k, correction))
            self.assertTrue(np.all(np.linalg.eigvalsh(x) > 0))

    def test_hybrid_phase(self):
        zero = np.ones((1, 10, 2, 2))*np.nan
        zero[0, 0] = np.diag([2., .5])
        theta = np.radians(PANEL)
        p = predict_panel("hybrid", zero, np.array([.03]))
        q = coordinates(p, theta)[0]
        assert_allclose(q[:, 1], np.log(2)+.03*(np.cos(4*theta)-1), atol=1e-13)
        assert_allclose(q[:, 2], -.03*np.sin(4*theta), atol=1e-13)

    def test_sector_expansion(self):
        z = np.array([.1, .5, 0])
        k = permeability(z, np.radians(PANEL))
        assert_allclose(expand(k[None])[0], permeability(z, np.radians(DEGREES)), atol=1e-13)

    def test_v6_sparse_fallback_and_dense_mask(self):
        angles = [[0., 10., 20., 35., 45.], list(PANEL),
                  [0., 15., 20., 45.], [10., 20., 30.]]
        rows = [(sid, w, t) for sid, w, ts in zip([1, 0, 0, 0], [.4, .5, .6, .7], angles)
                for t in ts]
        sid, w, t = np.array(rows).T
        params = np.zeros((len(w), 9))
        params[:, 0], params[:, 1], params[:, 2] = w, .35, np.radians(t)
        k = permeability(np.random.default_rng(19).normal(size=(len(w), 3)))
        def coefficient(*args, **kwargs):
            return 0.3
        out, order, seen, _ = deployed_surrogate(sid, params, k, coefficient)
        assert_array_equal(order, np.repeat([1, 5, 3, 0], list(map(len, angles))))
        erased = k.copy()
        erased[~seen] = np.nan
        assert_array_equal(out, deployed_surrogate(sid, params, erased, coefficient)[0])
        assert_array_equal(out[order == 0], k[order == 0])

    def test_block_solver_superposition(self):
        from .study_v2 import solve_stokes_mac_two_basis
        from reproduction.em_solver import build_assembled_device_sdf
        w = np.full((50, 50), .56)
        args = build_assembled_device_sdf(w, w, w*0, M_cell=4)
        dev = solve_stokes_mac_two_basis(*args, also_solve_45deg=True)
        self.assertLess(dev["rel_res"], 1.e-8)
        self.assertLess(dev["superpos_45deg_err"], 1.e-8)


class ArchiveTests(unittest.TestCase):
    def test_locked_designs(self):
        from .replay_lattice_mfdco import geometry, FULL_MODELS
        report = json.loads((DATA/"lattice_mfdco_results.json").read_text(encoding="utf8"))
        with np.load(DATA/"lattice_mfdco_layouts.npz", allow_pickle=False) as a:
            for device in DEVICES:
                for model in (*MODELS, *FULL_MODELS):
                    case = report["cases"][device+"_"+model]
                    sid, params, sh = geometry(case, a)
                    self.assertTrue(np.isfinite(params).all())
                    assert_allclose(params[:, ~sh, :2], .56)
                    self.assertTrue(np.all(sid[:, ~sh] == 0))
                    self.assertTrue(case["geometry_check"]["pass_8um"])
                    loss = [p["M20"]["L_comb"] for p in case["passes"]]
                    self.assertEqual(case["selected"], 2 if loss[1] <= loss[0] else 1)
                    for i, rec in enumerate(case["passes"]):
                        self.assertEqual(rec["local"]["shell_count"], sh.sum())
                        self.assertTrue(rec["M20"]["dual_8um_pass"])
                        self.assertLessEqual(rec["optimizer"]["nfev"], 150)
                        counts = sorted(rec["M20"]["shape_counts"].values())
                        self.assertEqual(sorted(np.bincount(sid[i, sh], minlength=6)), counts)
                    test = case["M25"]
                    self.assertLess(test["rel_res"], 1e-8)
                    assert_allclose(test["L_comb"], np.hypot(test["E_worst"], test["J_core_spectral"]))

    def test_summary(self):
        from .replay_lattice_mfdco import FULL_MODELS
        report = json.loads((DATA/"lattice_mfdco_results.json").read_text(encoding="utf8"))
        for lib in ("panel", "full"):
            self.assertTrue(report[lib]["masked_replay"]["passed"])
        for model in (*MODELS, *FULL_MODELS):
            values = [report["cases"][d+"_"+model]["M25"]["L_comb"] for d in DEVICES]
            assert_allclose(report["averages"][model]["L_comb"], np.mean(values))
