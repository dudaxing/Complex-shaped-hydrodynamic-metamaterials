"""Regression tests for finite-depth diagnostics without solving any device."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .band_diagnosis import (ARMS, Catalogue, DEV, GATE, I, ZONES, paths, signed_jump,
                             vector)
from .check_port_interfaces import boundary
from .lattice_coupling import distance
from .neighbor_fields import geometry_id, norms
from .study_lattice_mfdco import DATA


class BandDiagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DATA/"band_diagnosis_results.json").read_text())
        cls.arms = cls.data["archived"]

    def test_formula_and_derivative(self):
        theta = np.arange(23)[None, :]*2.*np.pi/23
        s = np.linspace(0., 1., 51)[:, None]
        for arm in ARMS:
            group = self.arms[arm]
            x = np.array(group["rows"][group["selected"]]["x"])
            val, derivative = signed_jump(x, s, theta)
            assert_allclose(abs(val), distance(boundary(DEV, x, s, theta), I), atol=1.e-12)
            h = 1.e-6
            fd = (signed_jump(x, s+h, theta)[0]-signed_jump(x, s-h, theta)[0])/(2.*h)
            assert_allclose(derivative, fd, atol=1.e-7, rtol=1.e-8)

    def test_catalogue_against_complete_search(self):
        rng = np.random.default_rng(279)
        x = rng.normal(size=(401, 2, 2))
        k = x @ x.swapaxes(-1, -2)+.03*I
        labels = np.concatenate([k[:330], k[:2]])
        query = np.concatenate([k[330:], k[:4]])
        exact = distance(query[:, None], labels[None, :]).min(axis=1)
        assert_allclose(Catalogue(labels).minimum(query), exact, atol=1.e-12)

    def test_depth_and_archive(self):
        self.assertEqual(list(self.data["zones"].values()), [43, 47, 340, 92, 96])
        reference = json.loads((DATA/"port_interfaces.json").read_text())["cases"]
        for arm in ARMS:
            rows = self.arms[arm]["rows"]
            self.assertEqual(len(rows), 7)
            for row, old in zip(rows, reference[arm]["rows"], strict=True):
                self.assertEqual(row["key"], old["key"])
                for side in ("inner", "outer"):
                    layer = row["bands"][side+"1"]
                    for label in ("target", "direct", "deployed"):
                        assert_allclose(layer[label], old[side]["mean"][label], atol=1.e-12)
                for name in ZONES:
                    rec = row["bands"][name]
                    self.assertGreaterEqual(rec["excess"], -1.e-11)
                    if name == "middle":
                        continue
                    total = rec["energy"][0]+sum(rec["increments"])
                    self.assertAlmostEqual(total, rec["energy"][-1], places=12)
                    if "quadrature_max_delta" in rec:
                        self.assertLess(rec["quadrature_max_delta"], 1.e-9)

    def test_valid_paths_and_closure(self):
        ex = self.data["exchanges"]
        valid = {int(i) for i, row in ex.items() if "metrics" in row}
        self.assertEqual(valid, {i for i in range(64) if i % 4 != 2})
        for i, row in ex.items():
            if int(i) in valid:
                self.assertGreater(row["lower_bound"], GATE)
            else:
                self.assertLess(row["sample_min"], 0.)
        for arm, code in zip(ARMS, ("0", "63")):
            source = self.arms[arm]
            selected = source["rows"][source["selected"]]
            self.assertEqual(vector(selected), ex[code]["metrics"])
            changes = np.sum(selected["darcy_swaps"]["signed"], axis=0)
            assert_allclose(changes, [selected["direct"][k]-selected["ideal"][k]
                                      for k in ("E", "J", "L", "trace_half", "skew")], atol=1.e-11)
        values = {i: np.array([ex[str(i)]["metrics"][k] for k in self.data["columns"]]) for i in valid}
        for name, groups, count in (("grouped", [3, 4, 8, 16, 32], 120),
                                    ("separate", [1, 2, 4, 8, 16, 32], 360)):
            result = paths(values, groups)
            self.assertEqual(result["paths"], count)
            assert_allclose(result["signed"], self.data[name]["signed"], atol=1.e-12)

    def test_posthoc_fixed_geometry(self):
        post = json.loads((DATA/"band_diagnosis_60.json").read_text())
        case = self.data["exchanges"]["60"]
        self.assertTrue(post["post_hoc"])
        self.assertEqual(post["code"], 60)
        self.assertEqual(post["x"], case["x"])
        self.assertEqual(post["key"], case["key"])
        self.assertEqual(post["clearance"]["n_pts"], 320)
        self.assertGreaterEqual(post["clearance"]["min_gap_um"], 8.)
        self.assertGreaterEqual(post["thickness"], 8.-1.e-4)
        with np.load(DATA/"band_diagnosis_60.npz") as f:
            self.assertEqual(geometry_id(f["sid"], f["params"]), case["key"])
            self.assertEqual(f["idx"].size, sum(self.data["zones"].values()))
            for mesh in ("M20", "M25", "M30"):
                met = post["observations"][mesh]
                self.assertLess(max(met["res"], met["bg_res"]), 1.e-8)
                replay = norms(f[mesh], np.exp(-1.)*I)
                for k in ("E", "J", "L", "C"):
                    assert_allclose(met[k], replay[k], atol=1.e-12, rtol=1.e-11)


if __name__ == "__main__":
    unittest.main()
