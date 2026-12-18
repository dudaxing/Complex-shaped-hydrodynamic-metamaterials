"""Frozen masks, response identities and exact counterfactual attribution."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import band_swap as study


class BandSwapTests(unittest.TestCase):
    def test_three_disjoint_substitutions(self):
        shell, masks = study.factors()
        assert_array_equal(masks.sum(axis=0), shell)
        assert_array_equal(masks.sum(axis=(1, 2)), [43, 96, 479])
        _, sources, bands, cases = study.layouts()
        self.assertEqual([b["index"] for b in sources], [2, 2])
        self.assertEqual([bands[k]["changed"] for k in study.BANDS], [39, 85, 361])
        for code in study.ALL:
            for region, bit in zip(masks, (1, 2, 4)):
                parent = cases[7 if code & bit else 0]
                for j in (0, 1):
                    assert_array_equal(cases[code][j][region], parent[j][region])
                    assert_array_equal(cases[code][j][~shell], cases[0][j][~shell])
        self.assertEqual(len({study.geometry_id(*g[:2]) for g in cases.values()}), 8)

    def test_interactions_and_reversal(self):
        x = np.arange(8)
        a, b, c = ((x & j) > 0 for j in (1, 2, 4))
        y = 13.+a-2*b+3*c+4*a*b-6*b*c+9*a*b*c
        phi, dividends = study.ledger(y)
        assert_allclose(dividends, [13., 1., -2., 4., 3., 0., -6., 9.])
        assert_allclose(phi, [6., 0., 3.], atol=1.e-14)
        assert_allclose(study.ledger(y[::-1])[0], -phi, atol=1.e-14)
        with self.assertRaises(ValueError):
            study.ledger(y[:7])
        y[3] = np.nan
        with self.assertRaises(ValueError):
            study.ledger(y)

    def test_response_split(self):
        rng = np.random.default_rng(307)
        goal = np.eye(2)/np.e
        near = np.array([True, False, True, False, False])
        for _ in range(5):
            f = rng.standard_normal((12, 2))
            z = study._components(f, goal, near)
            vals = z["squared"]
            _, singular, vt = np.linalg.svd(f[:-2], full_matrices=False)
            assert_allclose(vals["E_mean2"], (singular**2).mean())
            assert_allclose(vals["E_first2"], ((f[:-2].reshape(-1, 2, 2)[near]@vt[0])**2).sum())
            assert_allclose(z["J"], np.hypot(z["bias"], z["spin"])+z["dev"])
            assert_allclose(vals["J2"], sum(v for k, v in vals.items() if k.startswith("J_")))

    def test_additive_fields_can_interact_in_loss(self):
        goal = np.eye(2)/np.e
        fields = np.zeros((8, 4, 2))
        for k in study.ALL:
            fields[k, -2:] = goal + (int(bool(k & 1))-int(bool(k & 4)))*np.eye(2)
        z = study.analyze(fields, goal, np.array([True]))
        for item in z["contrasts"]:
            assert_allclose(item["C_residual"], 0., atol=1.e-14)
            assert_allclose(item["remainder"]["J2"], 0., atol=1.e-14)
            val = -2. if item["pair"] == ["inner", "rest"] else 0.
            assert_allclose(item["additive_response"]["J2"], val, atol=1.e-14)

    def test_archived_combinations(self):
        report = json.loads(study.OUTPUT.read_text(encoding="utf-8"))
        _, _, _, cases = study.layouts()
        with np.load(study.FIELDS, allow_pickle=False) as ar:
            assert_array_equal(ar["band_masks"], study.factors()[1])
            for code, rec in enumerate(report["layouts"]):
                self.assertEqual(rec["key"], study.geometry_id(*cases[code][:2]))
                assert_array_equal(ar["ids"][code], cases[code][2])
                self.assertTrue(rec["pass_8um"] and rec["refined_pass_8um"])
                if code in study.MIXED:
                    self.assertGreaterEqual(rec["refined_mixed_minimum"]["min_gap_um"], 8.)
            assert_allclose(ar["port6"], ar["M20"][0]+(ar["Z6"]-ar["Z6"][0]), atol=1.e-14)
            for key in ("port6", "M20", "M25", "M30"):
                saved = report["analyses"][key]
                again = study.analyze(ar[key], ar["goal"], ar["first_outside"])
                self.assertEqual(len(saved["contrasts"]), 6)
                for item in saved["contrasts"]:
                    for k, total in item["total"].items():
                        assert_allclose(total, item["additive_response"][k]+item["remainder"][k],
                                        atol=1.e-14)
                for r, z in zip(saved["rows"], again["rows"]):
                    assert_allclose([r[k] for k in ("L", "E", "J")], [z[k] for k in ("L", "E", "J")])
                for b in study.BANDS:
                    v = saved["shapley"][b]
                    assert_allclose(v["J2"]+v["E2"], v["L2"], atol=1.e-14)
                    for k in v:
                        assert_allclose(v[k], again["shapley"][b][k], atol=1.e-14)
                if key.startswith("M"):
                    study._endpoint_check(ar[key], int(key[1:]), report["sources"])
                    self.assertLess(max(r["res"] for r in report["mac_diagnostics"][key]), 1.e-8)
            for key in ("M25", "M30"):
                got = study.baseline_check(ar["M20"], ar[key], ar["goal"])["phi_J2"]
                for b in study.BANDS:
                    base = report["analyses"]["M20"]["shapley"][b]["J2"]
                    fine = report["analyses"][key]["shapley"][b]["J2"]
                    assert_allclose([base, fine], [got["coarse"][b], got["fine"][b]], atol=1.e-14)
                    assert_allclose(got["shift_effect"][b]+got["increment_effect"][b], fine-base,
                                    atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
