"""Offline checks of challenge geometry, independent response reconstruction and paired screens."""
import hashlib
import unittest
import numpy as np

from .reserve_critical import (LOCK, PROFILES, BG, fp, offsets, geometry_id, frozen, MESHES, ORDER, DATA, STARTS,
                               masks, geometry, meta_for)
from .reserve_critical_compare import LABELS, METRICS, MODES, tables
from .reserve_critical_moments import errors
from .reserve_model import read, load, LEVELS, EPS, TOL


class TestCritical(unittest.TestCase):
    def test_locked_challenges(self):
        self.assertEqual(LOCK, dict(comp_conc="height1720", circ_cloak="mix_minus", comp_cloak="plus2",
                                    circ_conc="mix_outer", circ_rot="mix_minus_1640_80", comp_rot="minus2_gradient"))
        self.assertEqual(tuple(MESHES), (30, 40))
        self.assertEqual(set(LOCK), set(ORDER))
        self.assertEqual(len(set(LABELS)), 9)
        for d, s in LOCK.items():
            for m in MESHES:
                self.assertNotIn((m, s), LEVELS["extended"])
                self.assertIn((m, s), LEVELS["panel"])
                spec = meta_for(d, BG, m, fp.uniform())
                h, g, *wall = PROFILES[s]
                self.assertEqual((h, g), (spec["height_um"], spec["gap_um"]))
                self.assertAlmostEqual(spec["drag"], 12*800**2/(h+g)**2)
                if d != "comp_rot":
                    self.assertEqual(spec["geometry"], tuple(wall))
                elif d == "comp_rot":
                    np.testing.assert_array_equal(offsets(d), np.where(np.indices((50, 50))[0] < 25, 2, -2))
        self.assertEqual(PROFILES[LOCK["circ_rot"]], (1640, 80, -5., 20., .005))

    def test_budget_and_fingerprints(self):
        data = read(DATA/"reserve_critical_mac.csv")
        self.assertEqual(len(data), 120)
        expected = {(d, v, m) for d in ORDER for v in (BG, *LABELS) for m in MESHES}
        pairs = {**frozen(), **load(DATA/"reserve_shortlist.npz")}
        self.assertEqual(len(pairs), 54)
        for r in data:
            d, v, m = r["device"], r["variant"], int(r["mesh"])
            expected.remove((d, v, m))
            spec = meta_for(d, v, m, fp.uniform() if v == BG else pairs[d, v])
            self.assertEqual(r["state"], LOCK[d])
            for k in ("key", "identity", "map_sha256", "height_um", "gap_um", "samples"):
                self.assertEqual(r[k], str(spec[k]))
            self.assertEqual(r["map_sha256"], hashlib.sha256(offsets(d).astype("i1").tobytes()).hexdigest())
            self.assertRegex(r["field_sha256"], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(float(r["drag"]), spec["drag"])
            self.assertTrue(0 <= float(r["residual"]) < 1.e-7)
            self.assertTrue(int(r["nnz"]) >= int(r["ndof"]) > 0)
            self.assertGreater(float(r["seconds"]), 0.)
            self.assertGreater(float(r["peak_mib"]), 0.)
        self.assertFalse(expected)

    def test_raw_moments(self):
        rows = read(DATA/"reserve_critical_mac.csv")
        with np.load(DATA/"reserve_critical_moments.npz") as f:
            data = dict(f)
        self.assertEqual(data["gram"].shape, (120, 6, 6))
        self.assertEqual(data["average"].shape, (120, 2, 2))
        self.assertEqual(data["center"].shape, (120, 2, 2))
        for i, r in enumerate(rows):
            self.assertEqual(tuple(data["names"][i]), tuple(r[k] for k in ("device", "variant", "mesh")))
            self.assertEqual(data["keys"][i], r["key"])
            self.assertEqual(data["hashes"][i], r["field_sha256"])
            gram = data["gram"][i]
            self.assertTrue(np.isfinite(gram).all())
            np.testing.assert_allclose(gram, gram.T, atol=1.e-12, rtol=0.)
            self.assertGreaterEqual(np.linalg.eigvalsh(gram)[0], -1.e-9)
            outside = masks(geometry, r["device"])[2]
            np.testing.assert_array_equal(gram[-2:, -2:], np.eye(2)*outside.sum())
            if r["variant"] == BG:
                np.testing.assert_array_equal(gram[:2], np.zeros((2, 6)))
            eig = np.linalg.eigvalsh(data["average"][i])
            self.assertGreater(eig[0], 0.)
            self.assertLessEqual(eig[1]*float(r["drag"]), 1.+1.e-9)
        self.assertLess(max(errors(data)), 1.e-10)

    def test_direct_replacement(self):
        data = read(DATA/"reserve_critical.csv")
        self.assertEqual(len(data), 108)
        check = {(q["device"], q["variant"], int(q["mesh"])): q for q in read(DATA/"reserve_checked.csv")
                 if q["scenario"] == LOCK[q["device"]]}
        self.assertEqual(len(check), 108)
        for q in data:
            d, v, m = q["device"], q["variant"], int(q["mesh"])
            x = check.pop((d, v, m))
            self.assertEqual(x["method"], "MAC")
            self.assertEqual(x["key"], q["key"])
            for k in ("L", "E", "J", "gain", "angle_deg", "dP_Pa", "F"):
                self.assertAlmostEqual(float(x[k]), float(q[k]), places=11)

    def test_error_split_and_allowance(self):
        rows, screens = tables()
        self.assertEqual((len(rows), len(screens)), (192, 48))
        fields = {}
        for name in ("matched", "checked"):
            for q in read(DATA/f"reserve_{name}.csv"):
                d, v, m = q["device"], q["variant"], int(q["mesh"])
                if q["scenario"] == LOCK[d]:
                    fields[name, d, v, m] = q
        caps = {(d, k): 0. for d in ORDER for k in METRICS}
        for name in ("held", "outside_errors"):
            for q in read(DATA/f"bridge_{name}.csv"):
                k = q["device"], q["metric"]
                if q["variant"] != "inc":
                    caps[k] = max(caps[k], float(q["delta"])-float(q["est_delta"]))
        for q, saved in zip(rows, read(DATA/"reserve_critical_transfer.csv"), strict=True):
            d, v, m, k = q["device"], q["variant"], q["mesh"], q["metric"]
            for mode, name in (("pred", "matched"), ("observed", "checked")):
                self.assertAlmostEqual(q[mode], float(fields[name, d, v, m]["D"+k]), places=10)
            self.assertAlmostEqual(q["reserved"]-q["pred"], caps[d, k], places=11)
            self.assertAlmostEqual(q["residual"], q["direct"]-q["shared"], places=11)
            self.assertAlmostEqual(q["residual"], float(saved["residual"]), places=11)
            if k == "L":
                self.assertAlmostEqual(q["residual"], q["E_term"]+q["J_term"], places=10)
        for q, x in zip(screens, read(DATA/"reserve_critical_screen.csv"), strict=True):
            group = [r for r in rows if (r["device"], r["variant"]) == (q["device"], q["variant"])]
            self.assertEqual(len(group), 4)
            self.assertEqual(q["key"], x["key"])
            self.assertLessEqual(q["reserved_pass"], q["pred_pass"])
            for mode in MODES:
                self.assertEqual(int(x[mode+"_pass"]), int(all(r[mode] <= EPS+10*TOL for r in group)))
            for k in METRICS:
                low, high = sorted([r for r in group if r["metric"] == k], key=lambda z: z["mesh"])
                diff = (high["observed"]-low["observed"])-(high["pred"]-low["pred"])
                self.assertAlmostEqual(diff, float(x[k+"_mixed"]), places=10)
