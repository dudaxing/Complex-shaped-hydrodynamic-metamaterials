"""Recheck the transfer audit with no flow solves or filesystem writes."""
import csv
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import tangent_transfer as tr
from . import tangent_model


class TestDifferences(unittest.TestCase):
    def test_interaction_and_calibration_identity(self):
        rng = np.random.default_rng(6)
        h, z = rng.normal(size=(2, 3, 7, 8, 2))
        b = z-h
        t, d = b[1:, :1]-b[0, 0], b[0, 1:]-b[0, 0]
        u = tr.mixed(z)-tr.mixed(h)
        assert_allclose(u, tr.mixed(b), atol=1.e-13)
        assert_allclose(tr.mixed(h[:, :1]+h[0]), 0., atol=1.e-13)
        methods = tr.corrections(h, z, tr.mixed(z))
        for name, err in (("raw", b[0, 0]+t+d+u), ("one", t+d+u), ("pair", t+u),
                          ("fine_one", d+u), ("fine_pair", u), ("pair_shared", t-tr.mixed(h))):
            assert_allclose(methods[name][1]-h[1:, 1:], err, atol=1.e-13)
        # A common shift cancels in a field difference, not in its scalar loss gap.
        self.assertFalse(np.allclose(tr.mixed(tr.scores(h, 0.)), tr.scores(tr.mixed(h), 0.)))

    def test_best_projection_handles_zero_and_rank_ties(self):
        rng = np.random.default_rng(20)
        x, y = rng.normal(size=(2, 2, 8, 5, 2))
        y[0, 0, -2:] = 0.
        hat = tr.projection(x, y)
        for a, b, p in zip(tr.blocks(x), tr.blocks(y), tr.blocks(hat)):
            assert_allclose(tr.product(a-p, b), 0., atol=1.e-12)
            self.assertTrue(np.all(tr.product(a-p, a-p) <= tr.product(a-b, a-b)+1.e-12))
        assert_array_equal(tr.rank([5, 2, 2, 7]), [2., .5, .5, 3.])

    def test_no_wrapping(self):
        m = np.zeros((4, 4), bool)
        m[0, 0] = True
        self.assertEqual(tr.neighbors(m).sum(), 2)
        self.assertFalse(tr.neighbors(m)[-1, 0])


class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms = tr.archive()
        cls.record = json.loads((tr.DATA/"tangent_transfer.json").read_text(encoding="utf8"))
        with (tr.DATA/"tangent_transfer.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))

    def test_folds(self):
        fits = tr.training(self.arms)
        self.assertEqual(len(fits), 6)
        for dev, fit in fits.items():
            self.assertEqual(len(fit["arms"]), 10)
            self.assertTrue(all(self.arms[n]["device"] != dev for n in fit["arms"]))
            for k, v in fit["fit"].items():
                assert_allclose(v, self.record["held_out"][dev]["fit"][k], atol=1.e-10)
        altered = {k: dict(v, h=v["h"]+2*v["z"]) if v["device"] == "circ_rot" else v
                   for k, v in self.arms.items()}
        other = tr.training(altered)
        for name in tr.MODELS:
            assert_allclose(fits["circ_rot"]["fit"][name], other["circ_rot"]["fit"][name])
        self.assertNotEqual(fits["comp_rot"]["fit"], other["comp_rot"]["fit"])

    def test_pilot_formula_matches_frame_and_direct_error(self):
        arm = self.arms["comp_cloak_free"]
        ids, d, z = (arm[k] for k in ("ids", "d", "z"))
        p, coef, rho = tr.pilot_weights(ids, d)
        ref = tr.mixed(arm["h"])
        errors = tr.pilot_errors(arm)
        for i in (0, 7):
            self.assertFalse(np.any(p[i] == i))
            values = []
            for j, use in enumerate(p[i]):
                rows = np.r_[0, use+1]
                scale = tangent_model.scale(d[rows], 0)
                frame, res = tangent_model.fit(ids[rows], d[rows], z[:, rows], 0, scale)
                w, r = frame.weights(ids[i+1], d[i+1])
                length = np.sqrt(2.*np.mean(ids[i+1] != ids[0])+np.sum((d[i+1]-d[0])**2)/scale)
                assert_allclose(coef[i, j], w, atol=1.e-11)
                assert_allclose(rho[i, j], r/length, atol=1.e-11)
                trial, _ = tangent_model.predict(frame, res, ids[i+1], d[i+1])
                diff = trial[1:]-trial[0]-ref[:, i]
                values.append(np.sum(diff**2, axis=(1, 2)))
            assert_allclose(errors["joint_mean2"][:, i], np.mean(values, axis=0), atol=1.e-14)
            assert_allclose(errors["joint_nearest2"][:, i], values[rho[i].argmin()], atol=1.e-14)

    def test_archive_and_replay(self):
        self.assertEqual(len(self.arms), 12)
        self.assertEqual(sum(len(v["keys"]) for v in self.arms.values()), 152)
        self.assertEqual(len(self.rows), 280)
        for m in (25, 30):
            rows = [r for r in self.rows if r["mesh"] == str(m)]
            self.assertEqual(len({r["key"] for r in rows}), 140)
            self.assertEqual(sum(int(float(r["pilot_draws"])) for r in rows), 7320)
            for r in rows:
                arm, i = self.arms[r["arm"]], int(r["i"])
                self.assertEqual(r["key"], arm["keys"][i])
                self.assertGreater(i, 0)
                self.assertLess(float(r["r6_field"]), float(r["true_field"]))
                self.assertLessEqual(float(r["true_contact_W2"]), float(r["true_first_W2"])+1.e-16)
                self.assertAlmostEqual(float(r["r6_field"]), float(r["pair_rel"]), places=12)
            obs = tr.summary([{k: v if k in ("arm", "device", "key", "member") else float(v)
                               for k, v in r.items()} for r in rows], detailed=True)
            saved = self.record["overall"][str(m)]
            self.assertEqual(saved["pilots"]["pairs"], obs["pilots"]["pairs"])
            for b in ("W", "C", "both"):
                for k, v in obs["mixed"][b]["explained"].items():
                    self.assertAlmostEqual(v, saved["mixed"][b]["explained"][k], places=12)
        name = "circ_rot_free"
        ref = [r for r in self.rows if r["arm"] == name]
        replay = tr.panel(name, self.arms[name], self.record["held_out"]["circ_rot"]["fit"])
        for saved, item in zip(ref, replay, strict=True):
            for k, v in item.items():
                if isinstance(v, str):
                    self.assertEqual(v, saved[k])
                else:
                    self.assertAlmostEqual(v, float(saved[k]), places=11)


if __name__ == "__main__":
    unittest.main()
