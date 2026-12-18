"""Algebra, controls, forecast decisions and archived geometry checks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .neighbor_fields import DATA, DEVICES, geometry_id, norms, observation
from .neighbor_mfdco import ARMS, corrections, field_error
from .replay_neighbors import recover


def goals(dev):
    if "cloak" in dev:
        return np.eye(2)*np.exp(-1.)
    if "conc" in dev:
        return np.eye(2)*(1.5 if dev.startswith("circ") else np.exp(.5))
    theta = np.radians(60 if dev.startswith("circ") else 22.5)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class NeighborTests(unittest.TestCase):
    def test_energy_observable(self):
        from scipy.linalg import eigh
        g = np.random.default_rng(501)
        b = np.eye(2)+g.normal(size=(8, 10, 2, 2))*.35
        v = b+g.normal(size=b.shape)*.1
        core = np.indices(b.shape[:2])[0] <= 2
        f = observation(v, b, core, ~core)
        x, d = b[~core].reshape(-1, 2), (v-b)[~core].reshape(-1, 2)
        val = eigh(d.T@d, x.T@x, eigvals_only=True)
        assert_allclose(np.linalg.eigvalsh(f[:-2].T@f[:-2]), val)
        assert_allclose(f[-2:]@b[core].mean(0), v[core].mean(0))
        assert_allclose(observation(b, b, core, ~core)[-2:], np.eye(2), atol=1e-12)

    def test_consistency(self):
        g = np.random.default_rng(15)
        d, p, a = g.normal(size=(3, 4, 20, 2))
        y = g.normal(size=(20, 2))
        v = corrections(d, p, a, y)
        assert_allclose(v["coupled"][0], y)
        assert_allclose(corrections(p, p, a, y)["coupled"], v["coarse"])
        assert_allclose(corrections(d, p, p, y)["coupled"], v["field"])
        assert_allclose(corrections(d, p+3., a-4., y)["coupled"], v["coupled"], atol=1e-14)

    def test_archived_prediction_and_selection(self):
        report = json.loads((DATA/"neighbor_mfdco_results.json").read_text())
        with np.load(DATA/"neighbor_mfdco_fields.npz") as fields, np.load(
                DATA/"neighbor_mfdco_layouts.npz") as ar:
            for dev in DEVICES:
                c = report["devices"][dev]
                search, dec, val = c["search"], c["decision"], c["validation"]
                d, p, a, h = (fields[dev+"_"+k] for k in ("D", "P", "A", "H"))
                models = corrections(d, p, a, h[0])
                self.assertEqual(len(h), 7)
                for i, row in enumerate(search["rows"]):
                    self.assertEqual(geometry_id(*recover(ar, dev, i)), row["key"])
                    self.assertTrue(row["clearance"]["pass_8um"])
                    self.assertGreaterEqual(row["thickness"], 8.-1.e-4)
                    assert_allclose(norms(h[i], goals(dev))["L"], val["M20"][i]["L"])
                    self.assertLess(val["M20"][i]["res"], 1.e-8)
                for name in ARMS:
                    scores = dec["predictions"][name]
                    pred = models[name]
                    computed = [norms(f, goals(dev))["L"] for f in pred]
                    assert_allclose(computed, [v["L"] for v in scores])
                    i = dec["proposal"][name]
                    self.assertEqual(i, 1 if name == "legacy" else 1+np.argmin(computed[1:]))
                    j = i if val["M20"][i]["L"] <= val["M20"][0]["L"] else 0
                    self.assertEqual(j, val["selected"][name])
                    score = val["M25"][str(j)]
                    assert_allclose(score["L"], np.hypot(score["E"], score["J"]))
                    for f, ref in zip(pred, h):
                        err = field_error(f, ref, goals(dev))
                        self.assertLessEqual(err["abs_L"], np.hypot(err["W"], err["C"])+1.e-12)

    def test_boundary_condition(self):
        c = json.loads((DATA/"neighbor_boundary_results.json").read_text())
        with np.load(DATA/"neighbor_boundary_layouts.npz") as ar:
            for i, row in enumerate(c["candidate"]):
                a, b, z = row["x"][:3]
                for r in [0., 1.]:
                    self.assertEqual(1+a*(2*r-1)+b*(6*r*r-6*r+1)+z*r*(1-r)*(2*r-1), 0.)
                self.assertTrue(row["gap"]["pass_8um"])
                self.assertEqual(geometry_id(ar["sid"][i], ar["params"][i]), row["key"])
            f = corrections(ar["D"], ar["P"], ar["A"], ar["H"][0])["coupled"]
            proposal = 1+np.argmin([norms(q, goals("comp_rot"))["L"] for q in f[1:]])
            self.assertEqual(proposal, c["proposal"]["coupled"])
        refined = json.loads((DATA/"neighbor_boundary_m30.json").read_text())
        self.assertEqual(c["candidate"][c["selected"]["coupled"]]["key"], refined["key"])
        self.assertLess(refined["M30"]["res"], 1.e-8)
