"""Independent checks of the coupled gain stress on previous direct and R6 endpoints."""
import unittest
import numpy as np

from . import coop_gain as study
from . import coop_model as search


def spectral_loss(E, theta, gain, b, axis=.716):
    # Any orientation of the anti-linear part should yield the same singular values.
    u = np.hypot(gain, b)*np.exp(1j*theta)
    v = b*np.exp(1j*axis)
    C = np.array([[u.real+v.real, v.imag-u.imag], [u.imag+v.imag, u.real-v.real]])
    return np.hypot(E, np.linalg.svd(C-study.GOAL, compute_uv=False)[0])


class CoupledGainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = study.frozen()

    def test_published(self):
        tables = study.generate()
        counts = dict(budget=40, effects=24, tradeoff=120, errors=36, geometry=6,
                      derivative=24, closed=12)
        self.assertEqual({k: len(v) for k, v in tables.items()}, counts)
        for name, rows in tables.items():
            archived = study.read(study.DATA/f"coop_gain_{name}.csv")
            for actual, expected in zip(archived, rows, strict=True):
                self.assertEqual(set(actual), set(expected))
                for k, v in expected.items():
                    if isinstance(v, str):
                        self.assertEqual(actual[k], v)
                    else:
                        # Very small signed finite differences can vary by platform.
                        self.assertAlmostEqual(float(actual[k]), v, delta=2.e-9 if name == "derivative" else 1.e-11)

    def test_real_and_shifted(self):
        for r in study.read(study.DATA/"coop_gain_budget.csv"):
            q = self.rows[r["arm"], r["tag"], int(r["mesh"]), "plus5"]
            tau = float(r["tau"])
            self.assertAlmostEqual(float(q["L"]), float(r["realized"])*tau)
            e, theta, g, b, delta = [float(r[k]) for k in ("E", "theta", "gp", "b", "short_gap")]
            for axis in (0., .95, 2.):
                self.assertAlmostEqual(spectral_loss(e, theta, g+delta, b, axis), float(r["T"])*tau)
                self.assertAlmostEqual(spectral_loss(e, theta, float(r["high"]), b, axis), tau)
            self.assertAlmostEqual(float(r["deficit"]),
                                   float(r["hit"])+float(r["increment"])-float(r["drift"])-float(r["high"]))

    def test_budget_invariance_and_gradient(self):
        for pair in study.TESTS:
            for m in study.MESHES:
                tg = study.target(self.rows, m, "full")
                x = study.coordinates(self.rows, pair, m)
                originally = study.budget(x, tg)
                shifted = x.copy()
                shifted[[2, 4, 5]] += 1.e-4
                other = study.budget(shifted, tg)
                for k in ("deficit", "T", "drift", "increment"):
                    self.assertAlmostEqual(other[k], originally[k])
                self.assertGreater(other["realized"], originally["realized"])
                for dx in np.eye(6):
                    h = 1.e-7
                    left, right = (study.budget(x+sign*h*dx, tg) for sign in (-1, 1))
                    for k, expected in zip(("T", "deficit"), study.direction(x, dx, tg), strict=True):
                        self.assertAlmostEqual((right[k]-left[k])/(2*h), expected, delta=2.e-7)
                for q in study.requirements(x, tg):
                    E, angle, gp, b, gs, _ = x
                    self.assertEqual(q["attainable"], 1)
                    L = spectral_loss(q["max_E"], angle, gp+tg[0]-gs, b*(1-q["drop_b_pct"]/100))
                    self.assertAlmostEqual(L, tg[1], places=11)
                    keep = 1-q["common_pct"]/100
                    self.assertAlmostEqual(spectral_loss(E*keep, angle, gp+tg[0]-gs, b*keep), tg[1], places=11)

    def test_vectorized_guidance(self):
        # Compare the deployed candidate generator with independently reconstructed T.
        with np.load(study.DATA/"floor_observations.npz", allow_pickle=False) as file:
            for arm in study.ARMS:
                keys = [k for k in file.files if k.startswith(f"comp_conc__{arm}_") and k.endswith("__z")]
                self.assertEqual(len(keys), 40)
                z = np.stack([file[k] for k in keys], axis=1)
                l, f, b = search.observed(study.DEV, z, study.GOAL)
                terms, *_ = search.risks(study.DEV, l, f, b)
                S, X = terms[2:4]
                price = search.guidance(study.DEV, z, study.GOAL, l, f, S, X)
                for i, trial in enumerate(np.moveaxis(z, 1, 0)):
                    costs, penalties = [], []
                    for m in study.MESHES:
                        n, s, p = [trial[study.CASES.index((m, state))]
                                   for state in ("nominal", "short160", "plus5")]
                        values = study.z2x(n, s, p)
                        tg = study.target(self.rows, m, "full")
                        costs.append(study.stress(values, tg))
                        penalties.append((values[0]+values[3])/tg[1])
                    predicted = 1.8*S[i]+1.25*max(costs)+.4*np.mean(penalties)
                    self.assertAlmostEqual(predicted, price[i], places=10)


if __name__ == "__main__":
    unittest.main()
