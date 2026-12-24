"""Independent checks on archived full and reduced solutions, no large solver required."""
import csv
from itertools import combinations
import unittest

import numpy as np

from . import bridge_gain as study
from .bridge_gain_fields import WT, CORE, SHELL, difference
from .bridge_gain_corner import SAMPLE, rounded_square


def table(name):
    with (study.DATA/f"bridge_gain_{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class BridgeGainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(study.DATA/study.ARCHIVE, allow_pickle=False) as z:
            cls.fields = dict(z)
        cls.direct = study.direct()

    def test_original_mac(self):
        study.check(self.fields)
        for j, m in enumerate(study.MESHES):
            for k, label in enumerate(study.MEASURED.values()):
                U = self.fields["mac"][j, k]
                np.testing.assert_allclose(U[1:]@np.linalg.inv(U[0]), self.direct[m, label], atol=1.e-11, rtol=0.)
        for C in self.direct.values():
            self.assertTrue(np.all(np.linalg.det(C) > 0))
            sv = np.linalg.svd(C, compute_uv=False)
            np.testing.assert_allclose(abs(study.v(C)), .5*(sv[:, 0]-sv[:, 1]), atol=1.e-13, rtol=0.)

    def test_crossing(self):
        for C in self.direct.values():
            h, q = study.v(C)
            axis = study.response(h, q)
            self.assertAlmostEqual(axis["projection"]+axis["remainder"], abs(q)-abs(h), places=13)
            self.assertAlmostEqual(abs(h+axis["tmax"]*(q-h)), abs(h), places=13)
            for eps in (0., 2.e-4, 1.e-3):
                self.assertEqual(abs(q) <= abs(h)+eps,
                                 2*study.prod(h, q-h)+abs(q-h)**2 <= eps*(2*abs(h)+eps))
        for m in study.MESHES:
            for k in (1, 15):
                row = study.response(*study.v(self.direct[m, study.MEASURED[k]]))
                self.assertLess(row["projection"], 0.)
                self.assertEqual(row["delta_b"] > 0, k == 15)
                self.assertEqual(row["tmax"] < 1., k == 15)

    def test_loss_budget(self):
        # Preserve determinant and polar angle, and rotate the anti-linear phase independently.
        raw = study.observations()
        for record in study.losses():
            key = record["mesh"], record["state"]
            E = float(raw[(*key, study.NAMES[2])]["E"])
            X = self.direct[key][1]
            y = record["b_limit"]
            g = np.sqrt(np.linalg.det(X))
            phi = np.arctan2(X[1, 0]-X[0, 1], X.trace())
            u = np.hypot(g, y)*np.exp(1j*phi)
            for theta in (0., .61, -1.22):
                z = y*np.exp(1j*theta)
                C = np.array([[(u+z).real, (z-u).imag], [(u+z).imag, (u-z).real]])
                J = np.linalg.norm(C-np.exp(.5)*np.eye(2), 2)
                self.assertAlmostEqual(np.hypot(E, J), record["h_L"], places=13)
            self.assertEqual(record["delta_L"] > 0., record["x_b"] > y)
            self.assertAlmostEqual(sum(record[k] for k in ("ext", "gain", "orientation", "nonconformal")),
                                   record["delta_L"], places=12)

    def test_exact_allocation(self):
        # Independent Möbius expansion distributes each interaction equally.
        rng = np.random.default_rng(1303)
        values = rng.normal(size=16)
        for initial in (0, 1):
            bits = (1, 2, 4, 8)[initial:]
            expected = np.zeros(len(bits))
            for n in range(1, len(bits)+1):
                for group in combinations(bits, n):
                    increment = sum((-1)**(n-i)*values[initial+sum(u)]
                                    for i in range(n+1) for u in combinations(group, i))
                    for bit in group:
                        expected[bits.index(bit)] += increment/n
            np.testing.assert_allclose(study.shapley(values, bits, initial), expected, atol=1.e-14, rtol=0.)
        rows, terms = study.measured_rows(self.direct)
        for record in terms:
            m = record["mesh"]
            self.assertAlmostEqual(sum(record[k] for k in ("size", "phase", "increment")), record["change"], places=14)
            measured = {r["state"]: r["delta_b2"] for r in rows if r["mesh"] == m}
            self.assertAlmostEqual(record["by_base_sq"]+record["by_increment_sq"],
                                   measured[study.MEASURED[15]]-measured[study.MEASURED[1]], places=14)

    def test_finite_secant(self):
        # Dense two-unknown system with one common restriction for all tiles.
        rng = np.random.default_rng(2119)
        n = len(WT)

        def endpoint():
            S, d, B = rng.normal(size=(3, n, 2, 2))
            S = S@S.swapaxes(1, 2)+np.eye(2)
            y = np.linalg.solve(S.sum(axis=0), d.sum(axis=0))
            z = np.linalg.solve(S.sum(axis=0).T, np.einsum("i,ijk->jk", WT, d))
            field = B+d.swapaxes(1, 2)@y
            return (field, np.broadcast_to(y, d.shape), np.broadcast_to(z, d.shape), np.arange(n), (S, d, B))

        a, b = endpoint(), endpoint()
        terms = difference(a, b)
        self.assertGreater(np.linalg.norm(terms[0]-terms[1]), 1.e-7)
        np.testing.assert_allclose(terms, -difference(b, a)[::-1], rtol=0., atol=1.e-13)
        truth = (b[0]-a[0])[CORE.ravel()].mean(axis=0)
        for by_cell in terms:
            np.testing.assert_allclose(by_cell.sum(axis=0), truth, rtol=0., atol=1.e-13)

    def test_replay_tables(self):
        for name, rows in study.tables(study.DATA).items():
            archived = table(name)
            self.assertEqual(len(archived), len(rows))
            for replay, stored in zip(rows, archived, strict=True):
                self.assertEqual(set(replay), set(stored))
                for k, value in replay.items():
                    if isinstance(value, str):
                        self.assertEqual(value, stored[k])
                    else:
                        self.assertAlmostEqual(value, float(stored[k]), delta=1.e-10*max(1., abs(value)))

    def test_equivalence_and_zones(self):
        rows, effects = study.spatial_controls(self.fields)
        states, _, _ = study.factorial(self.fields, self.direct)
        for rec in effects:
            self.assertAlmostEqual(rec["change"], sum(rec[k] for k in ("core", "shell", "exterior")), places=14)
        for r in rows:
            if r["zone"] in (0, 7):
                mask = 1 if r["zone"] == 0 else r["mask"]
                matches = [s for s in states if s["mesh"] == r["mesh"] and s["method"] == "plus5" and s["mask"] == mask]
                self.assertEqual(len(matches), 1)
                self.assertAlmostEqual(matches[0]["delta_b"], r["delta_b"], places=13)
        self.assertEqual(set(np.unique(study.regional.ZONES)), {1, 2, 4})
        self.assertTrue(np.all(SHELL.ravel()[self.fields["cells"]]))
        _, other = study.independent_reference(self.fields)
        for rec, independent in zip(effects, other, strict=True):
            self.assertAlmostEqual(rec["change"], independent["change"], places=14)
            self.assertAlmostEqual(rec["change"],
                                   sum(independent[k] for k in ("core", "shell", "exterior", "background")), places=14)

    def test_square_controls(self):
        rows = table("corner")
        self.assertEqual(len(rows), 4*len(SAMPLE)+4)
        for grid, m in enumerate(study.MESHES):
            for p in (1, 3, 5, 7):
                signs = [np.count_nonzero(f > 0) for f in rounded_square(m, p)]
                np.testing.assert_array_equal(self.fields["counts"][grid, p, 0], np.tile(signs, (2500, 1)))
        for row in rows:
            m = int(row["mesh"])
            p = int(row["pressure"])
            self.assertLess(float(row["residual"]), 1.e-8)
            self.assertLess(float(row["isotropy"]), 1.e-9)
            self.assertEqual(int(row["p_fluid"]), np.count_nonzero(rounded_square(m, p)[0] > 0))
            self.assertGreater(float(row["k"]), 0.)

    def test_ledger(self):
        rows = table("cost")
        self.assertEqual(len(rows), 168)
        self.assertEqual(sum(int(r["primal"]) for r in rows), 336)
        self.assertEqual(sum(int(r["adjoint"]) for r in rows), 192)
        self.assertEqual(sum(int(r["nblocks"]) for r in rows), 38*len(study.maps()[1]))
        self.assertEqual(sum(int(r["samples"]) for r in rows), 22*len(study.maps()[1]))
        for r in rows:
            for k in ("residual", "adj_residual", "flux", "symmetry"):
                self.assertLess(float(r[k] or 0), 1.e-7)


if __name__ == "__main__":
    unittest.main()
