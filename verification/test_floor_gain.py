"""Independent replay of the gap-gain switch using the original core mobility law."""
from fractions import Fraction
from math import comb, exp, sqrt
import unittest

import numpy as np

from . import floor_gain as model
from .fab_panel import DATA, read


def response(arr, t):
    # Solve the original equations separately rather than using determinant polynomials.
    core = []
    for K, A in (arr[:2], arr[2:]):
        a = t/1000.
        R = (1-a)*np.linalg.solve(np.eye(2)-3*a*K, np.eye(2))
        core.append(A@R+(a/3)*(np.eye(2)-3*K@R))
    C = np.linalg.solve(core[1].T, core[0].T).T
    return sqrt(np.prod(np.linalg.svd(C, compute_uv=False)))


class GainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = model.coefficients()

    def test_published(self):
        for label, rows in model.generate().items():
            table = read(DATA/f"floor_gain_{label}.csv")
            self.assertEqual(len(table), len(rows))
            for old, new in zip(table, rows, strict=True):
                self.assertEqual(set(old), set(new))
                for k, value in new.items():
                    if isinstance(value, str):
                        self.assertEqual(old[k], value)
                    else:
                        self.assertAlmostEqual(float(old[k]), value, delta=1.e-12)

    def test_gain_and_slope(self):
        self.assertEqual(len(self.bank), 16)
        checks = {k: read(DATA/f"balance_{k}_checks.csv") for k in ("comp", "switch")}
        for (arm, m, wall), arr in self.bank.items():
            p, q, beta = model.proof(arr)
            self.assertLess(max(beta), 0)
            table = checks["switch" if arm == "balance" else "comp"]
            expected = [r for r in table if r["arm"] == arm and r["wall"] == wall and int(r["mesh"]) == m]
            self.assertEqual(len(expected), 6)
            for r in expected:
                t = (float(r["gap_um"])/160)**3
                g = response(arr, t)
                self.assertAlmostEqual(float(r["gain"]), g, delta=1.e-11)
                self.assertAlmostEqual(float(r["d_gain"]), g*model.log_deriv(p, q, t), delta=1.e-11)
            for j in range(17):
                t = Fraction(j, 16)
                g = response(arr, float(t))
                self.assertAlmostEqual(g, model.gain(p, q, t), delta=1.e-12)
                b = sum(comb(6, i)*t**i*(1-t)**(6-i)*beta[i] for i in range(7))
                deriv = float(b/model.at(q, t)**2)/(2*g)
                d = 1.e-4
                td = float(t)
                numeric = (response(arr, td+d)-response(arr, td-d))/(2*d)
                self.assertAlmostEqual(deriv, numeric, delta=1.e-9)
            self.assertIsNone(model.max_gap(p, q, 2.))
            self.assertEqual(model.max_gap(p, q, 1.), (160., 160.))

    def test_compressed_interface(self):
        with np.load(DATA/"balance_continuous.npz", allow_pickle=False) as bank:
            count = 0
            for key in bank.files:
                if not key.startswith(("comp_conc_", "circ_conc_")):
                    continue
                a = bank[key]
                item = model.verify_gain(a)
                self.assertLess(item["beta_max"], 0)
                self.assertLessEqual(item["beta_min"], item["beta_max"])
                self.assertGreater(item["g0"], item["g160"])
                for col, t in (("g0", 0.), ("g160", 1.)):
                    self.assertAlmostEqual(item[col], response(a[:8, :2].reshape(4, 2, 2), t))
                count += 1
        self.assertEqual(count, 16)
        a[4:8] = a[:4]
        with self.assertRaises(ArithmeticError):
            model.verify_gain(a)
        with self.assertRaises(ValueError):
            model.verify_gain(a[:8])

    def test_census_and_decomposition(self):
        rows = model.catalogue()
        self.assertEqual(len(rows), 30)
        for m in model.MESHES:
            records = [r for r in rows if r["mesh"] == m]
            self.assertEqual(len({r["key"] for r in records}), 15)
            self.assertEqual(min(records, key=lambda q: q["F_short"])["tag"], "joint")
            eligible = [r for r in records if r["previous_feasible"] == 1]
            self.assertEqual(min(eligible, key=lambda q: q["F_short"])["tag"], "local")
            for q in records:
                self.assertAlmostEqual(abs(q["bias"]+q["drift"]), q["F_short"])
        for r in read(DATA/"floor_gain_split.csv"):
            a, b = [self.bank[k, int(r["mesh"]), r["wall"]] for k in (r["reference"], "balance")]
            self.assertAlmostEqual(response(b, 1)-response(a, 1),
                                   sum(float(r[k]) for k in ("delta_nominal", "by_core", "by_bulk")), places=11)
            changes = [response([k, v, *a[2:]], 1)-response([k, v, *a[2:]], 0)
                       for k in (a[0], b[0]) for v in (a[1], b[1])]
            diff = changes[0]-changes[1]-changes[2]+changes[3]
            self.assertAlmostEqual(float(r["by_core"]), changes[1]-changes[0]+diff/2, places=11)
            self.assertAlmostEqual(float(r["by_bulk"]), changes[2]-changes[0]+diff/2, places=11)

    def test_intervals(self):
        q = read(DATA/"balance_direct.csv")
        for r in read(DATA/"floor_gain_steps.csv"):
            m = int(r["mesh"])
            arr = self.bank["balance", m, "nominal"]
            a, b = map(float, (r["gap_low"], r["gap_high"]))
            self.assertTrue(0 <= a <= b <= 160 and b-a < 3.e-9)
            self.assertAlmostEqual(float(r["cap_F"])+float(r["min_gain"]), exp(.5), places=12)
            self.assertAlmostEqual(response(arr, (a/160)**3), float(r["min_gain"]), delta=3.e-12)
            x, = [z for z in q if z["device"] == model.DEV and z["tag"] == "local"
                  and int(z["mesh"]) == m and z["scenario"] == "plus5"]
            y, = [z for z in q if z["device"] == model.DEV and z["tag"] == "fab"
                  and int(z["mesh"]) == m and z["scenario"] == "plus5"]
            g = float(x["gain"])+float(r["available"])
            amp, b0, theta = np.hypot(g, float(x["b"])), float(x["b"]), np.radians(float(x["angle_deg"]))
            J = abs(amp*np.exp(1j*theta)-exp(.5))+b0
            self.assertAlmostEqual(np.hypot(float(x["E"]), J), float(y["L"]), places=11)


if __name__ == "__main__":
    unittest.main()
