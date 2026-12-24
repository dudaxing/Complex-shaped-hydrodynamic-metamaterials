"""Offline checks of the complex concentrator fixed-lid reduction."""
import unittest

import numpy as np
from scipy.linalg import eigvalsh
from .balance_comp import (ARMS, DATA, Family, GOAL, MESHES, WALL, DEV, compact,
                           branches, peak, roots)
from .fab_panel import read
from .tol_response import couple
from .guard_growth import score


class CompetitionGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA/"balance_comp_qr.npz", allow_pickle=False) as arrays:
            cls.bank = dict(arrays)
        cls.items = {(a, m, w): f for a in ARMS for m in MESHES
                     for w, f in zip(WALL, branches(cls.bank, a, m), strict=True)}

    def records(self, name):
        return read(DATA/f"balance_comp_{name}.csv")

    def test_reduction_and_derivative(self):
        rng = np.random.default_rng(823)
        u, v = (rng.uniform(.012, .018, (50, 50, 1, 1))*np.eye(2) for _ in range(2))
        f = Family(compact(u, v))
        for gap in (0., 19., 97.5, 160.):
            x = f.evaluate((gap/160)**3)
            y = score(*(couple(z, 2., gap/800) for z in (u, v)))
            for key in ("L", "E", "J", "gain", "b"):
                self.assertAlmostEqual(x[key], y[key], places=11)
        for curve in self.items.values():
            for t in (.1, .55, .9):
                h = 1.e-4
                fd = (curve.evaluate(t+h)["gain"]-curve.evaluate(t-h)["gain"])/(2*h)
                self.assertAlmostEqual(fd, curve.evaluate(t)["d_gain"], delta=2.e-9)
        for t in (-.001, 1.001, np.nan):
            with self.assertRaises(ValueError):
                f.evaluate(t)

    def test_direct_and_curves(self):
        self.assertEqual(len(self.bank), 12)
        choices = {q["device"]: q["tag"] for q in read(DATA/"guard_front.csv") if q["chosen"] == "1"}
        history = {(q["tag"], int(q["mesh"]), q["scenario"]): q for q in read(DATA/"balance_history.csv")
                   if q["device"] == DEV}
        for label, gaps in (("curves", range(0, 161, 4)), ("checks", (0, 20, 40, 80, 120, 160))):
            remaining = {(*key, gap) for key in self.items for gap in gaps}
            for q in self.records(label):
                m, w, a, h = int(q["mesh"]), q["wall"], q["arm"], int(q["gap_um"])
                remaining.remove((a, m, w, h))
                curve = self.items[a, m, w]
                (A, U, *_), (B, V, *_) = curve.fields((h/160)**3)
                D = U-V
                C = np.linalg.solve(B.T, A.T).T
                E = np.sqrt(eigvalsh(D.T@D, V.T@V)[1])
                J = np.sqrt(eigvalsh((C-GOAL*np.eye(2)).T@(C-GOAL*np.eye(2)))[1])
                self.assertAlmostEqual(E, float(q["E"]), places=11)
                self.assertAlmostEqual(J, float(q["J"]), places=11)
                self.assertAlmostEqual(np.hypot(J, E), float(q["L"]), places=11)
                self.assertAlmostEqual(np.sqrt(np.linalg.det(C)), float(q["gain"]), places=11)
                if label == "checks":
                    self.assertLess(float(q["error"]), 1.e-10)
                    if h in (0, 160):
                        s = w if h == 0 else "short160" if w == "nominal" else "plus5_short160"
                        old = history[choices[DEV] if a == "guard" else a, m, s]
                        self.assertEqual(q["key"], old["key"])
                        for k in ("E", "L", "J", "gain", "b"):
                            self.assertAlmostEqual(float(old[k]), float(q[k]), places=10)
            self.assertFalse(remaining)

    def test_enclosures(self):
        solved = self.records("peaks")
        self.assertEqual(len(solved), len(self.items))
        for q in solved:
            f = self.items[q["arm"], int(q["mesh"]), q["wall"]]
            lo, hi = float(q["lower"]), float(q["upper"])
            self.assertTrue(0 <= hi-lo <= 1.e-8)
            self.assertAlmostEqual(max(f.evaluate(t)["L"] for t in (0., 1.)), lo, places=11)
            for t in np.linspace(.1, .9, 13):
                self.assertLessEqual(f.evaluate(t)["L"], hi+1.e-12)
                bound = f.bound(t, .072)
                for lead in (1., -1.):
                    self.assertLessEqual(abs(f.evaluate(t+lead*.072)["L"]-f.evaluate(t)["L"]), bound)
        peak_again = peak(self.items["guard", 40, "nominal"])
        self.assertLessEqual(peak_again["upper"]-peak_again["lower"], 1.e-8)
        switched = self.records("switches")
        self.assertEqual(len(switched), 9)
        for q in switched:
            a, b = branches(self.bank, q["arm"], int(q["mesh"]))
            pure = q["comparison"] == "pure_plus"
            def diff(h):
                t = (float(h)/160)**3
                return a.evaluate(t)["L"]-b.evaluate(0. if pure else t)["L"]
            self.assertLess(diff(q["low_um"])*diff(q["high_um"]), 0.)
            self.assertLess(abs(diff(q["switch_um"])), 1.e-10)
        a, b = branches(self.bank, "joint", 30)
        self.assertEqual(roots(a, b.evaluate(0.)["L"]), [])

    def test_frozen_bands(self):
        checks = self.records("bands")
        self.assertEqual(len(checks), 6)
        for q in checks:
            a, b = branches(self.bank, q["arm"], int(q["mesh"]))
            n, s = a.evaluate(0.), a.evaluate(1.)
            p, x = b.evaluate(0.), b.evaluate(1.)
            self.assertAlmostEqual(float(q["int_gain"]), x["gain"]-p["gain"]-s["gain"]+n["gain"])
            self.assertLess(float(q["overlap"]), 0.)
            self.assertAlmostEqual(float(q["overlap"]), float(q["plus_hi"])-float(q["short_lo"]))
            for prefix, condition, target in (("plus", p, "tau_p"), ("short", s, "tau_s")):
                for suffix in ("lo", "hi"):
                    gain = float(q[prefix+"_"+suffix])-n["gain"]+condition["gain"]
                    phi = np.radians(condition["angle_deg"])
                    u = np.hypot(gain, condition["b"])*np.exp(1j*phi)
                    L = np.hypot(condition["E"], abs(u-GOAL)+condition["b"])
                    self.assertAlmostEqual(L, float(q[target]), places=11)


if __name__ == "__main__":
    unittest.main()
