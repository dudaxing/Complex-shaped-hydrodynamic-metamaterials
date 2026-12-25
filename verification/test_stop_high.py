"""Offline reconstruction of the two spatial failure refinements from unprojected fields."""
import math
import unittest
from itertools import product

import numpy as np
from reproduction import geometry
from . import stop_high as high
from .active_model import DATA, NEW, load, rows
from .fab_panel import read as table


class RefinedGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extra = load(DATA/"stop_shortlist.npz")
        cls.costs = table(DATA/"stop_high_costs.csv")
        with np.load(DATA/"stop_high_fields.npz") as f:
            cls.witness = dict(f)
        cls.tables = high.replay()

    def test_protocol(self):
        self.assertEqual({k: len(v) for k, v in self.tables.items()},
                         {"points": 48, "grid": 14, "effects": 32})
        costs = self.costs
        self.assertEqual(len(costs), 56)
        self.assertEqual(len({(q["mesh"], q["device"], q["variant"]) for q in costs}), len(costs))
        self.assertEqual(sum(int(x["repeated"]) for x in costs), 3)
        for m, total, fresh in ((30, 10, 0), (40, 10, 6), (50, 18, 18), (60, 18, 18)):
            t = [x for x in costs if int(x["mesh"]) == m]
            self.assertEqual(len(t), total)
            self.assertEqual(sum(int(r["new"]) for r in t), fresh)
            self.assertTrue(all(float(x["residual"]) < 1.e-7 for x in t))
            for d in high.CASES:
                z = [x for x in t if x["device"] == d]
                self.assertEqual(sum(x["variant"] == "background" for x in z), 1)
                self.assertEqual(sum(x["variant"] == "inc" for x in z), 1)
                self.assertEqual({x["variant"][5:] for x in z if x["variant"].startswith("next_")},
                                 set(NEW) if m >= 50 else set())
        prior = [r for r in rows("acquired") if r["device"] in high.CASES and
                 r["scenario"] == high.CASES[r["device"]][0] and
                 r["variant"] in high.CASES[r["device"]][1]]
        self.assertEqual(len(prior), 11)
        for r in prior:
            q, = [x for x in self.tables["points"] if
                  (x["key"], x["mesh"], x["scenario"]) == (r["key"], int(r["mesh"]), r["scenario"])]
            for k in high.METRICS:
                self.assertAlmostEqual(q[k], float(r[k]), 10)

    def test_map_and_corruption(self):
        x, y = geometry.unit_centroids_mm()
        shell = geometry.device_region_masks(x, y, "comp_conc")[1]
        np.testing.assert_array_equal(-2*(~shell), high.mac.offsets("comp_conc", "minus2_background"))
        expected = np.repeat([2, -2], 1250).reshape(50, 50)
        np.testing.assert_array_equal(expected, high.mac.offsets("comp_rot", "minus2_gradient"))
        fields = self.witness.copy()
        key = high.name("comp_rot", "inc", 60)
        fields[key] = fields[key].copy()
        fields[key][0, 0, 0, 0] += 1.e-12
        with self.assertRaises(ValueError):
            high.validate(fields, self.costs, self.extra)
        for k, val in (("variant", "inc"), ("map_sha256", "bad"), ("new", 1), ("residual_x", .01)):
            costs = [dict(self.costs[0], **{k: val}), *self.costs[1:]]
            with self.assertRaises(ValueError):
                high.validate(self.witness, costs, self.extra)

    def test_physical_metrics(self):
        # Independent core solve and Cholesky whitening, no eigenvector convention.
        x, y = geometry.unit_centroids_mm()
        speed = 1.624e-6/60/.04/.0016*1.e6
        for q in self.tables["points"]:
            d, v, m = q["device"], q["variant"], q["mesh"]
            core, _, outer = geometry.device_region_masks(x, y, d)
            outer = outer & (np.abs(x) < 1.84) & (np.abs(y) < 1.84)
            bg = self.witness[high.name(d, "background", m)]
            b = bg[outer].reshape(-1, 2)
            target = np.exp(.5) if d.endswith("conc") else np.exp(1j*np.pi/8)
            goal = np.array([[target.real, -target.imag], [target.imag, target.real]])

            def independent(tag):
                a = self.witness[high.name(d, tag, m)]
                c = np.linalg.solve(bg[core].mean(axis=0).T, a[core].mean(axis=0).T).T
                w = np.linalg.solve(np.linalg.cholesky(b.T@b), (a[outer].reshape(-1, 2)-b).T)
                ext = np.linalg.norm(w, 2)
                core_loss = np.linalg.norm(c-goal, 2)
                z = np.trace(c)+1j*(c[1, 0]-c[0, 1])
                gain = np.sqrt(c[0, 0]*c[1, 1]-c[0, 1]*c[1, 0])
                amp = .5*abs(c[0, 0]-c[1, 1]+1j*(c[0, 1]+c[1, 0]))
                if d.endswith("conc"):
                    err = f = abs(gain-target)
                else:
                    err = abs(z/abs(z)-target)
                    f = abs(np.degrees(np.angle(z/target)))
                dp = .00372*1.624e-6/60/(.0008**3*2*a[..., 0, 0].mean())
                return dict(F=f, L=np.hypot(ext, core_loss), E=ext, J=core_loss, b=amp,
                            angle_deg=np.degrees(np.angle(z)), gain=gain, dP_Pa=dp), err

            u, e = independent(v)
            h, f = independent("inc")
            for k in u:
                self.assertAlmostEqual(u[k], q[k], 10)
            dl, df = speed*(u["L"]-h["L"]), speed*(e-f)
            self.assertAlmostEqual(dl, q["DL"], 9)
            self.assertAlmostEqual(df, q["DF"], 9)
            self.assertEqual(q["passed"], int(max(dl, df) <= .1+1.e-9))
            self.assertAlmostEqual(q["margin"], .1-max(dl, df), 9)

    def test_finite_attribution(self):
        for q in self.tables["effects"]:
            d, v = q["device"], q["variant"]
            blocks = [high.parts(d, self.witness, v, m) for m in (q["lower"], q["higher"])]
            corners = {bits: high.value(d, [blocks[b][j] for j, b in enumerate(bits)])
                       for bits in product((0, 1), repeat=3)}
            for j, k in enumerate(("base", "increment", "background")):
                total = 0.
                for bits, x in corners.items():
                    if bits[j]:
                        continue
                    order = sum(bits)
                    y = corners[bits[:j]+(1,)+bits[j+1:]]
                    total += (y-x)*math.factorial(order)*math.factorial(2-order)/6
                self.assertAlmostEqual(q[k], total, 10)
            self.assertAlmostEqual(corners[1, 1, 1]-corners[0, 0, 0], q["delta"], 9)
            self.assertLess(abs(q["residual"]), 1.e-9)
            self.assertAlmostEqual(q["normalized_base"]+q["normalized_increment"], q["delta"], 9)
            self.assertLessEqual(abs(q["delta"]), q["paired_bound"]+1.e-9)

    def test_finite_grid_gate(self):
        for q in self.tables["grid"]:
            z = [r for r in self.tables["points"] if r["key"] == q["key"]]
            upper = max(max(r["DF"], r["DL"]) for r in z)
            ok = [.1+1.e-9 >= max(r["DF"], r["DL"]) for r in z]
            self.assertEqual(q["grids"], len(z))
            self.assertEqual(q["passed"], sum(ok))
            self.assertEqual(q["flip"], int(all(ok) != any(ok)))
            self.assertEqual(q["hi_pass"], int(all(ok[-2:])))
            self.assertAlmostEqual(q["min_margin"], .1-upper)
            self.assertAlmostEqual(q["diff60_50"], z[-1]["DF"]-z[-2]["DF"])
