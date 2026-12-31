"""Independent polynomial integration and source-layout checks, no PDE solves."""
from fractions import Fraction as Q
import math
import unittest

import numpy as np

from . import gap_energy as g
from .conc_batch import label
from .conc_inputs import DATA, KEYS, case


class Energy(unittest.TestCase):
    def test_single_strip_and_open_side(self):
        w, t = Q(2, 5), Q(2)
        x, d = np.polynomial.legendre.leggauss(4)
        y, z = np.meshgrid((1+x)*float(w)/2, (1+x)*float(t)/2)
        wt = np.outer(d, d)*float(w*t)/4
        for free in (False, True):
            b = float(w)*(2 if free else 1)
            f, h = y*(b-y)/2, z*(float(t)-z)/2
            rhs = np.sum(wt*f*h)
            stiffness = np.sum(wt*((f*(float(t)/2-z))**2+(h*(b/2-y))**2))
            ref = g._channel(w, free, t)
            self.assertAlmostEqual(rhs**2/stiffness, float(ref), places=14)
            if free:
                self.assertEqual(ref*2, g._channel(2*w, False, t))

    def test_coupled_gap_and_tunnel_shear(self):
        # 50 strips of width .4; independently assemble the two amplitude system.
        t, width, gap = 2., .4, .2
        slits = ((Q(2, 5), False),)*50
        out = g._energy(slits, Q(1, 4), Q(2), Q(1, 5))
        x, d = np.polynomial.legendre.leggauss(4)
        y, z = np.meshgrid((1+x)*width/2, (1+x)*gap/2+t-gap)
        mix = np.sum(np.outer(d, d)*width*gap/4*y*(width-y)/2*(t/2-z)*(t-gap/2-z))
        rhs = np.array([width**3/12*t**3/12, gap**3/12])
        stiffness = [[rhs[0]*(t**2+width**2)/10, mix], [mix, rhs[1]]]
        self.assertAlmostEqual(out["K_lower_joint"], rhs@np.linalg.solve(stiffness, rhs), places=14)
        self.assertGreater(out["K_lower_joint"], out["K_lower_split"])
        self.assertLess(out["K_lower_joint"], out["K_full_channel"]+out["K_tip_only"])
        self.assertEqual(g.DRIVE, Q(6293, 32000))
        self.assertLessEqual(out["dP_lo"], g.DRIVE/(Q(1, 2)+Q(1, 6000)))
        self.assertEqual(g._energy((), Q(1), Q(2), Q(1, 5))["K_lo"],
                         g._round(Q(1, 1500), False))

    def test_wall_flux_integral(self):
        # Integrate the four sectors after reduction to the radial coordinate.
        x, d = np.polynomial.legendre.leggauss(64)
        for r in (Q(1, 16), Q(1, 4), Q(3, 8)):
            a, b = float(r), .5
            z = (x+1)*(b-a)/2+a
            val = np.dot(d, z**3*(b*b/z**2-1)**2)*(b-a)/2*8/3
            bound = float(g._wall(int(r*g.SCALE)))
            self.assertGreaterEqual(bound+1.e-14, val)
            self.assertLess(bound-val, 1.e-10)

    def test_profile_orientation_and_rejection(self):
        params = (.6, .2, math.pi/2)+(0.,)*6
        _, p = g._profile(0, params)
        for half, lo, hi in zip((.1, .3), p.lo, p.hi, strict=True):
            self.assertLessEqual(lo/g.SCALE, -half)
            self.assertGreaterEqual(hi/g.SCALE, half)
            self.assertLess(hi/g.SCALE-half, 1.e-6)
        self.assertLessEqual(p.area, .12)
        self.assertLessEqual(p.radius/g.SCALE, .1)
        q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.int64)*(g.SCALE//4)
        with self.assertRaises(ValueError):
            g._fan(np.vstack([q, q]))
        with self.assertRaises(ValueError):
            g._fan(q[::-1])
        with self.assertRaises(ValueError):
            g._rotation(2.01)

    def test_rotated_lattice_swaps_axes(self):
        sid, p = case("circ_conc", "bg")
        p[..., :2] = [.65, .25]
        a = g.bounds((sid, p), "N")
        p[..., 2] = math.pi/2
        b = g.bounds((sid, p), "N")
        x, y = a["polygon", "x"], a["polygon", "y"]
        self.assertGreater(x["K_lo"], y["K_lo"])
        self.assertAlmostEqual(x["K_lo"], b["polygon", "y"]["K_lo"], places=7)
        self.assertAlmostEqual(y["K_lo"], b["polygon", "x"]["K_lo"], places=7)
        self.assertEqual(x["n_strips"], 51)

    def test_real_geometry_and_saved_response(self):
        d, v = "circ_conc", "cad"
        meta = dict(device=d, tag=v, key=KEYS[d, v])
        layout = {d: {v: (meta, case(d, v), None)}}
        rows = []
        with np.load(DATA/"conc3d"/"fields.npz", allow_pickle=False) as bank:
            for s, gap in (("N", 0), ("S", 160)):
                rows.append(dict(meta, variant=v, scenario=s, method="mac", mesh=16, level=1,
                                 u=bank[label(d, v, 16, 1600, gap, 1)]))
        results = g.tables(rows, layout)
        self.assertEqual(len(results["energy_bounds"]), 8)
        self.assertEqual(len(results["energy_compare"]), 4)
        for r in results["energy_compare"]:
            self.assertEqual((r["within_envelope"], r["within_polygon"]), (1, 1))
        for r in results["energy_bounds"]:
            self.assertGreater(r["K_lo"], 0.)
            self.assertLess(r["K_hi"], r["K_vertical"])
            if r["scenario"] == "N" and r["domain"] == "polygon" and r["axis"] == "x":
                self.assertAlmostEqual(r["K_lo"], .0038431467, places=8)
                self.assertAlmostEqual(r["K_hi"], .12664277, places=7)
                self.assertAlmostEqual(r["dP_hi"], 51.170633, places=5)
        with self.assertRaises(ValueError):
            g.tables([dict(rows[0], key="wrong")], layout)


if __name__ == "__main__":
    unittest.main()
