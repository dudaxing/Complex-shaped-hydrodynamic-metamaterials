"""Algebraic, pairing and stored-field checks, no PDE solves."""
import csv
import unittest

import numpy as np

from . import gap_mechanism as g
from .conc_batch import label
from .conc_inputs import DATA, KEYS


def uniform(a):
    return np.broadcast_to(a, (50, 50, 2, 2)).copy()


def row(x, y, s="N", v="cad", d="circ_conc"):
    c = g._regions(d)[0]
    return dict(device=d, variant=v, scenario=s, method="mac", mesh=16, level=1,
                key=KEYS.get((d, v), "trial"), u=x, blank=y,
                A=x[c].mean(axis=0), B=y[c].mean(axis=0))


class Mechanism(unittest.TestCase):
    def test_exact_scalar_normalization(self):
        eye = uniform(np.eye(2))
        rows = [row(1.5*eye, eye), row(1.75*eye, 1.25*eye, "S")]
        with np.errstate(all="raise"):
            x, = g.tables(rows)["mech_loss"]
        self.assertAlmostEqual(x["D"], .1)
        self.assertAlmostEqual(x["D_core"], -.225)
        self.assertAlmostEqual(x["D_bg"], .325)
        self.assertAlmostEqual(x["D_rim"], .1*48/248)
        self.assertEqual(x["db"], 0.)
        self.assertEqual(x["db_abs_sum"], 0.)
        self.assertEqual(x["D_b"], 0.)

    def test_anisotropy_cancellation_and_zero(self):
        eye = uniform(np.eye(2))
        u = 1.5*eye
        _, rim, bulk = g._regions("circ_conc")
        i, j = (tuple(np.argwhere(x)[0]) for x in (rim, bulk))
        t = np.diag([.25, -.25])
        u[i] += t
        u[j] -= t
        v = u.copy()
        v[j] += t
        with np.errstate(all="raise"):
            out = g.tables([row(u, eye), row(v, eye, "S")])
        a, b = out["mech_state"]
        x, = out["mech_loss"]
        self.assertEqual(a["b"], 0.)
        self.assertAlmostEqual(a["b_cancel"], .5/248)
        self.assertLess(a["cross_b2"], 0.)
        self.assertEqual(a["b_rim"], 0.)
        self.assertAlmostEqual(b["b"], .25/248)
        self.assertAlmostEqual(x["db_norm_bulk"], -.25/248)
        self.assertAlmostEqual(x["db_from_cancel"], .5/248)
        self.assertAlmostEqual(x["db"], .25/248)
        self.assertAlmostEqual(x["D_radius"], 0.)
        self.assertAlmostEqual(x["D_b"], x["D"])

    def test_noncommuting_background_and_step_symmetry(self):
        rng = np.random.default_rng(9)
        cases = []
        for _ in range(2):
            a = uniform([[1.5, .03], [-.08, 1.39]])
            b = uniform([[1., .15], [-.07, .94]])
            x, y = (m+rng.normal(size=m.shape)*.2 for m in (a, b))
            cases.append(g._state(row(x, y)))
        start, end = cases
        p, q = g._step(start, end), g._step(end, start)
        for k in ("D", "db"):
            for i in ("core", "bg"):
                for j in ("rim", "bulk"):
                    name = "_".join([k, i, j])
                    self.assertAlmostEqual(p[name], -q[name])
            self.assertAlmostEqual(p[k], p[k+"_core"]+p[k+"_bg"])
            self.assertAlmostEqual(p[k], p[k+"_bulk"]+p[k+"_rim"])
        # Independent order averaging: replace A first and then B, or vice versa.
        def gain(a, b):
            return np.sqrt(np.linalg.det(a@np.linalg.inv(b)))
        ga = .5*sum(gain(start.A, b)-gain(end.A, b) for b in (start.B, end.B))
        self.assertAlmostEqual(p["D_core"], ga)
        def defect(x):
            a, b = np.linalg.svd(x.C, compute_uv=False)
            return (a-b)/2
        self.assertAlmostEqual(p["db"], defect(end)-defect(start))

    def test_partial_pairs_and_steps(self):
        eye = uniform(np.eye(2))
        obs = [row(a*eye, eye, s, v) for a, v in [(1.4, "fab"), (1.5, "cad"), (1.6, "new")]
               for s in ("N", "s", "S", "r", "R")]
        data = g.tables(obs)
        self.assertEqual([len(data[k]) for k in ("mech_state", "mech_loss", "mech_pair")],
                         [15, 24, 15])
        pairs = g.tables([r for r in obs if r["scenario"] == "S"])["mech_pair"]
        self.assertEqual(len(pairs), 3)
        for x in pairs:
            self.assertEqual(x["delta_D"], "")
            self.assertEqual(x["delta_db"], "")
            self.assertGreater(x["delta_G"], 0.)
            self.assertEqual(list(x), list(data["mech_pair"][0]))

    def test_reject_mismatch(self):
        eye = uniform(np.eye(2))
        r = row(1.5*eye, eye)
        bad = [r, dict(r, scenario="S", key="other"), row(1.4*eye, 1.1*eye, v="fab"),
               row(-np.diag([1., -1.])*eye, eye, v="fab")]
        for x in bad:
            with self.assertRaises(ValueError):
                g.tables([r, x])
        with self.assertRaises(ArithmeticError):
            g.tables([dict(r, A=np.eye(2))])

    def test_stored_m16_three_component_fields(self):
        rows = []
        with np.load(DATA/"conc3d"/"fields.npz", allow_pickle=False) as bank:
            for s, gap in [("N", 0), ("S", 160)]:
                b = bank[label("uniform", "bg", 16, 1600, gap, 1)]
                for d in ("circ_conc", "comp_conc"):
                    for v in ("cad", "fab"):
                        a = bank[label(d, v, 16, 1600, gap, 1)]
                        rows.append(row(a, b, s, v, d))
        t = g.tables(rows)
        x, y = [r for r in t["mech_loss"] if r["variant"] == "cad"]
        self.assertAlmostEqual(x["D"], .027266383, places=9)
        self.assertAlmostEqual(y["D"], .039857797, places=9)
        self.assertLess(x["db_norm_rim"], 0.)
        self.assertLess(x["db_norm_bulk"], 0.)
        self.assertGreater(x["db_from_cancel"], x["db"])
        self.assertGreater(y["db_bulk"], y["db"])
        for p in (r for r in t["mech_pair"] if r["scenario"] == "S"):
            self.assertGreater(p["delta_D"], 0.)
            for q in ("D", "db"):
                self.assertAlmostEqual(p["delta_"+q], p["direct_"+q+"_bulk"]+p["direct_"+q+"_rim"])
                self.assertAlmostEqual(p["delta_"+q], p["delta_"+q+"_core"]+p["delta_"+q+"_bg"])

    def test_cross_mesh_and_assembly_against_existing_points(self):
        from .conc_reversal import fixed_lid

        rows = []
        folder = DATA/"conc3d"
        with (folder/"points.csv").open(encoding="utf8") as f:
            points = {(r["device"], int(r["mesh"]), int(r["level"]), r["scenario"]): r
                      for r in csv.DictReader(f) if r["variant"] == "cad"}
        names = {"N": "nominal", "S": "short160", "R": "raised160"}
        with np.load(folder/"fields.npz", allow_pickle=False) as bank:
            for m, z in ((8, 1), (8, 2), (10, 1), (12, 1), (16, 0), (16, 1)):
                for s, t, gap in (("N", 1600, 0), ("S", 1600, 160), ("R", 1760, 160)):
                    if not z and s == "R":
                        continue
                    def read(dev, tag):
                        x = bank[label(dev, tag, m, t, gap if z else 0, z)]
                        return x if z else fixed_lid(x, gap)
                    blank = read("uniform", "bg")
                    for d in ("circ_conc", "comp_conc"):
                        x = row(read(d, "cad"), blank, s, d=d)
                        rows.append(dict(x, mesh=m, level=z))
        t = g.tables(rows)
        self.assertEqual(len(t["mech_state"]), 34)
        self.assertEqual(len(t["mech_loss"]), 32)
        for r in t["mech_loss"]:
            key = (r["device"], r["mesh"], r["level"])
            a, b = (points[key+(names[r[k]],)] for k in ("start", "scenario"))
            self.assertAlmostEqual(r["D"], float(a["gain"])-float(b["gain"]), places=12)
            self.assertAlmostEqual(r["db"], float(b["b"])-float(a["b"]), places=12)
            for k in ("D", "db"):
                self.assertAlmostEqual(r[k], r[k+"_rim"]+r[k+"_bulk"], places=12)


if __name__ == "__main__":
    unittest.main()
