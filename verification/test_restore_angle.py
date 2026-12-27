"""Independent calculations for the signed angle and gap-closure study."""
import unittest
import numpy as np
from scipy.optimize import linprog
from . import restore_angle as a
from .tol_response import couple


def theta(c):
    u, _, vt = np.linalg.svd(c)
    r = u @ vt
    if np.linalg.det(r) <= 0:
        raise ArithmeticError("Polar rotation undefined")
    return np.degrees(np.arctan2(r[1, 0], r[0, 0])) - 22.5


class Rotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(a.WITNESS, allow_pickle=False) as f:
            cls.bank = dict(f)
        cls.tables = a.results(cls.bank)
        cls.ctrl = a.observations()

    def test_reproduction(self):
        a.verify(self.tables)
        self.assertEqual(len(self.tables["limits"]), 812)
        self.assertEqual(len(self.tables["drift"]), 42)
        for (v,m),q in self.ctrl.items():
            c = a.matrix(q)
            self.assertAlmostEqual(theta(c), a.signed(a.polar(c)), 10)
            self.assertAlmostEqual(abs(theta(c)), float(q["F"]), 10)
        self.assertEqual([r["count"] for r in self.tables["overlap"][-3:]], [124,95,85])
        bank = dict(self.bank)
        bank["guard_40"] = bank["guard_40"] + 1.e-6
        with self.assertRaises(AssertionError):
            a.cores(bank)

    def test_integrated_drift(self):
        core = a.cores(self.bank)
        nodes, weights = np.polynomial.legendre.leggauss(12)
        for r in self.tables["drift"]:
            v, m, n = r["variant"], r["first"], r["last"]
            z0, z1, f0, f1 = [core[x,j].sum() for x,j in
                              ((v,m),(v,n),(a.FAB,m),(a.FAB,n))]
            total, common = 0., 0.
            for t,w in zip((nodes+1.)/2.,weights/2.,strict=True):
                z = z0+t*(z1-z0)
                f = f0+t*(f1-f0)
                total += w*((z1-z0)/z - (f1-f0)/f).imag
                common += w*((f1-f0)/z - (f1-f0)/f).imag
            self.assertAlmostEqual(np.degrees(total), r["relative_drift"], 11)
            self.assertAlmostEqual(np.degrees(common), r["common"], 11)
            self.assertLessEqual(r["remainder"],r["bound"]+1.e-12)
            self.assertAlmostEqual(r["differential"],r["trace"]+r["skew"],11)
        with self.assertRaises(ValueError):
            a.kernel(1., -1.)

    def test_phase_projection(self):
        """Generic LP for the max-min reserve, independently of pair elimination."""
        data = a.panel()
        models = dict(common=lambda m:0., affine=lambda m:40./m-1., split=lambda m:float(m>=50))
        truth = {q["variant"]:q for q in a.rows("truth") if q["device"]==a.D}
        for v in a.ALL:
            trial = a.recheck(data,v,dict.fromkeys(a.GRIDS,0.))
            for k in ("hard","DL","DF"):
                self.assertAlmostEqual(trial[k],float(truth[v][k]),10)
        for r in self.tables["correction"]:
            g = models[r["model"]]
            mat, rhs = [], []
            for q in self.tables["limits"]:
                if q["variant"] != r["variant"]:
                    continue
                m = q["mesh"]
                mat.extend([[1.,g(m),1.],[-1.,-g(m),1.]])
                rhs.extend([q["hi"],-q["lo"]])
            lp = linprog([0.,0.,-1.],A_ub=mat,b_ub=rhs,bounds=(None,None),method="highs")
            self.assertTrue(lp.success)
            self.assertAlmostEqual(r["reserve"],-lp.fun,9)
        counts = [sum(r["passed"] for r in self.tables["correction"] if r["model"]==name)
                  for name in models]
        self.assertEqual(counts, [0,2,6])
        self.assertTrue(all(q["deficit"]>0. for q in self.tables["separation"]))

    def test_inverse(self):
        target = a.rotate(np.eye(2), 22.5)
        data = a.panel()
        for r in self.tables["limits"]:
            if r["mesh"] >= 50:
                continue
            old = data[r["variant"],r["mesh"],r["scenario"]]
            x = a.matrix(old)
            for sign in (-1.,1.):
                y = a.rotate(x, sign*r["lcap"] - theta(x))
                j = np.linalg.svd(y-target, compute_uv=False)[0]
                measured = np.hypot(j, float(old["E"]))
                self.assertAlmostEqual(measured, r["max_L"], 10)
        with self.assertRaises(ArithmeticError):
            a.phase_limit(2*np.eye(2), 0., .99)

    def test_gap(self):
        mask = a.regions()[0]
        table = self.tables["closure"]
        stats = {(m,v):(bg,b,x,k) for m,v,bg,b,x,k,_ in a.fine_stats()}
        with np.load(a.DATA/"stop_extra_fields.npz",allow_pickle=False) as f:
            for r in table:
                m, v = r["mesh"], r["variant"]
                bg,b,x,k = stats[m,v]
                raw = f[f"comp_rot__nominal__{v}__{m}"]
                q = couple(raw,2.,.2)[mask].mean(axis=0)/2.
                np.testing.assert_allclose(q,a.closed(x,k),rtol=1.e-12,atol=1.e-14)
                self.assertAlmostEqual(theta(np.linalg.solve(b.T,q.T).T),r["short"],10)
                if r["condition"]=="strict_H":
                    self.assertFalse(r["phase_possible"])
                    if m==50:
                        self.assertGreater(r["excluded_radius"], 10.*r["max_distance"])
                    else:
                        self.assertEqual(r["excluded_radius"], 0.)
                else:
                    self.assertTrue(r["phase_possible"])
                for u in (r["lo"],r["hi"]):
                    z = a.rotate(x,u)
                    nominal = theta(z @ np.linalg.inv(bg))
                    short = theta(a.closed(z,k) @ np.linalg.inv(b))
                    self.assertLess(min(abs(abs(nominal)-r["max_nominal"]),
                                        abs(abs(short)-r["max_short"])), 1.e-10)

    def test_bound(self):
        """Probe a continuum of perturbed mobilities at the nominal cap."""
        table = self.tables["closure"]
        rng = np.random.default_rng(1172)
        for m,v,bg,b,x,k,_ in a.fine_stats():
            if v==a.FAB:
                continue
            r, = [q for q in table if q["variant"]==v and q["mesh"]==m
                  and q["condition"]=="strict_H"]
            target = a.rotate(np.eye(2),22.5)
            for _ in range(24):
                p = rng.normal(size=(2,2))
                c = target + .99*r["max_L"]*p/np.linalg.norm(p,2)
                if abs(theta(c))>r["max_nominal"]:
                    c = a.rotate(c, -theta(c))
                self.assertLessEqual(np.linalg.norm(c-target,2),r["max_L"]+1.e-12)
                d = rng.normal(size=(2,2))
                d = (d+d.T)*1.e-5
                z = a.closed(c@bg,k+d)@np.linalg.inv(b)
                f = (a.polar(z)*np.exp(-1j*np.radians(22.5-r["max_short"]))).imag
                self.assertLessEqual(f, r["bound"]+r["lip"]*np.linalg.norm(d,2)+1.e-12)


if __name__ == "__main__":
    unittest.main()
