"""Small algebraic checks of conservative gap and selection bounds."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
import unittest

import numpy as np

from . import gap_bound as g


class Bounds(unittest.TestCase):
    def encloses(self, band, exact):
        self.assertLessEqual(band.lo, exact)
        self.assertGreaterEqual(band.hi, exact)

    def test_arithmetic_and_true_target(self):
        self.encloses(g.scalar("1/3", proved=True), Q(1, 3))
        self.assertEqual(g.target("circ_conc").hi, 1.5)
        with localcontext() as ctx:
            ctx.prec = 60
            self.encloses(g.target("comp_conc"), Decimal(".5").exp())
        tiny = g.scalar(Q(1, 2**1100), proved=True)
        self.assertEqual(tiny.lo, 0.)
        self.assertGreater(tiny.hi, 0.)
        with self.assertRaises(ValueError):
            g.scalar(float("nan"))

    def test_neumann_algebraic_certificate(self):
        a = [[2, 1], [1, 0]]  # symmetric indefinite
        f = [[2, 3], [1, 2]]
        y = [[.75, 1.5], [.125, -1.25]]
        true = [[1, 2], [0, -1]]
        out = [[1, 0], [0, 1]]
        for inverse in ([[0, 1], [1, -2]], [[0, .99], [1, -2.01]]):
            b = g.residual_radius(a, y, f, out, inverse)
            self.assertEqual(b.status, "certified")
            self.encloses(b, np.linalg.norm(np.subtract(true, y), 2))
            self.assertEqual(g.residual_radius(a, true, f, out, inverse).hi, 0.)
        self.assertEqual(g.residual_radius(a, y, f, out, [[0, 0]]*2).status, "unresolved")

    def test_ladder_contracts_or_abstains(self):
        head = [Q(1)-Q(1, 4**k) for k in range(4)]
        b = g.tail(head, .25)
        self.encloses(b, 1.)
        self.assertEqual(b.hi, 1.)
        self.assertEqual(b.status, "conditional")
        self.assertEqual(g.tail(head, .25, proved=True).status, "certified")
        for x in (g.tail(head), g.tail(head, .24), g.tail([1.], .25), g.tail(head, 1.)):
            self.assertEqual(g.compare(x), "undecided")
            self.assertEqual(x.record("F_")["F_hi"], "")
            self.assertEqual(x.status, "unresolved")
        self.assertEqual(g.tail([0., 1., 1.], 0.).lo, 1.)
        self.encloses(g.tail([0., 1., 1.02], 0., errors=[0, .02, .02]), 1.01)
        h = g.matrix_tail([float(x)*np.eye(2) for x in head], .25)
        self.assertEqual(h.hi, 1/64)
        self.assertEqual(h.status, "conditional")

    def test_mixed_remainder_is_needed(self):
        # (1-r^i)*(1-s^j) has an infinite limit of 1.
        a = [[(1-.25**i)*(1-.5**j) for j in (1, 2)] for i in (1, 2)]
        b = g.rectangle(a, .25, .5, mixed=(.25, .5))
        self.assertEqual(b.hi, 1.)
        self.assertEqual(b.status, "conditional")
        self.assertLess(g.rectangle(a, .25, .5, mixed=(0, 0)).hi, 1.)
        self.assertEqual(g.rectangle(a, .25, .5).status, "unresolved")
        self.assertEqual(g.rectangle(a, .25, .5, mixed=(.25, None)).status, "unresolved")
        self.assertEqual(g.rectangle([[1, 2], [3, None]], .5, .5, mixed=(.5, .5)).status,
                         "unresolved")

    def test_geometry_and_stokes(self):
        # Empty slab as both global and local load. Zero trial, unit depth.
        # tau_xz = tau_yz = 1/2-z in their respective load cases.
        self.encloses(g.stokes_radius(.41, 0., 1, depth=1), 1/12)
        self.assertEqual(g.stokes_radius(None, 0., 1).status, "unresolved")
        b = g.geometry_radius(Q(1, 12), 1, depth=1, plate_area=1)
        self.encloses(b, Q(1, 12))
        self.assertEqual(b.status, "conditional")
        self.assertEqual(g.geometry_radius(0., 1).hi, 0.)
        self.assertEqual(g.geometry_radius(None, 1).status, "unresolved")

    def test_open_graph_lifting(self):
        self.assertEqual(g.planar_radius(0., 0., 8, 240).hi, 0.)
        default = g.planar_radius(1.e-12, 2.e-12, 8, 240)
        short = g.planar_radius(1.e-12, 2.e-12, 8, 240, path=800)
        self.assertEqual(default.status, "conditional")
        self.assertGreater(default.hi, short.hi)
        self.assertAlmostEqual(default.hi/short.hi, np.sqrt(400**2/800))
        self.assertEqual(g.planar_radius(None, 1.e-12, 8, 240).status, "unresolved")
        with self.assertRaises(ValueError):
            g.planar_radius(0., 0., 8.5, 240)

    def test_budget_status(self):
        self.assertEqual(g.budget(algebraic=0.).status, "unresolved")
        b = g.budget(algebraic=0., horizontal=.1, vertical=.01, mixed=.001,
                     geometry=.001, model=0., proved=True)
        self.assertEqual(b.status, "certified")
        self.encloses(b, Q(112, 1000))
        cond = g.budget(algebraic=0., horizontal=0., vertical=0., mixed=0.,
                        geometry=g.geometry_radius(.01, 40), model=0., proved=True)
        self.assertEqual(cond.status, "conditional")
        self.assertEqual(g.scalar(1., cond, proved=True).status, "conditional")

    def test_planar_transfer(self):
        k = np.array([[.015, .002], [.002, .014]])
        a = np.array([[.02, .001], [0., .022]])
        eye = np.eye(2)
        def response(u, v):
            return 2*eye/3 + (u-2*eye/3)@np.linalg.solve(eye-.0015*v, .999*eye)
        ref = response(a, k)
        difference = np.linalg.norm(response(a+.0002*eye, k-.001*eye)-ref, 2)
        self.encloses(g.closure_radius(a, .0002, .001, .2), difference)
        self.assertEqual(g.closure_radius(a, .0002, None, 0.).hi, .0002)
        self.assertEqual(g.closure_radius(a, 0., 1., 1.99).status, "unresolved")

    def test_bounds_on_all_positive_orientations_sampled(self):
        c = np.array([[1.39, .05], [-.04, 1.44]])
        f = np.array([[1.53, .07], [-.1, 1.51]])
        b = np.array([[1., .06], [.03, .93]])
        tol = .005
        item = g.metrics(c, b, tol, tol, 1.5)
        pair = g.paired(c, f, b, tol, tol, tol, 1.5)
        rng = np.random.default_rng(823)
        for _ in range(32):
            mats = []
            for x in (c, f, b):
                u = rng.normal(size=x.shape)
                mats.append(x+u*(.99*tol/np.linalg.norm(u, 2)))
            a, d, h = mats
            t = a @ np.linalg.inv(h)
            x = np.sqrt(np.linalg.det(t))
            y = np.sqrt(np.linalg.det(d)/np.linalg.det(h))
            s = np.linalg.svd(t, compute_uv=False)
            self.encloses(item["G"], x)
            self.encloses(item["b"], (s[0]-s[1])/2)
            self.encloses(item["F"], abs(x-1.5))
            self.encloses(pair["separation"], x-y)
            self.encloses(pair["midpoint"], (x+y)/2-1.5)
            self.encloses(pair["delta_F"], abs(x-1.5)-abs(y-1.5))

    def test_shared_background_changes_decision(self):
        c, f, b = [a*np.eye(2) for a in (1.25, 1.125, 1.)]
        paired = g.paired(c, f, b, 0., 0., .125, 1.5, proved=True)
        ac, af = [g.metrics(u, b, 0., .125, 1.5, proved=True) for u in (c, f)]
        self.assertEqual(g.compare(g.rank(ac["G"], af["G"], 1.5)), "undecided")
        self.assertEqual(g.compare(paired["delta_F"]), "negative")
        self.assertEqual(paired["delta_F"].status, "certified")
        self.encloses(paired["delta_F"], Q(-1, 7))
        self.encloses(paired["delta_F"], Q(-1, 9))

    def test_rank_kinks_and_uncertainty(self):
        x = g.Band(1., 2., "conditional")
        y = g.Band(1.25, 1.75, "certified")
        q = g.rank(x, y, 1.5)
        self.assertEqual((q.lo, q.hi), (-.25, .5))
        q = g.rank(g.scalar(1.), g.scalar(2.), y)
        self.assertEqual((q.lo, q.hi), (-.5, .5))
        self.assertEqual(q.status, "conditional")
        for b in [np.eye(2), np.diag([1., -1.])]:
            bad = g.metrics(np.eye(2), b, 0., 1., 1.5)
            self.assertEqual(bad["G"].status, "unresolved")

    def test_overlap_and_transfer(self):
        x, y = g.scalar(1.5, .01), g.scalar(1.25, .02)
        self.assertEqual(g.compare(g.loss(x, y)), "positive")
        self.assertEqual(g.crosscheck(x, y).status, "unresolved")
        self.assertEqual(g.crosscheck(x, x, same_target=False).status, "unresolved")
        self.encloses(g.crosscheck(x, g.transfer(y, g.scalar(.25))), 1.5)
