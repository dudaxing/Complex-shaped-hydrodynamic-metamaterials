"""Distinct checks for the historical concentration audit, with no solver imports."""
from itertools import combinations_with_replacement, product
from math import hypot, sqrt
import unittest

import numpy as np
from scipy.linalg import eigvalsh

from reproduction import geometry
from .neighbor_fields import masks
from .stop_model import read as read_data
from .restore_gain import (DATA, DEVICE, CHAIN, GRIDS, LINE, SOURCES, TAGS, comparisons,
                           decompose, gap_bounds, path, subset, support,
                           transfer, masks as hybrids)


class GainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.layouts, cls.keys = support()
        cls.tables = dict(signed=list(decompose(cls.bank)),
                          path=list(path(cls.bank, cls.layouts, cls.keys)),
                          transfer=list(comparisons(cls.bank)), masks=list(hybrids(cls.bank)))

    def test_archives(self):
        for name, items in self.tables.items():
            saved = read_data(DATA/f"restore_gain_{name}.csv")
            for new, old in zip(items, saved, strict=True):
                self.assertEqual(set(new), set(old))
                for k, value in new.items():
                    if isinstance(value, str):
                        self.assertEqual(value, old[k])
                    else:
                        self.assertAlmostEqual(value, float(old[k]), delta=2.e-10)

    def test_box(self):
        intervals = list(combinations_with_replacement(range(-3, 4), 2))
        for (a, b), (x, y) in product(intervals, repeat=2):
            # Integer bounds include all intersections of the fold lines.
            vals = [abs(i+j)-abs(i) for i in range(a, b+1) for j in range(x, y+1)]
            self.assertEqual(gap_bounds(a, b, x, y), (min(vals), max(vals)))
        with self.assertRaises(ValueError):
            gap_bounds(0., -1., 0., 1.)

    def test_fine_fields(self):
        """Reconstruct both matched norms directly from archived planar responses."""
        core, _, outer = masks(geometry, DEVICE)
        alias = dict(inc="inc", best="lead", hedge="refine",
                     guard="next_guard", refine="next_refine", background="background")
        with np.load(DATA/"stop_high_fields.npz") as spatial, np.load(DATA/"stop_extra_fields.npz") as depth:
            for m, s in product((50, 60), SOURCES):
                def field(v):
                    if s == "minus2_background":
                        return spatial[f"comp_conc__{alias[v]}__M{m}"]
                    return depth[f"comp_conc__d{s[-4:]}__{v}__{m}"]
                bg = field("background")
                b = bg[outer].reshape(-1, 2)
                for v in CHAIN:
                    u = field(v)
                    c = np.linalg.solve(bg[core].mean(axis=0).T, u[core].mean(axis=0).T).T
                    diff = u[outer].reshape(-1, 2)-b
                    e = sqrt(eigvalsh(diff.T@diff, b.T@b)[-1])
                    gain = sqrt(np.linalg.det(c))
                    j = np.linalg.svd(c-np.eye(2)*np.exp(.5), compute_uv=False)[0]
                    q = self.bank[v, m, s]
                    for k, value in (("E", e), ("gain", gain), ("J", j), ("L", hypot(e, j))):
                        self.assertAlmostEqual(value, float(q[k]), 10)

    def test_fold_and_chain(self):
        data = self.tables["signed"]
        self.assertEqual(len(data), 48)
        self.assertEqual(sum(not q["passed"] for q in data), 9)
        for q in data:
            x = self.bank[q["variant"], q["mesh"], q["scenario"]]
            h = self.bank["inc", q["mesh"], q["scenario"]]
            for j in ("L", "F"):
                self.assertAlmostEqual(q["D"+j], q["speed"]*(float(x[j])-float(h[j])), 10)
            parts = ("outer", "gain", "radial", "angular", "anti")
            self.assertAlmostEqual(sum(q[k] for k in parts), q["DL"], 10)
            self.assertAlmostEqual(q["fold"], min(0., 2*q["a"]), 10)
            self.assertGreater(q["a"]+q["q"], 0.)
            self.assertAlmostEqual(q["q_radius"]+q["q_anti"], q["q"], 10)
        for v, m in product(CHAIN[1:], GRIDS):
            group = [q for q in self.tables["path"] if q["mesh"] == m and q["variant"] == v]
            self.assertEqual(len({(q["cells"], q["ndof"], q["nnz"], q["sealed"]) for q in group}), 1)
            for step in group:
                target = next(q["q"] for q in data if q["mesh"] == m and
                              q["scenario"] == step["scenario"] and q["variant"] == v)
                total = sum(q["gain_delta"] for q in self.tables["path"] if q["mesh"] == m
                            and q["scenario"] == step["scenario"] and CHAIN.index(q["variant"]) <= CHAIN.index(v))
                self.assertAlmostEqual(total, target, 10)

    def test_transfer(self):
        data = self.tables["transfer"]
        self.assertEqual(sum(q["group"] == "matched" for q in data), 96)
        self.assertEqual(sum(q["group"] == "other" for q in data), 216)
        for q in data:
            v, m, n, s, t = (q[k] for k in ("variant", "coarse", "fine", "scenario", "anchor"))
            bank = self.bank.copy()
            bank.pop((v, n, s))
            replay = transfer(bank, v, m, n, s, t)
            for j, val in replay.items():
                self.assertEqual(q[j], val)
            if q["group"] == "matched":
                self.assertEqual(q["actual"] <= LINE, q["signed"] <= LINE)
        with self.assertRaises(ValueError):
            transfer(self.bank, "hedge", 30, 40, "height1680", "raised80")

    def test_matched_cost_and_front(self):
        truth = {q["variant"]: q for q in subset("truth")}
        predicted = self.tables["masks"]
        self.assertEqual("".join(TAGS[q["variant"]] for q in predicted if q["chosen"]), "BBBBBGCR")
        paired = subset("points")
        for q in predicted:
            v, mask = q["variant"], q["mask"]
            promote = {s for k, s in zip(mask[1:], SOURCES, strict=True) if k == "1"}
            terms = [(i, s) for w, i, s in self.bank if w == v and (i > 40) == (s in promote)]
            self.assertEqual(len(terms), 114)
            x = [self.bank[v, m, s] for m, s in terms]
            h = [self.bank["inc", m, s] for m, s in terms]
            z = dict(zip(terms, x, strict=True))
            weight = [1.624e6/60/.04/(float(s[-4:]) if s.startswith("height") else 1600.)
                      for _, s in terms]
            # Keep all unpromoted measurements at the original paired values.
            # Recompute the three zero-gap velocity scales independently.
            points = {(int(a["mesh"]), a["scenario"]):a for a in paired if a["variant"] == v}
            for j in ("L", "F"):
                vals = [weight[k]*(float(z[m, s][j])-float(h[k][j])) if s in promote
                        else float(points[m, s]["D"+j]) for k, (m, s) in enumerate(terms)]
                self.assertAlmostEqual(max(vals), q["D"+j], 10)
            self.assertAlmostEqual(sum(float(a["L"])/float(b["L"]) for a, b in zip(x, h, strict=True))/114, q["A"], 11)
            for j in ("N", "W", "S", "X", "K", "hard"):
                self.assertAlmostEqual(q[j], float(truth[v][j]), 11)
            reference = truth["inc"]
            n, w = q["N"]/float(reference["N"]), q["W"]/float(reference["W"])
            s, r, k = q["S"], q["X"], q["K"]
            score = max(n, w, s, r, k)+.30*n+.45*w+.50*s+.19*r+.24*q["A"]+.25*k+.012*(q["DL"]+q["DF"])
            self.assertAlmostEqual(q["score"], score, 11)
            self.assertEqual(q["feasible"], max(q["DF"], q["DL"]) <= LINE)
            if mask == "m000":
                self.assertAlmostEqual(q["score"], float(truth[v]["score"]), 11)
            if mask == "m111":
                self.assertEqual(q["nw"], v in ("hedge", "refine"))
                self.assertTrue(q["front"])
