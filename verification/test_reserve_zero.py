"""Regression and independent scalar checks for the Bridge transfer diagnosis."""
import cmath
from itertools import combinations, permutations, product
import math
import unittest

import numpy as np
from . import reserve_zero as z
from . import reserve_zero_mac as m
from .test_guard_search import by, digest, layouts, metrics, records
from .test_bridge_search import centers


def admitted(parts):
    return int(sum(parts[:4]) <= .10+1.e-9 and parts[4] <= 1+1.e-10)


def eq(d, k, q):
    x = float(q[k])
    return abs(1-cmath.exp(1j*math.radians(x))) if d.endswith("rot") and k == "F" else x


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.t = z.summaries()

    def test_nested(self):
        self.assertEqual(len(self.pairs), 6156)
        self.assertEqual(tuple(map(len, z.LAYERS.values())), (18, 34, 36, 38, 114))
        self.assertEqual(len(z.UNKNOWN), 76)
        for i, j in zip(list(z.LAYERS.values())[:-1], list(z.LAYERS.values())[1:], strict=True):
            self.assertTrue(set(i) < set(j))
        table = self.t["transfer"]
        self.assertEqual(len({q["key"] for q in table}), 36)
        for q in table:
            self.assertEqual(admitted([q[k] for k in z.AXES]), q["recheck_ok"])
            self.assertAlmostEqual(q["training_margin"]-q["expansion"], q["final_margin"])
            for k in ("support", "extension"):
                self.assertGreaterEqual(q[k], 0.)
            d, v = q["device"], q["variant"]
            for stage, k in (("train", "T"), ("audit19", "C"), ("recheck", "D")):
                block = [self.pairs[d, v, *i] for i in z.LAYERS[stage]]
                self.assertEqual({r["key"] for r in block}, {q["key"]})
                self.assertAlmostEqual(max(r[j] for j in ("DL", "DF") for r in block), q[k])
                self.assertEqual(sum(r["method"] == "prediction" for r in block), 76 if k == "D" else 0)
        expected = dict(bridge=(10, 10, 10, 8, 3, 1), plain=(10, 10, 10, 10, 6, 1),
                        zero=(9, 9, 9, 9, 9, 2))
        for a, counts in expected.items():
            rows = by(table, arm=a)
            self.assertEqual(tuple(sum(q[k] for q in rows)
                                   for k in (*[name+"_ok" for name in z.LAYERS], "recheck_zero")), counts)

    def test_two_way(self):
        table = self.t["rank"]
        self.assertEqual(len(table), 72)
        self.assertEqual(sum(q["native"] for q in table), 36)
        for q in by(table, native=1):
            row, = by(self.t["transfer"], device=q["device"], arm=q["arm"], slot=q["slot"])
            self.assertEqual((q["key"], q["P"], q["feasible"]), (row["key"], row["P"], row["native"]))
        self.assertEqual(sum(not q["observed"] for q in by(table, native=0) if q["arm"] != "plain"), 16)
        for q in self.t["effects"]:
            rows = by(table, device=q["device"], slot=q["slot"])
            for name in ("P", "score", "feasible"):
                x, y, u, v = (float(by(rows, arm=a, eps=e)[0][name])
                              for a, e in product(("bridge", "zero"), (.1, 0.)))
                self.assertAlmostEqual(q[name+"_rank"], ((y-x)+(v-u))/2)
                self.assertAlmostEqual(q[name+"_path"]+q[name+"_rank"], v-x)
                self.assertAlmostEqual(q[name+"_total"], v-x)
        for d in z.ORDER:
            out = [q for q in self.t["transfer"] if q["device"] != d]
            n = lambda a: sum(q["recheck_ok"] for q in by(out, arm=a))
            self.assertGreaterEqual(n("zero")-n("bridge"), 4)
            self.assertGreaterEqual(n("zero")-n("plain"), 2)

    def test_all_orders(self):
        keys = z.AXES
        self.assertEqual(len(self.t["allocation"]), 24)
        for q in self.t["allocation"]:
            rows = by(self.t["transfer"], device=q["device"], slot=q["slot"])
            x, y = ([by(rows, arm=a)[0][j] for j in keys] for a in (q["base"], "zero"))
            sums = np.zeros(5)
            for order in permutations(range(5)):
                temp = x.copy()
                for j in order:
                    prev = admitted(temp)
                    temp[j] = y[j]
                    sums[j] += admitted(temp)-prev
            np.testing.assert_allclose(sums/120., [q[j] for j in keys], rtol=0., atol=1.e-12)
            self.assertEqual(q["difference"], admitted(y)-admitted(x))

    def test_conditional_bounds(self):
        self.assertEqual(len(self.t["margins"]), 27*76*2)
        best = {}
        for q in self.t["margins"]:
            k = q["arm"], q["device"], q["variant"]
            best[k] = min(best.get(k, math.inf), q["slack"])
        for q in self.t["stress"]:
            eligible = [v for k, v in best.items() if k[0] == q["arm"]]
            hi, lo = q["eta"], -q["eta"]
            self.assertEqual((q["guaranteed"], q["possible"]),
                             (sum(v-hi >= 0 for v in eligible), sum(v-lo >= 0 for v in eligible)))
        self.assertEqual({q["arm"]: (q["guaranteed"], q["possible"])
                          for q in by(self.t["stress"], eta=.02)},
                         dict(bridge=(2, 7), plain=(3, 7), zero=(9, 9)))

    def test_minimum_cover(self):
        self.assertEqual(z.minimum({}), [()])
        self.assertEqual(z.minimum({"a": {1, 2}, "b": {2, 3}, "c": {1, 3}}),
                         [("a", "b"), ("a", "c"), ("b", "c")])
        screen = {(q["device"], q["variant"]) for q in self.t["transfer"]
                  if q["audit19_ok"] and not q["recheck_ok"]}
        self.assertEqual(len(screen), 9)
        rows = self.t["cover"]
        blocks = {(q["device"], q["scenario"]): {(q["device"], v) for v in q["covered"].split("|")}
                  for q in rows}
        self.assertEqual(len(blocks), 14)
        chosen = {k for k, r in zip(blocks, rows, strict=True) if r["scheduled"]}
        self.assertEqual(len(chosen), 4)
        self.assertEqual(set.union(*(blocks[k] for k in chosen)), screen)
        self.assertFalse(any(set.union(*(blocks[k] for k in combo)) >= screen
                             for combo in combinations(blocks, 3)))

    def test_incumbent_uncertainty(self):
        for angle, change in product((.1, 2., 90., 175.), (-.001, 0., .001)):
            y = z.endpoint("comp_rot", "F", angle, change)
            self.assertAlmostEqual(eq("comp_rot", "F", {"F": y})-eq("comp_rot", "F", {"F": angle}),
                                   change, delta=1.e-12)
        self.assertEqual(z.endpoint("comp_rot", "F", 180., .01), 180.)
        self.assertEqual(z.endpoint("comp_rot", "F", .001, -.01), 0.)
        self.assertEqual(z.endpoint("circ_conc", "F", .001, -.01), 0.)
        self.assertEqual(len(self.t["absolute"]), 33)
        for arm in z.ARMS:
            q = by(self.t["absolute"], arm=arm)
            initial = sum(x["recheck_ok"] for x in by(self.t["transfer"], arm=arm))
            self.assertEqual((q[0]["guaranteed"], q[0]["possible"]), (initial, initial))
            for r in q:
                corresponding, = by(self.t["stress"], arm=arm, eta=r["eta"])
                self.assertEqual((r["guaranteed"], r["possible"]),
                                 (corresponding["guaranteed"], corresponding["possible"]))
            for a, b in zip(q[:-1], q[1:], strict=True):
                self.assertLess(a["eta"], b["eta"])
                self.assertLessEqual(b["guaranteed"], a["guaranteed"])
                self.assertGreaterEqual(b["possible"], a["possible"])
                self.assertAlmostEqual(b["per_response"], .5*b["eta"])


class Falsification(unittest.TestCase):
    def test_fields(self):
        archive = records("reserve_zero_mac")
        layouts_by_id = {**centers(), **layouts("bridge_shortlist")}
        support = {(d, s, v, mesh): reuse for d, s, v, reuse in m.routes() for mesh in (30, 40)}
        self.assertEqual((len(archive), len(support)), (52, 52))
        self.assertEqual(sum(not row["reused"] for row in archive), 32)
        self.assertEqual(sum(not row["reused"] and row["variant"] in ("inc", m.BG)
                             for row in archive), 4)
        by_state, codes = {}, {}
        for row in archive:
            d, s, v, mesh = row["device"], row["state"], row["variant"], int(row["mesh"])
            self.assertEqual(support.pop((d, s, v, mesh)), row["reused"])
            if row["reused"]:
                self.assertIn(row["reused"], ("inc", m.BG, "elite", "buffer"))
            if v != m.BG:
                self.assertEqual(row["key"], digest(*layouts_by_id[d, v]))
            for k in ("map_sha256", "identity", "field_sha256", "key"):
                self.assertRegex(row[k], r"^[0-9a-f]{64}$")
            for k, cache in (("map_sha256", by_state), ("identity", codes)):
                self.assertEqual(cache.setdefault((d, s), row[k]), row[k])
            self.assertEqual((int(row["height_um"]), int(row["gap_um"]), float(row["drag"])), (1600, 0, 3.))
            self.assertTrue(0 <= float(row["residual"]) < 1.e-7)
            self.assertTrue(0 <= int(row["sealed"]) < (50*mesh)**2 and 0 < int(row["ndof"]) <= int(row["nnz"]))
            for k in ("seconds", "peak_mib"):
                self.assertTrue(0 < float(row[k]) < np.inf)
        self.assertFalse(support)
        self.assertEqual(len(by_state), 4)

    def test_mac_deltas(self):
        raw = records("reserve_zero_direct")
        look = {(q["device"], q["scenario"], q["variant"], int(q["mesh"])): q for q in raw}
        self.assertEqual((len(raw), len(look)), (44, 44))
        for d, s, v, mesh in look:
            q = look[d, s, v, mesh]
            C = np.array([float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(1, 2, 2)
            self.assertGreater(np.linalg.det(C[0]), 0.)
            data = metrics(d, C, np.array([float(q["E"])]))
            for k in ("L", "J", "gain", "angle_deg", "F"):
                self.assertAlmostEqual(float(q[k]), data[k][0], delta=1.e-10)
        pairs = records("reserve_zero_checks")
        self.assertEqual(len(pairs), 72)
        unused = set(look)
        for r in pairs:
            d, s, v, mesh = r["device"], r["scenario"], r["variant"], int(r["mesh"])
            k = r["metric"]
            self.assertEqual(r["key"], look[d, s, v, mesh]["key"])
            x, y = (eq(d, k, look[d, s, j, mesh]) for j in (v, "inc"))
            for j in (v, "inc"):
                unused.discard((d, s, j, mesh))
            delta = 1624.*1000/(60*40*1.60)*(x-y)
            self.assertAlmostEqual(float(r["actual"]), delta, delta=1.e-10)
            self.assertAlmostEqual(float(r["error"])+float(r["predicted"]), delta, delta=1.e-10)
        self.assertFalse(unused)
        results = records("reserve_zero_falsification")
        self.assertEqual((len(results), sum(int(q["matched"]) for q in results)), (36, 18))
        self.assertEqual(sum(int(q["reversal"]) for q in results), 9)
        for q in results:
            block = by(pairs, device=q["device"], variant=q["variant"])
            self.assertEqual(len(block), 4*int(q["matched"]))
            if not block:
                continue
            self.assertEqual({(int(r["mesh"]), r["metric"]) for r in block}, set(product((30, 40), "LF")))
            direct = max(float(r["actual"]) for r in block)
            self.assertAlmostEqual(direct, float(q["max_direct"]))
            self.assertEqual(int(q["direct_fail"]), int(direct > .10+1.e-9))
            if int(q["reversal"]):
                self.assertGreater(max(float(r["predicted"]) for r in block), .10+1.e-9)
                self.assertEqual(int(q["confirmed"])+int(q["unresolved"]), 1)
                self.assertEqual(int(q["confirmed"]), int(q["direct_fail"]))

    def test_supplement(self):
        historical = layouts("bridge_shortlist")
        archive = records("reserve_zero_plus_mac")
        initial = records("reserve_zero_direct")
        maps = {q["map_sha256"] for q in records("reserve_zero_mac") if q["state"] == "plus2"}
        self.assertEqual(len(maps), 1)
        wanted = set(product(("bridge_trial", "plain_trial", "zero_trial"), ("30", "40")))
        values = {}
        for q in archive:
            v, mesh = q["variant"], q["mesh"]
            wanted.remove((v, mesh))
            self.assertEqual((q["device"], q["state"]), ("comp_cloak", "plus2"))
            self.assertEqual(q["key"], digest(*historical["comp_cloak", v]))
            self.assertIn(q["map_sha256"], maps)
            self.assertRegex(q["field_sha256"], r"^[0-9a-f]{64}$")
            if v == "zero_trial":
                self.assertRegex(q["repeat_control_sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(0. <= float(q["repeat_max_abs"]) < 1.e-10)
                if float(q["repeat_max_abs"]) == 0.:
                    self.assertEqual(q["repeat_control_sha256"], q["field_sha256"])
            else:
                self.assertEqual((q["repeat_control_sha256"], q["repeat_max_abs"]), ("", ""))
            self.assertTrue(0 <= float(q["residual"]) < 1.e-7 and 0 < float(q["seconds"]) < np.inf)
            self.assertTrue(0 < int(q["ndof"]) <= int(q["nnz"]) and 0 < float(q["peak_mib"]) < np.inf)
            x, = by(records("reserve_zero_plus_direct"), variant=v, mesh=mesh)
            h, = by(initial, device="comp_cloak", variant="inc", mesh=mesh, scenario="plus2")
            self.assertEqual(x["key"], q["key"])
            C = np.array([float(x[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(1, 2, 2)
            self.assertGreater(np.linalg.det(C[0]), 0.)
            data = metrics("comp_cloak", C, np.array([float(x["E"])]))
            for k in ("L", "J", "gain", "angle_deg", "F"):
                self.assertAlmostEqual(float(x[k]), data[k][0], delta=1.e-10)
            for k in ("L", "F"):
                delta = 1624.*1000/(60*40*1.60)*(data[k][0]-float(h[k]))
                self.assertAlmostEqual(delta, float(x["actual_"+k]), delta=1.e-10)
                values.setdefault(v, []).append(delta)
        self.assertFalse(wanted)
        combined = records("reserve_zero_retest")
        self.assertEqual(len(combined), 36)
        for r in combined:
            if r["device"] == "comp_cloak" and r["slot"] == "trial":
                self.assertAlmostEqual(float(r["posthoc"]), max(values[r["variant"]]), delta=1.e-10)
            else:
                self.assertEqual(r["posthoc"], "")
            fail = any(float(r[k]) > .10+1.e-9 for k in ("primary", "posthoc") if r[k])
            self.assertEqual(int(r["confirmed_any"]), int(fail)*int(r["reversal"]))
            self.assertEqual(int(r["unresolved"]), int(not fail)*int(r["reversal"]))

    def test_rejections(self):
        combined = records("reserve_zero_retest")
        expected = dict(bridge=(5, 4, 8), plain=(4, 3, 5), zero=(0, 0, 3))
        for arm, count in expected.items():
            rows = by(combined, arm=arm)
            self.assertEqual(tuple(sum(int(q[k]) for q in rows)
                                   for k in ("reversal", "confirmed_any", "eliminated_any")), count)
        unresolved = {(q["device"], q["variant"]) for q in by(combined, unresolved="1")}
        self.assertEqual(unresolved, {("comp_cloak", "bridge_refine"), ("comp_cloak", "plain_trial")})
        for r in by(combined, reversal="1"):
            raw = by(records("reserve_zero_checks"), device=r["device"], variant=r["variant"])
            lo, hi = [max(float(q["actual"]) for q in by(raw, mesh=m)) for m in ("30", "40")]
            self.assertLess(hi, .10)
            self.assertEqual(int(lo > .10), int(r["confirmed_primary"]))
        edge, = by(combined, device="comp_cloak", variant="plain_trial")
        self.assertAlmostEqual(float(edge["posthoc"]), .0993623169, delta=1.e-8)

    def test_replay(self):
        for key, rows in z.tables().items():
            actual = records("reserve_zero_"+key)
            self.assertEqual(len(actual), len(rows))
            for q, p in zip(actual, rows, strict=True):
                self.assertEqual(set(q), set(p))
                for k, x in p.items():
                    if isinstance(x, str):
                        self.assertEqual(q[k], x)
                    else:
                        self.assertAlmostEqual(float(q[k]), float(x), delta=2.e-10)


if __name__ == "__main__":
    unittest.main()
