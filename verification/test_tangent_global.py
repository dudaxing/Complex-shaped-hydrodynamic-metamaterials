"""Full layout tangent archive tests. No live V6 or full-array solves."""
import json
import unittest

import numpy as np

from . import tangent_global as tg
from . import tangent_schur as ts


class GlobalTangent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(tg.RESULTS.read_text(encoding="utf8"))
        cls.cases = json.loads((tg.DATA/"limit_results.json").read_text(encoding="utf8"))["cases"]

    def test_prescribed_directions(self):
        self.assertEqual(len(self.data["directions"]), 12)
        self.assertEqual((len(self.data["direct"]), len(self.data["mixed"])), (36, 24))
        ranks = {"circ_rot_free": 4, "circ_rot_matched": 2, "comp_cloak_free": 12, "comp_cloak_matched": 8}
        with np.load(tg.DATA/"limit_layouts.npz") as f:
            for name, item in self.data["directions"].items():
                i = ranks.get(name, 1)
                self.assertEqual(item["rank"], i)
                case = self.cases[name]
                self.assertEqual(item["keys"], [case["keys"][0], case["keys"][i]])
                a, b = tg.layouts(f, case, name)
                changed = np.count_nonzero(a[0] != b[0])
                self.assertGreater(changed, 0)
                for m in tg.MESHES:
                    self.assertEqual(self.data["direct"][f"{name}_{m}"]["changed"], changed)

    def test_symmetric_pattern(self):
        panel, ids, kinds, params = ts.samples()
        tiles = ts.load_blocks(20, ids, kinds, params)
        blocks = [tiles[k] for k in panel["comp_rot_free"]["anchor"]]
        S, F, _, _ = ts.gr._assemble(blocks, tg.ORDER)
        pat = tg.pattern(n=3)
        _, i, j, *_ = pat
        cache = {(20, key): (b[0][i, j], b[1], b[2], b[3]) for key, b in enumerate(blocks)}
        A, rhs, _, _, _ = tg.assemble(None, (np.arange(9), None, None), 20, cache, pat)
        x = np.random.default_rng(61).normal(size=F.shape)
        np.testing.assert_allclose(tg.action(A, x), S @ x, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(rhs, F)

    def test_endpoint_and_mixed_replay(self):
        with np.load(tg.DATA/"limit_ports.npz") as ports, np.load(tg.FIELDS) as raw:
            self.assertEqual(len(raw.files), 4*36)
            for name, case in self.cases.items():
                goal = np.array(case["goal"])
                for m in tg.MESHES:
                    tag = f"{name}_{m}"
                    row = self.data["direct"][tag]
                    fields = {k: raw[f"{tag}_{k}"] for k in ("z", "dz", "plus0", "plus1")}
                    input_row = dict(**fields, flags=np.asarray(row["flags"]),
                                     residual=row["residual"], changed=row["changed"])
                    q = tg.read_case(input_row, name, m, ports)
                    self.assertLess(row["residual"], 1.e-7)
                    self.assertLess(row["anchor_error"], 5.e-8)
                    self.assertLess(tg.norm(fields["z"]-ports[tag][0]), 5.e-8)
                    self.verify(row, tg.assess(q, goal))
                    if m == 20:
                        base = q
                    else:
                        self.verify(self.data["mixed"][tag], tg.assess(q, goal, base))

    def verify(self, archived, current):
        for k in ("L0", "JVP", "increment", "absolute", "relative", "cosine", "dL", "delta_L",
                  "d_cal", "delta_cal", "delta_linear_field"):
            self.assertAlmostEqual(archived[k], current[k], delta=1.e-9)
        for a, b in zip(archived["fd"], current["fd"], strict=True):
            self.assertEqual(a["h"], b["h"])
            for k in ("relative", "absolute", "loss", "calibrated"):
                self.assertAlmostEqual(a[k], b[k], delta=1.e-8)
        for k in ("relative", "absolute", "loss", "calibrated"):
            self.assertAlmostEqual(archived["richardson"][k], current["richardson"][k], delta=1.e-8)

    def test_summary(self):
        for label in ("direct", "mixed"):
            records = list(self.data[label].values())
            self.assertEqual(tg.summarize(records), self.data["summary"][label]["all"])
            for row in records:
                self.assertGreater(row["JVP"], 0.)
                self.assertGreater(row["increment"], 0.)
                self.assertLess(row["fd"][1]["relative"], .01)
                self.assertLess(row["richardson"]["relative"], .001)


if __name__ == "__main__":
    unittest.main()
